"""Binary exact-hypothesis arbiters, never document/entity-label predictors.

fit(rows, arm, out) writes out/arm and returns the same callable as load(arm, out).
Predictors accept rows without y and return a float64 (n,) array of P(y=1).
Only text, type and evidence are inputs; repeated rows are retained. Arm names
are opaque experiment flags, dispatched by their logit/bert prefix.
"""

import json
import re
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def _root(arm, out):
    if not isinstance(arm, str) or not arm.startswith(("logit", "bert")):
        raise ValueError("arm must start with 'logit' or 'bert'")
    if Path(arm).name != arm or arm in (".", ".."):
        raise ValueError("arm must be a single directory name")
    return Path(out) / arm


def _validate(rows, training=False):
    for row in rows:
        text = row["text"]
        if (not isinstance(text, str) or text.count("[C]") != 1
                or text.count("[/C]") != 1):
            raise ValueError("text must contain exactly one [C]...[/C] candidate")
        start, stop = text.index("[C]") + 3, text.index("[/C]")
        if start >= stop or not text[start:stop].strip():
            raise ValueError("candidate must be nonempty and markers ordered")
        if not isinstance(row["type"], str) or not row["type"].strip():
            raise ValueError("type must be a nonempty official hypothesis name")
        evidence = row["evidence"]
        if (not isinstance(evidence, dict)
                or any(not isinstance(k, str) or not np.isfinite(v)
                       for k, v in evidence.items())):
            raise ValueError("evidence must map strings to finite numbers")
        if training and row["y"] not in (0, 1):
            raise ValueError("y must be binary")


def _words(row):
    words = re.findall(r"\[/C\]|\[C\]|\w+", row["text"].lower(), re.IGNORECASE)
    grams = words + [a + " " + b for a, b in zip(words, words[1:])]
    return ["type=" + row["type"], *('w=' + g for g in grams),
            *("type=" + row["type"] + "|w=" + g for g in grams)]


def _hasher(schema):
    return HashingVectorizer(analyzer=_words, n_features=schema["n_features"],
                             alternate_sign=False, norm="l2")


def _evidence(rows, schema):
    values = np.asarray([[row["evidence"].get(k, 0.) for k in schema["keys"]]
                         for row in rows], dtype=np.float64)
    return (values - np.asarray(schema["mean"])) / np.asarray(schema["scale"])


def _schema(rows):
    keys = sorted({key for row in rows for key in row["evidence"]})
    values = np.asarray([[row["evidence"].get(k, 0.) for k in keys] for row in rows])
    scale = values.std(axis=0)
    return {"keys": keys, "mean": values.mean(axis=0).tolist(),
            "scale": np.where(scale > 0, scale, 1.).tolist(), "n_features": 2 ** 18}


def _features(rows, schema):
    return sparse.hstack((_hasher(schema).transform(rows),
                          sparse.csr_matrix(_evidence(rows, schema))), format="csr")


def _checkpoint():
    try:
        from .cycle_bert import MODELS
    except ImportError:
        from cycle_bert import MODELS
    return MODELS["tiny2"]


def _encode(row, tokenizer, max_length):
    """Crop context around the entire marked candidate, never right-truncate it."""
    text = row["text"]
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)
    opening = tokenizer.convert_tokens_to_ids("[C]")
    closing = tokenizer.convert_tokens_to_ids("[/C]")
    ids = encoded["input_ids"]
    first, last = ids.index(opening), ids.index(closing)
    prefix = tokenizer.encode(row["type"], add_special_tokens=False)
    budget = max_length - len(prefix) - 3
    required = last - first + 1
    if budget < required:
        raise ValueError("max_length cannot preserve the entire candidate and hypothesis type")
    start = max(0, min(first - (budget - required) // 2, len(ids) - budget))
    stop = min(len(ids), start + budget)
    context = ids[start:stop]
    input_ids = [tokenizer.cls_token_id, *prefix, tokenizer.sep_token_id,
                 *context, tokenizer.sep_token_id]
    offset = len(prefix) + 2
    mask = [0.] * len(input_ids)
    # Include the markers so even whitespace/unknown pieces have a focus signal.
    mask[offset + first - start:offset + last - start + 1] = [1.] * required
    return input_ids, mask


def _batch(encoded, evidence, tokenizer, device):
    import torch

    width = max(len(ids) for ids, _ in encoded)
    return {"input_ids": torch.tensor([ids + [tokenizer.pad_token_id] * (width - len(ids))
                                        for ids, _ in encoded], device=device),
            "attention_mask": torch.tensor([[1] * len(ids) + [0] * (width - len(ids))
                                             for ids, _ in encoded], device=device),
            "focus": torch.tensor([mask + [0.] * (width - len(mask))
                                    for _, mask in encoded], device=device),
            "evidence": torch.as_tensor(evidence, dtype=torch.float32, device=device)}


def _bert_model(encoder, evidence_width):
    import torch

    class Arbiter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.head = torch.nn.Linear(2 * encoder.config.hidden_size + evidence_width, 1)

        def forward(self, input_ids, attention_mask, focus, evidence):
            hidden = self.encoder(input_ids=input_ids,
                                  attention_mask=attention_mask).last_hidden_state
            candidate = (hidden * focus.unsqueeze(-1)).sum(1) / focus.sum(1, keepdim=True)
            return self.head(torch.cat((hidden[:, 0], candidate, evidence), dim=1)).squeeze(-1)

    return Arbiter()


def fit(rows, arm, out, *, seed=42, epochs=3, max_length=256, device="cpu",
        batch_size=1, threads=1, lr=3e-5):
    """Train on supplied rows only; no fetching, splitting, deduplication or gold features.

    BERT options are shared across arm flags for matched experiments. All encoder
    parameters are fine-tuned. Defaults also support a single-thread batch=1 doc gate.
    Returns a CPU predictor; artifacts are self-contained below out/arm.
    """
    root = _root(arm, out)
    rows = list(rows)
    if not rows:
        raise ValueError("training rows must be nonempty")
    _validate(rows, training=True)
    if epochs < 1 or batch_size < 1 or threads < 1 or max_length < 4:
        raise ValueError("epochs, batch_size, threads and max_length must be positive")
    schema = _schema(rows)
    labels = np.asarray([row["y"] for row in rows], dtype=np.float32)
    metadata = {"format_version": 1, "arm": arm, "seed": seed, "epochs": epochs,
                "max_length": max_length, "batch_size": batch_size, "threads": threads,
                "lr": lr, "rows": len(rows)}
    if arm.startswith("logit"):
        if len(np.unique(labels)) != 2:
            raise ValueError("logit training requires both binary classes")
        with threadpool_limits(limits=threads):
            model = LogisticRegression(random_state=seed, max_iter=500, solver="liblinear")
            model.fit(_features(rows, schema), labels)
        root.mkdir(parents=True, exist_ok=True)
        np.savez(root / "weights.npz", coef=model.coef_[0], intercept=model.intercept_[0])
    else:
        import torch
        from transformers import AutoModel, AutoTokenizer

        repo, revision = _checkpoint()
        options = dict(revision=revision, local_files_only=True, trust_remote_code=False,
                       token=False)
        tokenizer = AutoTokenizer.from_pretrained(repo, use_fast=True, **options)
        tokenizer.add_special_tokens({"additional_special_tokens": ["[C]", "[/C]"]})
        encoded = [_encode(row, tokenizer, max_length) for row in rows]
        evidence = _evidence(rows, schema)
        old_threads = torch.get_num_threads()
        old_deterministic = torch.are_deterministic_algorithms_enabled()
        old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(True)
            # Do not consume the caller's RNG; every arm starts from the same seed.
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                torch.manual_seed(seed)
                encoder = AutoModel.from_pretrained(repo, use_safetensors=True, **options)
                encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
                model = _bert_model(encoder, len(schema["keys"])).to(device).train()
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
                rng = np.random.default_rng(seed)
                for _ in range(epochs):
                    order = rng.permutation(len(rows))
                    for start in range(0, len(rows), batch_size):
                        indices = order[start:start + batch_size]
                        batch = _batch([encoded[i] for i in indices], evidence[indices],
                                       tokenizer, device)
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(**batch)
                        target = torch.as_tensor(labels[indices], device=device)
                        torch.nn.functional.binary_cross_entropy_with_logits(logits, target).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                root.mkdir(parents=True, exist_ok=True)
                torch.save(model.cpu().state_dict(), root / "weights.pt")
                encoder.config.save_pretrained(root)
                tokenizer.save_pretrained(root)
        finally:
            torch.set_num_threads(old_threads)
            torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)
        metadata.update(repo=repo, revision=revision)
    (root / "vectorizer.json").write_text(json.dumps(schema), encoding="utf-8")
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return load(arm, out)


def load(arm, out):
    """Return callable(list[dict]) -> numpy.ndarray, P(exact hypothesis correct).

    Inference ignores y and any other non-input keys. Unknown evidence keys are
    ignored; missing known evidence is zero before train-fitted standardization.
    Empty input returns shape (0,). BERT inference is CPU, batch=1, offline only.
    """
    root = _root(arm, out)
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    schema = json.loads((root / "vectorizer.json").read_text(encoding="utf-8"))
    if metadata["format_version"] != 1 or metadata["arm"] != arm:
        raise ValueError("artifact metadata does not match arm/format")
    if arm.startswith("logit"):
        with np.load(root / "weights.npz", allow_pickle=False) as weights:
            coef, intercept = weights["coef"], weights["intercept"]

        def predict(rows):
            rows = list(rows)
            _validate(rows)
            if not rows:
                return np.empty(0, dtype=np.float64)
            return np.asarray(expit(_features(rows, schema) @ coef + intercept), dtype=np.float64)
    else:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        if (metadata["repo"], metadata["revision"]) != _checkpoint():
            raise ValueError("artifact does not match pinned tiny2 checkpoint")
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True,
                                                  trust_remote_code=False)
        config = AutoConfig.from_pretrained(root, local_files_only=True, trust_remote_code=False)
        with torch.random.fork_rng(devices=[]):
            model = _bert_model(AutoModel.from_config(config), len(schema["keys"]))
        model.load_state_dict(torch.load(root / "weights.pt", map_location="cpu", weights_only=True))
        model.eval()

        @torch.inference_mode()
        def predict(rows):
            rows = list(rows)
            _validate(rows)
            if not rows:
                return np.empty(0, dtype=np.float64)
            evidence = _evidence(rows, schema)
            old_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(metadata["threads"])
                result = [model(**_batch([_encode(row, tokenizer, metadata["max_length"])],
                                        evidence[i:i + 1], tokenizer, "cpu")).sigmoid().item()
                          for i, row in enumerate(rows)]
            finally:
                torch.set_num_threads(old_threads)
            return np.asarray(result, dtype=np.float64)
    return predict
