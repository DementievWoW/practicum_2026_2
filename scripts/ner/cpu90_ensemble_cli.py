"""Run CPU90-11b or its experimental Micro ensembles on a local input directory."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")

import torch

import cpu90_runtime as rt
import rush_engine

WIDTHS = {"add128": (128,), "add256": (256,), "micro_union": (128, 256), "micro_agree": (128, 256)}
MICRO = rt.ARTIFACTS / "ml_scraber/micro-full"
HASHES = {
    128: "734f4c25b8fd83d60ef85fc29d7b77f54eed324e85522d17710e10a53af6939f",
    256: "7773ab6f815d79faf409ec854f8ac769354e78b730a395f6aa54a7695b3e9010",
}


def load_micro(widths):
    import micro_train

    path = MICRO / "manifest.json"
    if rt.scraber80.file_hash(path) != "55e136eaa244dbefd0554cf97fcd32a056e386395e84fba29a4f79fb5a40362a":
        raise ValueError(f"Incorrect Micro manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    models = []
    for width in widths:
        checkpoint = MICRO / f"w{width}.pt"
        if (rt.scraber80.file_hash(checkpoint) != HASHES[width]
                or checkpoint.with_suffix(".sha256").read_text().strip() != HASHES[width]):
            raise ValueError(f"Incorrect Micro-{width} checkpoint")
        data = torch.load(checkpoint, weights_only=True, map_location="cpu")
        spec = data["spec"]
        if (data["train"] != manifest["sha256"] or data["rows"] != manifest["rows"]
                or spec["width"] != width or not spec["scaled"]):
            raise ValueError(f"Incompatible Micro-{width} checkpoint")
        model = micro_train.build(width, True)
        model.load_state_dict(spec["state"])
        models.append(model.eval())
    return models, manifest["labels"]


@torch.inference_mode()
def ballots(models, labels, text):
    import paired_v3_train as paired
    import tcn

    # Same BIO decoding as micro_full_eval.proposals. Only the keys vote.
    offsets, ids, _ = paired.encode(text, 6)
    if not offsets or offsets[0] == (0, 0) or len(offsets) > 512:
        return []
    hints = paired.evidence(text, offsets, labels)
    inputs = (torch.tensor([ids]), hints.float()[None], torch.ones(1, len(ids), dtype=torch.bool))
    votes = []
    for model in models:
        logits, _ = model(*inputs)
        tags = logits[0].softmax(-1).argmax(-1)
        votes.append({(offsets[a][0], offsets[b - 1][1], labels[k])
                      for a, b, k in tcn.spans(tags.tolist())})
    return votes


class Detector(rt.Detector):
    def __init__(self, mode="release"):
        self.mode = mode
        required = list(rt.WEIGHTS)
        if mode != "release":
            if mode not in WIDTHS:
                raise ValueError(f"Unknown mode {mode}")
            required.append(MICRO / "manifest.json")
            required.extend(MICRO / f"w{w}.{ext}" for w in WIDTHS[mode] for ext in ("pt", "sha256"))
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete weights for {mode}: " + ", ".join(missing))
        super().__init__()
        if mode != "release":
            self.models, self.labels = load_micro(WIDTHS[mode])

    def spans(self, text, *, document_page=False, ocr=False):
        result = super().spans(text, document_page=document_page, ocr=ocr)
        if self.mode == "release" or not text.strip():
            return result

        anchor = {(a, b, data["type"]): data for a, b, data in result}
        votes = [{s for s in ballot if s[2] in self.categories}
                 for ballot in ballots(self.models, self.labels, text)]
        if not votes:
            return result
        threshold = 2 if self.mode == "micro_agree" else 1
        counts = Counter(span for ballot in votes for span in ballot)
        eligible = {span: n for span, n in counts.items() if n >= threshold}
        merged = rush_engine.select(set(anchor), eligible, 0.0)
        rt.v3_ocr._validate(merged, text)
        return [(a, b, anchor.get((a, b, k)) or
                 {"type": k, "category": self.categories[k], "confidence": 0.80})
                for a, b, k in sorted(merged)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["release", *WIDTHS], default="release")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=rt.available_cpus())
    args = parser.parse_args()
    root = args.input.resolve()
    if not root.is_dir() or root == args.output.resolve() or args.workers < 1:
        parser.error("Provide an input directory, a distinct output directory and positive workers")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        rt._detector = Detector(args.mode)
    except (OSError, ValueError, ImportError, KeyError, RuntimeError) as error:
        parser.error(f"{args.mode}: {error}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "text_pred.jsonl").open("w", encoding="utf-8") as text, \
         (args.output / "img_pred.jsonl").open("w", encoding="utf-8") as image:
        files = {"text": text, "img": image}
        for kind, line in rt.parallel(rt.tasks(root), args.workers):
            files[kind].write(line + "\n")


if __name__ == "__main__":
    main()
