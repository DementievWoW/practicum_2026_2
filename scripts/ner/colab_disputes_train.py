"""Train the pinned synthetic dispute classifier on one tracked Colab GPU.

Run from the repository root. Rerun the same command to resume the last locally
verified epoch. --linear runs the matched bag-of-subwords control on CPU only.
"""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

BASE = Path("experiments/ner/ml_scraber/colab-arbiter")
REMOTE = Path("/content/disputes")
FIT_SHA = "4d22ee7ded7736b5e646d39906f90944b23a8a479479396c96133a44abf5147d"
POS, NEG = 133429, 451240
MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
TRANSFORMERS = "5.24.1"
MARKERS = ("[C]", "[/C]")
EPOCHS = 2
CHUNK = 8 * 1024**2
EPOCH_SECONDS = 4 * 60 * 60


@dataclass(frozen=True)
class Config:
    linear: bool = False
    evidence: bool = True
    batch: int = 128
    length: int = 96
    seed: int = 42


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_fit(path, manifest, *, compressed=None):
    """Verify the manifest and the exact bytes that will be used or uploaded."""
    if manifest.get("fit_sha256") != FIT_SHA or any(
        manifest.get("counts", {}).get(k) != n
        for k, n in (("positive", POS), ("negative", NEG))
    ):
        raise ValueError("Unexpected synthetic fit manifest")
    digest, count = hashlib.sha256(), 0
    with path.open("rb") as source, (
        gzip.open(compressed, "wb", compresslevel=3) if compressed else nullcontext()
    ) as dest:
        while block := source.read(CHUNK):
            digest.update(block)
            count += block.count(b"\n")
            if dest is not None:
                dest.write(block)
    if digest.hexdigest() != FIT_SHA or count != POS + NEG:
        raise ValueError("Incorrect synthetic fit SHA-256 or row count")


def marked_ids(left, span, right, tokenizer, limit):
    # Keep both markers, the nearest context on each side, and both span ends.
    room = limit - 4
    cap = room - min(len(left), 4) - min(len(right), 4)
    if len(span) > cap:
        tail = cap // 2
        span = span[:cap - tail] + (span[-tail:] if tail else [])
    room -= len(span)
    a = min(len(left), room // 2)
    b = min(len(right), room - a)
    a = min(len(left), room - b)
    start, end = 1 + a, 2 + a + len(span)
    open_id, close_id = tokenizer.convert_tokens_to_ids(list(MARKERS))
    ids = [tokenizer.cls_token_id, *(left[-a:] if a else []), open_id,
           *span, close_id, *right[:b], tokenizer.sep_token_id]
    return ids, start, end


def encode_fit(path, tokenizer, cfg):
    import numpy as np

    types, evidence, positives = set(), set(), 0
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if type(row["y"]) is not int or row["y"] not in (0, 1):
                raise ValueError("Non-binary fit label")
            positives += row["y"]
            types.add(row["type"])
            if cfg.evidence:
                evidence.update(row.get("evidence", {}))
    if positives != POS:
        raise ValueError("Incorrect positive count")
    types = {k: i for i, k in enumerate(sorted(types))}
    evidence = {k: i for i, k in enumerate(sorted(evidence))}
    n = POS + NEG
    ids = np.full((n, cfg.length), tokenizer.pad_token_id, dtype=np.int32)
    bounds = np.empty((n, 3), dtype=np.int16)
    kinds = np.empty(n, dtype=np.int16)
    y = np.empty(n, dtype=np.float32)
    ev = np.zeros((n, len(evidence)), dtype=np.float32)

    offset = 0
    with path.open(encoding="utf-8") as source:
        while lines := list(itertools.islice(source, 512)):
            rows, segments = [json.loads(line) for line in lines], []
            for row in rows:
                text = row["text"]
                left, opening, rest = text.partition(MARKERS[0])
                span, closing, right = rest.partition(MARKERS[1])
                if not opening or not closing or not span or any(
                    marker in part for marker in MARKERS for part in (left, span, right)
                ):
                    raise ValueError("Missing or ambiguous candidate markers")
                segments.extend((left, span, right))
            pieces = tokenizer(segments, add_special_tokens=False, verbose=False,
                               return_attention_mask=False, return_token_type_ids=False)["input_ids"]
            for j, row in enumerate(rows):
                i = offset + j
                seq, start, end = marked_ids(*pieces[3*j:3*j + 3], tokenizer, cfg.length)
                ids[i, :len(seq)] = seq
                bounds[i] = len(seq), start, end
                kinds[i], y[i] = types[row["type"]], row["y"]
                for key, value in row.get("evidence", {}).items() if cfg.evidence else ():
                    if not math.isfinite(value):
                        raise ValueError("Non-finite evidence")
                    ev[i, evidence[key]] = value
            offset += len(rows)
            if offset // 65536 != (offset - len(rows)) // 65536 or offset == n:
                print(f"Encoded {offset}/{n}", flush=True)
    if offset != n:
        raise ValueError("Incorrect encoded row count")
    return (ids, bounds, kinds, ev, y), {"types": types, "evidence": evidence}


def make_model(cfg, tokenizer, schema):
    import torch
    from torch import nn

    n_types, n_ev = len(schema["types"]), len(schema["evidence"])
    if cfg.linear:
        class Linear(nn.Module):
            def __init__(self):
                super().__init__()
                self.words = nn.Embedding(len(tokenizer), 3)
                nn.init.zeros_(self.words.weight)
                self.head = nn.Linear(n_types + n_ev, 1)

            def forward(self, ids, mask, start, end, extra):
                pos = torch.arange(ids.size(1), device=ids.device)[None, :]
                role = (pos >= start[:, None]).long() + (pos > end[:, None]).long()
                weights = self.words(ids).gather(-1, role.unsqueeze(-1)).squeeze(-1)
                keep = mask & (pos > 0) & (pos < mask.sum(1, keepdim=True) - 1)
                return (weights * keep).sum(1) / keep.sum(1).clamp(min=1) + self.head(extra).squeeze(1)

        return Linear()

    from transformers import AutoModel

    class Contextual(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(
                MODEL, revision=REVISION, use_safetensors=True, trust_remote_code=False,
                add_pooling_layer=False, attn_implementation="sdpa",
            )
            self.encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
            width = self.encoder.config.hidden_size
            self.head = nn.Sequential(nn.Linear(2 * width + n_types + n_ev, width),
                                      nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 1))

        def forward(self, ids, mask, start, end, extra):
            states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            marked = states[torch.arange(ids.size(0), device=ids.device), start]
            return self.head(torch.cat((states[:, 0], marked, extra), dim=1)).squeeze(1)

    return Contextual()


def epoch_path(out, epoch):
    return out / f"epoch-{epoch}.pt"


def train_epoch(fit, out, epoch, cfg, device):
    import torch
    from torch.nn import functional as F
    from transformers import AutoTokenizer
    from transformers import __version__ as transformers_version

    if epoch not in range(1, EPOCHS + 1) or not 16 <= cfg.length <= 512 or cfg.batch < 1:
        raise ValueError("Invalid epoch or batch configuration")
    cuda = device == "cuda"
    torch.set_num_threads(2)
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("The Colab runtime does not have CUDA")
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    print(f"Preparing epoch {epoch} ({torch.cuda.get_device_name() if cuda else 'CPU'})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, use_fast=True,
                                             trust_remote_code=False)
    tokenizer.add_special_tokens({"additional_special_tokens": list(MARKERS)})
    (ids, bounds, kinds, ev, y), schema = encode_fit(fit, tokenizer, cfg)
    meta = {"format": 1, "fit_sha256": FIT_SHA, "rows": POS + NEG, "schema": schema,
            "model": MODEL, "revision": REVISION, "config": asdict(cfg),
            "torch": str(torch.__version__), "transformers": transformers_version,
            "markers": tokenizer.convert_tokens_to_ids(list(MARKERS))}
    model = make_model(cfg, tokenizer, schema).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3 if cfg.linear else 3e-5,
                                  fused=cuda)
    dtype = (torch.bfloat16 if cuda and torch.cuda.is_bf16_supported(including_emulation=False)
             else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16)
    if epoch > 1:
        ck = torch.load(epoch_path(out, epoch - 1), map_location="cpu", weights_only=True)
        # A new Colab VM can ship a different PyTorch build.
        if ck["epoch"] != epoch - 1 or any(
            ck["meta"].get(k) != v for k, v in meta.items() if k != "torch"
        ):
            raise ValueError("Checkpoint does not match this training configuration")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if scaler.is_enabled() and ck["scaler"]:
            scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["torch_rng"])
        if cuda and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        random.setstate(ck["python_rng"])
        del ck

    n = len(y)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.seed + epoch)).numpy()
    seen, since = 0, time.monotonic()
    total_loss = torch.zeros((), device=device)
    for off in range(0, n, cfg.batch):
        idx = order[off:off + cfg.batch]
        lengths, start, end = torch.from_numpy(bounds[idx]).long().T
        width = min(cfg.length, (int(lengths.max()) + 7) // 8 * 8)
        tokens = torch.from_numpy(ids[idx, :width]).to(device=device, dtype=torch.long)
        mask = (torch.arange(width)[None, :] < lengths[:, None]).to(device)
        extra = torch.cat((F.one_hot(torch.from_numpy(kinds[idx]).long(), len(schema["types"])),
                           torch.from_numpy(ev[idx])), dim=1).to(device)
        target = torch.from_numpy(y[idx]).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype) if cuda else nullcontext():
            logits = model(tokens, mask, start.to(device), end.to(device), extra)
            loss = F.binary_cross_entropy_with_logits(logits.float(), target)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        seen += len(idx)
        total_loss += loss.detach() * len(idx)
        if time.monotonic() - since >= 20 or seen == n:
            mean = total_loss.item() / seen
            if not math.isfinite(mean):
                raise RuntimeError("Non-finite fit loss")
            print(f"Epoch {epoch}: {seen}/{n}, fit loss {mean:.5f}", flush=True)
            since = time.monotonic()
    if seen != POS + NEG:
        raise RuntimeError("Epoch coverage mismatch")

    ck = {"epoch": epoch, "seen": seen, "fit_loss": mean, "meta": meta,
          "model": model.state_dict(), "optimizer": optimizer.state_dict(),
          "scaler": scaler.state_dict(), "torch_rng": torch.get_rng_state(),
          "cuda_rng": torch.cuda.get_rng_state() if cuda else None,
          "python_rng": random.getstate()}
    dest = epoch_path(out, epoch)
    tmp = dest.with_suffix(".partial")
    torch.save(ck, tmp)
    publish(tmp, dest, sha256(tmp))


def publish(tmp, dest, digest):
    """Publish the verified checkpoint last; interrupted transfers are not resumable."""
    if dest.exists():
        raise FileExistsError(dest)
    sidecar = dest.with_suffix(".sha256")
    pending = dest.with_suffix(".sha256.partial")
    pending.write_text(digest + "\n", encoding="ascii")
    pending.replace(sidecar)
    tmp.replace(dest)


def checkpoint_sha(dest):
    expected = dest.with_suffix(".sha256").read_text(encoding="ascii").strip()
    if not valid_sha(expected) or sha256(dest) != expected:
        raise ValueError(f"Checkpoint checksum mismatch: {dest}")
    return expected


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def split_file(source, prefix):
    overall, sizes, hashes = hashlib.sha256(), [], []
    with source.open("rb") as stream:
        while block := stream.read(CHUNK):
            Path(f"{prefix}.{len(sizes):04d}").write_bytes(block)
            sizes.append(len(block))
            hashes.append(hashlib.sha256(block).hexdigest())
            overall.update(block)
    meta = {"sha256": overall.hexdigest(), "sizes": sizes, "hashes": hashes}
    Path(f"{prefix}.json").write_text(json.dumps(meta), encoding="ascii")
    return meta


def join_file(meta, dest, fetch):
    sizes, hashes = meta["sizes"], meta["hashes"]
    if (not valid_sha(meta["sha256"]) or not 1 <= len(sizes) <= 128
            or len(sizes) != len(hashes) or any(not valid_sha(h) for h in hashes)
            or any(type(size) is not int or size != CHUNK for size in sizes[:-1])
            or type(sizes[-1]) is not int or not 1 <= sizes[-1] <= CHUNK):
        raise ValueError("Invalid transfer manifest")
    digest = hashlib.sha256()
    with dest.open("wb") as stream:
        for i, (size, expected) in enumerate(zip(sizes, hashes)):
            with fetch(i).open("rb") as part:
                block = part.read(size + 1)
            if len(block) != size or hashlib.sha256(block).hexdigest() != expected:
                raise ValueError(f"Transfer part {i} failed size/SHA-256 verification")
            stream.write(block)
            digest.update(block)
    if digest.hexdigest() != meta["sha256"]:
        raise ValueError("Reassembled file SHA-256 mismatch")
    return digest.hexdigest()


def receive_upload(prefix, dest, expected):
    meta = json.loads(Path(f"{prefix}.json").read_text())
    if meta["sha256"] != expected:
        raise ValueError("Unexpected upload digest")
    join_file(meta, dest, lambda i: Path(f"{prefix}.{i:04d}"))
    for i in range(len(meta["sizes"])):
        Path(f"{prefix}.{i:04d}").unlink()
    Path(f"{prefix}.json").unlink()


def transfer(action, session, source, dest):
    # Contents API errors can include the runtime's proxy token. Do not echo them.
    from lex_colab import CLI

    command = ["uvx", "--offline", "--from", "google-colab-cli", "python", "-c", CLI,
               action, *session, str(source), str(dest)]
    for _ in range(2):
        try:
            rc = subprocess.run(command, input="", text=True, timeout=150, check=False,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            if rc == 0:
                return
        except subprocess.TimeoutExpired:
            continue
    raise RuntimeError(f"Colab {action} failed for part {Path(source).name}")


def upload_parts(session, source, tmp, stem):
    prefix = tmp / stem
    meta = split_file(source, prefix)
    for i in range(len(meta["sizes"])):
        name = f"{stem}.{i:04d}"
        transfer("upload", session, tmp / name, REMOTE / name)
        (tmp / name).unlink()
    transfer("upload", session, tmp / f"{stem}.json", REMOTE / f"{stem}.json")
    return meta["sha256"]


def download_epoch(session, epoch, dest, tmp):
    stem = f"result-{epoch}"
    info = tmp / f"{stem}.json"
    transfer("download", session, REMOTE / info.name, info)
    if info.stat().st_size > 32768:
        raise ValueError("Oversized checkpoint manifest")
    meta = json.loads(info.read_text())
    chunk = tmp / "download.part"

    def fetch(i):
        transfer("download", session, REMOTE / f"{stem}.{i:04d}", chunk)
        return chunk

    partial = dest.with_suffix(".partial")
    try:
        digest = join_file(meta, partial, fetch)
        publish(partial, dest, digest)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved {dest} (SHA-256 {digest})", flush=True)


def rotation_command(*args):
    from colab_rotation import cli, state

    if args[0] != "stop":
        return cli(*args)
    # If release times out, check ownership before retrying only this alias.
    name = args[-1]
    for _ in range(2):
        try:
            rc, _ = cli(*args)
            if rc == 0 or state(name, cli) != "ours":
                return 0, ""
        except (subprocess.TimeoutExpired, RuntimeError):
            try:
                if state(name, cli) != "ours":
                    return 0, ""
            except (subprocess.TimeoutExpired, RuntimeError):
                continue
    raise RuntimeError(f"Could not confirm release of {name}; check Colab sessions")


def run_colab(out, start, cfg, archive, tmp):
    from colab_rotation import rotating_gpu
    from lex_colab import colab

    script = Path(__file__).resolve()
    with rotating_gpu(run=rotation_command) as (name, gpu):
        session = ("-s", name)
        print(f"Running {gpu} job [{name}]; resuming at epoch {start}", flush=True)

        def execute(code, wall=180, idle=120):
            colab("exec", *session, "--timeout", str(idle), timeout=wall, code=code)

        execute(f"from pathlib import Path\nPath({str(REMOTE)!r}).mkdir()")
        transfer("upload", session, script, REMOTE / script.name)
        fit_archive_sha = upload_parts(session, archive, tmp, "fit-upload")
        prelude = f"""import gzip, os, runpy, shutil, subprocess, sys, threading
from pathlib import Path
root = Path({str(REMOTE)!r})
script = root / {script.name!r}
runner = runpy.run_path(str(script))
"""
        execute(prelude + f"""
runner['receive_upload'](root/'fit-upload', root/'fit.gz', {fit_archive_sha!r})
with gzip.open(root/'fit.gz', 'rb') as src, (root/'fit.jsonl').open('wb') as dst:
    shutil.copyfileobj(src, dst, 1024*1024)
(root/'fit.gz').unlink()
print('Synthetic fit staged', flush=True)
""")
        if start > 1:
            prior = epoch_path(out, start - 1)
            digest = checkpoint_sha(prior)
            if upload_parts(session, prior, tmp, "resume") != digest:
                raise ValueError("Local checkpoint changed during resume upload")
            execute(prelude + f"runner['receive_upload'](root/'resume', root/{prior.name!r}, {digest!r})")
        execute(prelude + f"""
print('Installing pinned training dependencies', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                'transformers=={TRANSFORMERS}'], check=True, timeout=540,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
""", wall=600, idle=570)
        for epoch in range(start, EPOCHS + 1):
            opts = ["--no-evidence"] if not cfg.evidence else []
            execute(prelude + f"""
env = dict(os.environ, RAYON_NUM_THREADS='2', HF_HUB_DISABLE_TELEMETRY='1')
command = [sys.executable, '-u', str(script), '--worker', {str(epoch)!r}, *{opts!r}]
with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as worker:
    timer = threading.Timer({EPOCH_SECONDS}, worker.kill)
    timer.start()
    try:
        for line in worker.stdout:
            print(line.rstrip(), flush=True)
        if worker.wait():
            raise RuntimeError('Training worker failed')
    finally:
        timer.cancel()
        if worker.poll() is None:
            worker.kill()
checkpoint = runner['epoch_path'](root, {epoch})
meta = runner['split_file'](checkpoint, root/'result-{epoch}')
if meta['sha256'] != runner['checkpoint_sha'](checkpoint):
    raise RuntimeError('Remote checkpoint changed during splitting')
print('Epoch checkpoint ready', flush=True)
""", wall=EPOCH_SECONDS + 180, idle=300)
            download_epoch(session, epoch, epoch_path(out, epoch), tmp)


@contextmanager
def output_lock(out):
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another runner is using {out}") from None
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--linear", action="store_true", help="Train the CPU-only linear control")
    parser.add_argument("--no-evidence", action="store_true", help="Omit numerical evidence")
    parser.add_argument("--worker", type=int, choices=range(1, EPOCHS + 1), help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = Config(linear=args.linear, evidence=not args.no_evidence)
    os.environ.setdefault("RAYON_NUM_THREADS", "2")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if args.worker is not None:
        # The host checked the manifest before uploading; recheck the pinned bytes here.
        fit = Path("fit.jsonl")
        verify_fit(fit, {"fit_sha256": FIT_SHA, "counts": {"positive": POS, "negative": NEG}})
        train_epoch(fit, Path.cwd(), args.worker, cfg, "cuda")
        return

    fit = BASE / "fit.jsonl"
    manifest = json.loads((BASE / "manifest.json").read_text())
    kind = ("linear" if cfg.linear else "tiny2") + ("" if cfg.evidence else "-no-evidence")
    out = BASE / kind
    with output_lock(out), tempfile.TemporaryDirectory(prefix="disputes-") as temp:
        start = 1
        for epoch in range(1, EPOCHS + 1):
            dest = epoch_path(out, epoch)
            if dest.exists():
                if epoch != start:
                    raise ValueError(f"Checkpoint sequence has a gap before {dest}")
                checkpoint_sha(dest)
                start += 1
        tmp = Path(temp)
        archive = None if cfg.linear or start > EPOCHS else tmp / "fit.gz"
        verify_fit(fit, manifest, compressed=archive)
        print(f"Verified {POS + NEG} synthetic examples ({FIT_SHA})", flush=True)
        if start > EPOCHS:
            print(f"Both epochs already verified in {out}", flush=True)
        elif cfg.linear:
            for epoch in range(start, EPOCHS + 1):
                train_epoch(fit, out, epoch, cfg, "cpu")
        else:
            run_colab(out, start, cfg, archive, tmp)


if __name__ == "__main__":
    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Interrupted; only fully verified local epochs can be resumed.")
    except Exception as exc:  # noqa: BLE001 - sanitize errors at the CLI boundary
        # Never render an offending input record (or an HTTP proxy URL) in logs.
        if "--worker" in sys.argv:
            sys.exit(f"Training worker failed ({type(exc).__name__})")
        if type(exc) in (ValueError, RuntimeError, FileNotFoundError):
            sys.exit(str(exc))
        sys.exit(f"Runner failed ({type(exc).__name__}); check the stage above")
