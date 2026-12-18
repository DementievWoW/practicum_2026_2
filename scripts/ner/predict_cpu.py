"""Run the text NER component on CPU, emitting scorer-compatible JSONL."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import islice
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import torch

from corpus import LABELS
import rule_hints
from tcn import TCN, collate, spans


_model = None


def initialize(checkpoint, width, threads, warm_batch=None):
    global _model
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    _model = load_model(checkpoint, width)
    if warm_batch is not None:
        infer(warm_batch)


def load_model(checkpoint, width):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = TCN(width)
    projection = state["model"].get("rule_projection.weight")
    if projection is not None:
        channels = projection.shape[1]
        rule_hints.schema_for_channels(channels)
        model.enable_rule_hints(channels)
    model.load_state_dict(state["model"])
    return model.eval()


@torch.inference_mode()
def infer(rows, model=None):
    model = _model if model is None else model
    started = time.perf_counter()
    texts = [text for _, text in rows]
    inputs = collate(texts)
    if model.rule_projection is not None:
        schema = rule_hints.schema_for_channels(model.rule_projection.in_channels)
        encoder = {"legacy": rule_hints.encode, "typed": rule_hints.encode_typed,
                   "evidence": rule_hints.encode_evidence}[schema]
        inputs += (encoder(texts, inputs[0].shape[1]),)
    tags = model(*inputs).argmax(dim=-1).tolist()
    results = [(key, sorted(spans(sequence[:len(text)])))
               for (key, text), sequence in zip(rows, tags, strict=True)]
    return time.perf_counter() - started, results


def iter_docs(stream):
    for line_number, line in enumerate(stream, start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "id" not in row or not isinstance(row.get("text"), str):
            raise ValueError(f"Line {line_number} must contain id and text")
        yield row["id"], row["text"]


def predict_stream(docs, output, pool, workers):
    count = 0
    while pending := list(islice(docs, 4 * workers)):
        requests = [(doc,) for doc in pending]
        results = pool.map(infer, requests, chunksize=1) if pool else map(infer, requests)
        for _, [(doc_id, predictions)] in results:
            entities = [{"start": start, "end": end, "type": LABELS[label]}
                        for start, end, label in predictions]
            output.write(json.dumps({"id": doc_id, "entities": entities}, ensure_ascii=False) + "\n")
        count += len(pending)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=(48, 96, 192, 384), default=48)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--threads", type=int, help="Total CPU intra-op thread budget")
    args = parser.parse_args()

    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    budget = available if args.threads is None else args.threads
    workers = budget if args.workers is None else args.workers
    if min(workers, budget) < 1 or workers > budget:
        parser.error("workers and threads must be positive, and workers cannot exceed threads")
    if args.out.resolve() in (args.input.resolve(), args.checkpoint.resolve()):
        parser.error("output must differ from input and checkpoint")
    init = (args.checkpoint, args.width, budget // workers)
    if workers == 1:
        initialize(*init)
        workers_context = nullcontext()
    else:
        workers_context = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=initialize, initargs=init,
        )
    temporary = None
    try:
        with (args.input.open(encoding="utf-8") as stream, workers_context as pool,
              tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent,
                                          delete=False) as output):
            temporary = Path(output.name)
            count = predict_stream(iter_docs(stream), output, pool, workers)
        temporary.replace(args.out)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {count} predictions to {args.out}")


if __name__ == "__main__":
    main()
