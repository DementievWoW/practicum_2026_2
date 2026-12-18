"""Offset and latency probes at the contest length limit, with optional text windowing."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

import cpu90_audit as audit
import cpu90_runtime as runtime
import cpu90_text as texts


def cases():
    yield "empty", "", set()
    yield "one", "🙂", set()
    examples = [
        ("tab", "🙂е\u0308\tКонтакт:\t", "\r\n"),
        ("json", '{"email":"', '"}'),
        ("yaml", "данные:\r\n  email: '", "'\r\n"),
        ("quoted", "Сведения\r\n  «Email»: «", "».\r\n"),
    ]
    address = "north.71@quartz.invalid"
    for name, prefix, suffix in examples:
        yield name, prefix+address+suffix, {(len(prefix), len(prefix)+len(address), "EMAIL")}
    for size in (512, 25000):
        filler = "обычная запись.\t\r\n"
        line = list((filler*(1+size//len(filler)))[:size])
        spans = set()
        for start in ([19, size-len(address)] if size == 512 else
                      [19, 760, 887, 1019, 1658, 4605, 16377, size-len(address)]):
            end = start+len(address)
            line[start-8:end] = " Email: "+address
            if end < size:
                line[end] = "\n"
            spans.add((start, end, "EMAIL"))
        assert len(line) == size
        yield f"length-{size}", "".join(line), spans
    for name, char in [("unbroken", "я"), ("separators", "!")]:
        yield name, char*25000, set()


def whole(detector, text):
    return [(a, b, d["type"]) for a, b, d in detector.spans(text)]


def windowed(detector, text, size=1024, overlap=256):
    if not 0 <= overlap < size:
        raise ValueError("Invalid overlap")
    output = []
    step = size-overlap
    for start in range(0, len(text), step):
        end = min(start+size, len(text))
        lower = start+overlap//2 if start else 0
        upper = end-(overlap-overlap//2) if end < len(text) else end
        for a,b,k in whole(detector, text[start:end]):
            if lower <= start+(a+b)//2 < upper:
                output.append((start+a, start+b, k))
        if end == len(text):
            break
    return output


def evaluate(detector):
    results = {}
    for key, text, gold in cases():
        result = {"length": len(text), "gold": len(gold)}
        for fn in (windowed, whole):
            start = perf_counter()
            spans = fn(detector, text)
            elapsed = perf_counter()-start
            unique = set(spans)
            texts.validate(text, unique)
            result[fn.__name__] = dict(seconds=elapsed, exact=len(gold & unique),
                                       extra=len(unique-gold), missed=len(gold-unique),
                                       duplicates=sum(n-1 for n in Counter(spans).values()))
        results[key] = result
        print(key, result, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    audit.save(args.out, evaluate(runtime.Detector()))
