"""Compare two immutable Docker images on the same sealed texts and derived pages."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import ImageFont

import cpu90_audit as audit
import cpu90_e2e as e2e
import cpu90_fresh as fresh
import cpu90_hold as hold
import cpu90_images as scores
import cpu90_public as public
import cpu90_resample as samples
import cpu90_reserve as reserve
import cpu90_shift as shift
import cpu90_text as texts
import scraber80
import v3_ocr


def make(root, manifest, generator):
    if generator.selfcheck() != manifest:
        raise ValueError("Sealed generator or records have changed")
    rows = list(generator.generate())
    shift.check(rows)
    hashes = {scraber80.text_hash(r["text"]) for r in rows}
    previous = {"fresh": fresh.generate(), "hold": hold.generate(), "shift": shift.generate(),
                "public": public.rows(public.PUBLIC/"input/text_input.jsonl").values()}
    previous.update({k: texts.rows_for(k) for k in texts.DATA})
    if generator is not reserve:
        previous["reserve"] = reserve.generate()
        import cpu90_transfer
        if generator is not cpu90_transfer:
            previous["transfer"] = cpu90_transfer.generate()
    for key, data in previous.items():
        if any(scraber80.text_hash(r["text"]) in hashes for r in data):
            raise ValueError(f"Duplicate document in {key}")
    folder = root/"input/images"
    folder.mkdir(parents=True)
    font = ImageFont.truetype("DejaVuSansMono.ttf", 24)
    digest = hashlib.sha256()
    pages, sizes = {}, {}
    with (root/"input/text_input.jsonl").open("x", encoding="utf-8") as handle:
        for i, row in enumerate(rows):
            # Neither labels, generator IDs nor family names are part of the input.
            row["id"] = uid = f"doc-{i:04d}"
            handle.write(json.dumps({"id": uid, "text": row["text"]}, ensure_ascii=False) + "\n")
            page = e2e.render(folder, row, font)
            sizes[uid] = page["size"]
            if len(page["boxes"]) != len(row["entities"]):
                raise ValueError("Unexpected line break in a value")
            pages[uid, 0] = {"entities": [{"type": k, "bbox": box} for k, box in page["boxes"]]}
            digest.update(hashlib.sha256((folder/(uid+".png")).read_bytes()).digest())
    gold = {(row["id"], None): row for row in rows}
    metadata = {"text_sha256": scraber80.file_hash(root/"input/text_input.jsonl"),
                "ordered_png_digests_sha256": digest.hexdigest(), "c200_train_collision": False,
                "other_sources_without_document_collisions": sorted(previous)}
    return gold, pages, sizes, metadata


def run(root, docker, image, arm, gold, pages, sizes):
    out = root/arm
    out.mkdir()
    t = perf_counter()
    subprocess.run([*docker, "run", "--rm", "--network", "none",
                    "-v", f"{root}/input:/data/input:ro", "-v", f"{out}:/data/output",
                    image, "python", "predict.py", "--input", "/data/input",
                    "--output", "/data/output"], check=True)
    elapsed = perf_counter()-t
    files = ("text_pred.jsonl", "img_pred.jsonl")
    if set(p.name for p in out.iterdir()) != set(files):
        raise ValueError("Unexpected output")
    texts_out, images_out = [public.rows(out/name) for name in files]
    text = public.evaluate(gold, texts_out)
    image_score = public.evaluate(pages, images_out, images=True)
    for key, row in texts_out.items():
        last = 0
        for e in row["entities"]:
            a, b = e["start"], e["end"]
            if not (type(a) is type(b) is int and last <= a < b <= len(gold[key]["text"])):
                raise ValueError("Invalid text interval")
            last = b
    for (uid, page), row in images_out.items():
        w, h = sizes[uid]
        for e in row["entities"]:
            x, y, r, b = e["bbox"]
            if not (type(page) is int and 0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError("Invalid coordinates")
    summary = {"image_id": image, "text": text, "image": image_score, "seconds": elapsed,
               "local_mix": .7*text["Q_active"]+.3*image_score["Q_active"],
               "sha256": {name: scraber80.file_hash(out/name) for name in files}}
    print(arm, text["Q_active"], image_score["Q_active"], summary["local_mix"], flush=True)
    return summary, (texts_out, images_out)


def paired(gold, pages, answers):
    def spans(row, image):
        return [(e["type"], e["bbox"] if image else [e["start"], e["end"]]) for e in row["entities"]]
    result = []
    for (uid, _), row in gold.items():
        one = []
        for text, image in answers:
            one.append([samples.counts(spans(row, False), spans(text[uid, None], False), scores.text_iou),
                        samples.counts(spans(pages[uid, 0], True), spans(image[uid, 0], True), v3_ocr._iou)])
        result.append((uid, row["family"], np.array(one)))
    return result


def compare(rows, index, arms, link):
    groups = samples.aggregate(rows, index)
    rng = np.random.default_rng(samples.SEED)
    if link:
        both = samples.draws(groups, rng)
        t, i = both[..., 0], both[..., 1]
    else:
        t = samples.draws(groups[:, :, 0], rng)
        i = samples.draws(groups[:, :, 1], rng)
    result = .7*t + .3*i
    valid = np.isfinite(result).all(axis=1)
    result = result[valid]
    delta = result[:, 1]-result[:, 0]
    def interval(v):
        return np.quantile(v, [.025, .975]).tolist()
    return {"groups": len(groups), "valid": len(result),
            "arms": {name: {"text_interval": interval(t[valid, j]), "image_interval": interval(i[valid, j]),
                            "mix_interval": interval(result[:, j]),
                            "share_at_least_90": float(np.mean(result[:, j] >= .9))}
                     for j, name in enumerate(arms)},
            "delta_interval": interval(delta), "share_better": float(np.mean(delta > 0))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context", default="default")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--transfer", action="store_true")
    group.add_argument("--generalization", action="store_true")
    parser.add_argument("--baseline", default="practicum-cpu:cpu90-03")
    parser.add_argument("--candidate", default="practicum-cpu:cpu90-04")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    docker = ["docker", "--context", args.context]
    image_ids = {name: subprocess.check_output(
        [*docker, "image", "inspect", "--format", "{{.Id}}", ref], text=True).strip()
        for name, ref in [("baseline", args.baseline), ("candidate", args.candidate)]}
    if len(set(image_ids.values())) != 2:
        raise ValueError("Expected distinct images")
    print("Frozen images", image_ids, flush=True)
    reports, answers = {}, []
    with TemporaryDirectory() as work:
        root = Path(work)
        if args.generalization:
            import cpu90_generalization as generator
        elif args.transfer:
            import cpu90_transfer as generator
        else:
            generator = reserve
        gold, pages, sizes, metadata = make(root, json.loads(args.manifest.read_text()), generator)
        for arm, iid in image_ids.items():
            reports[arm], result = run(root, docker, iid, arm, gold, pages, sizes)
            answers.append(result)
    rows = paired(gold, pages, answers)
    actual = samples.macro(samples.aggregate(rows, 0).sum(axis=0))
    expected = [[v["text"]["Q_active"], v["image"]["Q_active"]] for v in reports.values()]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    stats = {key: compare(rows, index, reports, link)
             for index, name in enumerate(("document", "family"))
             for link, key in [(True, name+"_linked"), (False, name+"_independent")]}
    print(stats["family_linked"])
    audit.save(args.out, {"manifest_sha256": scraber80.file_hash(args.manifest),
                          "inputs": metadata, "arms": reports, "resampling": stats,
                          "iterations": samples.ITERATIONS, "seed": samples.SEED})


if __name__ == "__main__":
    main()
