"""Evaluate the frozen image on new short examples and matched PNG pages."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import ImageFont

import cpu90_audit as audit
import cpu90_e2e as e2e
import cpu90_public as public
import cpu90_shift as shift
import scraber80


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context")
    parser.add_argument("--hold", action="store_true")
    parser.add_argument("--image", default="practicum-cpu:local")
    args = parser.parse_args()
    docker = ["docker"] + (["--context", args.context] if args.context else [])
    iid = subprocess.check_output([*docker, "image", "inspect", "--format", "{{.Id}}", args.image],
                                  text=True).strip()
    if args.hold:
        import cpu90_hold as fresh
    else:
        import cpu90_fresh as fresh
    rows = list(fresh.generate())
    shift.check(rows)
    text = {(r["id"], None): r for r in rows}
    if len(text) != len(rows):
        raise ValueError("Duplicate input IDs")
    pages = {}
    font = ImageFont.truetype("DejaVuSansMono.ttf", 24)
    with TemporaryDirectory() as work:
        root = Path(work)
        images = root / "input/images"
        images.mkdir(parents=True)
        dst = root / "output"
        dst.mkdir()
        with (root / "input/text_input.jsonl").open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({k: row[k] for k in ("id", "text")}, ensure_ascii=False) + "\n")
                rendered = e2e.render(images, row, font)
                pages[row["id"], 0] = {"entities": [{"type": k, "bbox": box} for k, box in rendered["boxes"]]}
        subprocess.run([*docker, "run", "--rm", "--network", "none",
                        "-v", f"{root}/input:/data/input:ro", "-v", f"{dst}:/data/output",
                        iid, "python", "predict.py", "--input", "/data/input",
                        "--output", "/data/output"], check=True)
        t = public.evaluate(text, public.rows(dst/"text_pred.jsonl"))
        i = public.evaluate(pages, public.rows(dst/"img_pred.jsonl"), True)
    mix = .7*t["Q_active"] + .3*i["Q_active"]
    report = {"image_id": iid, "source_sha256": scraber80.file_hash(Path(fresh.__file__)),
              "count": len(rows), "text": t, "image": i, "local_mix": mix, "train_collisions": 0}
    audit.save(args.out, report)
    print(len(rows), t["Q_active"], i["Q_active"], mix)


if __name__ == "__main__":
    main()
