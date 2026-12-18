"""Run inside a Colab runtime after extracting the code bundle in /content/ner."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("gpu", choices=("A100", "G4", "L4", "T4"), nargs="?", default="A100")
parser.add_argument("--width", choices=(48, 96, 192, 384), type=int, default=48)
parser.add_argument("--scale", type=float, default=1)
parser.add_argument("--compare-c1", action="store_true")
parser.add_argument("--c1-hint-ablation", action="store_true")
parser.add_argument("--hard-hint-ablation", action="store_true")
parser.add_argument("--evidence-ablation", action="store_true")
args = parser.parse_args()

root = Path(__file__).resolve().parents[2]
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
expected = args.gpu
names = {"A100": "A100", "G4": "RTX PRO 6000", "L4": "L4", "T4": "T4"}
if names[expected] not in gpu:
    raise RuntimeError(f"Expected {expected}, found {gpu.strip()}")
(root / "gpu.txt").write_text(gpu, encoding="utf-8")
print(gpu.strip(), flush=True)
runs = [("data", "corpus.py", f"donor-w{args.width}")]
if args.compare_c1:
    runs.append(("data-c1", "corpus_c1.py", f"c1-w{args.width}"))
if args.c1_hint_ablation:
    runs = [("data-c1", "corpus_c1.py", f"c1-w{args.width}"),
            ("data-c1", "corpus_c1.py", f"hints-w{args.width}")]

if args.hard_hint_ablation or args.evidence_ablation:
    data_c1 = root / "data-c1"
    data_hard = root / "data-hard"
    subprocess.run([sys.executable, str(root / "scripts/ner/corpus_c1.py"), "--out", str(data_c1)], check=True)
    subprocess.run([
        sys.executable, str(root / "scripts/ner/corpus_hard.py"), "--base",
        str(data_c1), "--out", str(data_hard),
        *(["--address-context"] if args.evidence_ablation else []),
    ], check=True)
    runs = [("data-hard", "corpus_hard.py", f"hard-w{args.width}"),
            ("data-hard", "corpus_hard.py", f"hints-hard-w{args.width}")]

if args.evidence_ablation:
    runs = [("data-hard", "corpus_hard.py", f"typed-w{args.width}"),
            ("data-hard", "corpus_hard.py", f"evidence-w{args.width}")]

for data_dir, generator, output_dir in runs:
    data = root / data_dir
    if not data.exists():
        subprocess.run([sys.executable, str(root / "scripts/ner" / generator), "--out", str(data)], check=True)
    hints = ["--rule-hints"] if output_dir.startswith("hints-") else []
    if args.evidence_ablation:
        hints = ["--typed-hints", "--hint-document-drop", "0.15"]
        if output_dir.startswith("evidence-"):
            hints.append("--hint-evidence")
    subprocess.run([
        sys.executable, str(root / "scripts/ner/train_tcn.py"), "--data", str(data),
        "--out", str(root / output_dir), "--width", str(args.width), "--scale", str(args.scale), *hints,
    ], cwd=root, env=os.environ | {"PYTHONPATH": str(root)}, check=True)
