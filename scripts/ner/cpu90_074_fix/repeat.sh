#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE
cpu=$(python3 -B -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -cp "$cpu" $$ >/dev/null
python3 -B - <<'PY'
import os, subprocess, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory() as name:
    root = Path(name)
    for seed in ("73","119"):
        subprocess.run(["python3","-B","scripts/ner/cpu90_074_fix/experiment.py",str(root/seed)],
                       env=dict(os.environ,PYTHONHASHSEED=seed),check=True)
    for seed in ("73","119"):
        with (root/seed/"mutations.json").open("w") as out:
            subprocess.run(["python3","-B","scripts/ner/cpu90_074_fix/test_repair.py"],
                           env=dict(os.environ,PYTHONHASHSEED=seed),stdout=out,check=True)
    subprocess.run(["diff","-qr",str(root/"73"),str(root/"119")],check=True)
    subprocess.run(["diff","-qr",str(root/"73"),"docs/evidence/practicum-074-fix"],check=True)
print("074: two identical runs matching evidence")
PY
