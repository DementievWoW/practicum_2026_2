"""Static regression tests for the revised 074 plan."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
BUILD = "practicum-074-plan-build.py"
CHECK = "practicum-074-plan-check.py"
DATA = "practicum-074-plan.json"
SOURCE = (DOC / BUILD).read_text()
MUTATIONS = {
    "lost_shift": ("box[j]+delta[j % 2]", "box[j]"),
    "pitch": ("step=[30,40]", "step=[8,40]"),
    "clip": ("box[j] = q", "box[j] = 0 if q == -2 else q"),
    "lost_y": ("d if axis in axes", 'd if axis in axes and not (style=="E" and axis=="y")'),
}


def run(args, cwd):
    return subprocess.run([sys.executable, "-B", *args], cwd=cwd, capture_output=True)


def main():
    results = {}
    for name, (old, new) in MUTATIONS.items():
        assert SOURCE.count(old) == 1
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            (docs / BUILD).write_text(SOURCE.replace(old, new))
            (docs / CHECK).write_bytes((DOC / CHECK).read_bytes())
            (docs / "practicum-073-plan-fix.json").write_bytes((DOC / "practicum-073-plan-fix.json").read_bytes())
            built = run([BUILD], docs)
            assert built.returncode == 0, built.stderr.decode()
            check = run([CHECK], docs)
            assert check.returncode != 0 and b"AssertionError" in check.stderr, (name, check.stderr)
            results[name] = dict(build_exit=built.returncode, check_exit=check.returncode)
    print(json.dumps(results, sort_keys=True, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    main()
