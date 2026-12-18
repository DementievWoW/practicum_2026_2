"""One owned Colab VM, synthetic train only. Download after each model."""

import argparse
import hashlib
import subprocess
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

from colab_rotation import rotating_gpu
from lex_colab import CLI, colab

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "experiments/ner/cycle"


def train(gpu, kind, counts):
    dest = BASE / "bert"
    dest.mkdir(exist_ok=True)
    name = "cycle-strict-" + kind
    session = ("-s", name)
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "train.zip"
        with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(ROOT / "scripts/ner/cycle_bert.py", "cycle_bert.py")
            z.write(BASE / "data/train.jsonl", "data/train.jsonl")
            z.write(BASE / "data/labels.json", "data/labels.json")
        status = subprocess.run(
            [
                "uvx",
                "--offline",
                "--from",
                "google-colab-cli",
                "python",
                "-c",
                CLI,
                "sessions",
            ],
            input="",
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        if "No active sessions found on server" not in status.stdout + status.stderr:
            raise RuntimeError("Check active sessions first")
        with ExitStack() as cleanup:
            if gpu == 'auto':
                name, _ = cleanup.enter_context(rotating_gpu())
                session = ('-s',name)
            else:
                colab("new", *session, "--gpu", gpu)
                cleanup.callback(colab, 'sessions')
                cleanup.callback(colab, 'stop', *session)
            colab("upload", *session, str(bundle), "/content/train.zip", timeout=180)
            for count in counts:
                code = f"""import sys, subprocess, zipfile, torch, pathlib, hashlib
print(torch.cuda.get_device_name(),torch.__version__,flush=True)
with zipfile.ZipFile('/content/train.zip') as z:
    z.extractall('/content/cycle')
root=pathlib.Path('/content/cycle')
out=root/'result{count}'
command=[sys.executable,'-u','cycle_bert.py','--data','data','--out',str(out),'--labels','{count}','--device','cuda','--epochs','2','--model','{kind}']
command += ['--batch-size','64']
with subprocess.Popen(command,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as p:
    for line in p.stdout:
        print(line.rstrip(),flush=True)
    if p.wait(): raise RuntimeError('training failed')
with zipfile.ZipFile('/content/model.zip','w') as z:
    for path in out.rglob('*'):
        if path.is_file(): z.write(path,path.relative_to(out))
print('artifact',hashlib.sha256(pathlib.Path('/content/model.zip').read_bytes()).hexdigest(),flush=True)
"""
                colab("exec", *session, "--timeout", "1200", code=code, timeout=5400)
                result = Path(tmp) / f"model{count}.zip"
                colab(
                    "download", *session, "/content/model.zip", str(result), timeout=900
                )
                print(
                    "download",
                    hashlib.sha256(result.read_bytes()).hexdigest(),
                    flush=True,
                )
                with zipfile.ZipFile(result) as z:
                    if (
                        not z.namelist()
                        or z.testzip()
                        or any(
                            not (dest / n).resolve().is_relative_to(dest.resolve())
                            or (dest / n).exists()
                            for n in z.namelist()
                        )
                    ):
                        raise ValueError("Unsafe, conflicting or missing artifact")
                    z.extractall(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", choices=["auto", "L4", "T4", "G4", "A100"])
    parser.add_argument("kind", choices=["tiny2", "large"])
    parser.add_argument(
        "--labels", type=int, nargs="+", choices=[51, 70], default=[51, 70]
    )
    args = parser.parse_args()
    train(args.gpu, args.kind, args.labels)
