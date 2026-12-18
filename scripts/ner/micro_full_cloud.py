"""One T4, one verified transfer of synthetic tensors, two sequential jobs."""

import gzip
import json
import shutil
import signal
import tempfile
from pathlib import Path

from colab_disputes_train import (
    REMOTE,
    checkpoint_sha,
    download_epoch,
    output_lock,
    rotation_command,
    sha256,
    transfer,
)
from colab_rotation import rotating_gpu
from lex_colab import colab
from micro_t4 import sessions

BASE = Path("experiments/ner/ml_scraber/micro-full")
DATA_SHA = "45855fe1c8cc11262c62648db82a1982560dfaae5d84e75df3b747982c90202c"


def send_archive(session, archive, folder):
    hashes = []
    with archive.open("rb") as f:
        while chunk := f.read(2 * 1024**2):
            part = folder / f"tensors.{len(hashes):04d}"
            part.write_bytes(chunk)
            hashes.append(sha256(part))
            transfer("upload", session, part, REMOTE / part.name)
    info = folder / "tensors.json"
    info.write_text(json.dumps({"hashes": hashes}))
    transfer("upload", session, info, REMOTE / info.name)
    return sha256(archive)


def run():
    manifest = json.loads((BASE / "manifest.json").read_text())
    if (
        manifest["rows"] != 210200
        or manifest["sha256"] != DATA_SHA
        or sha256(BASE / "train.pt") != DATA_SHA
    ):
        raise ValueError("Unverified full training data")
    jobs = []
    for width in (128, 256):
        dest = BASE / f"w{width}.pt"
        if dest.exists():
            checkpoint_sha(dest)
        else:
            jobs.append((width, dest))
    if not jobs:
        return
    scripts = [
        Path(__file__).with_name(f"{module}.py")
        for module in ("micro_train", "micro_full")
    ]
    digests = {path.name: sha256(path) for path in scripts}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        archive = folder / "tensors.gz"
        with (
            (BASE / "train.pt").open("rb") as src,
            gzip.open(archive, "wb", compresslevel=3) as dst,
        ):
            shutil.copyfileobj(src, dst, 1024**2)
        print("Compressed train bytes:", archive.stat().st_size, flush=True)
        if sessions(rotation_command):
            raise RuntimeError("Another Colab job is present")
        with rotating_gpu(order=("T4",), window=600, run=rotation_command) as (name, _):
            session = ("-s", name)

            def execute(code):
                colab("exec", *session, "--timeout", "1200", timeout=1500, code=code)

            prelude = f"""import gzip, hashlib, json, shutil, subprocess, sys, torch
from pathlib import Path
root = Path({str(REMOTE)!r})
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
"""
            execute(
                prelude
                + """assert 'T4' in torch.cuda.get_device_name()
print(torch.cuda.get_device_name(),flush=True)
root.mkdir(exist_ok=True)
"""
            )
            for path in scripts:
                transfer("upload", session, path, REMOTE / path.name)
            compressed_sha = send_archive(session, archive, folder)
            execute(
                prelude
                + f"""for file,expected in {digests!r}.items():
    assert digest(root/file)==expected
meta=json.loads((root/'tensors.json').read_text())
with (root/'tensors.gz').open('wb') as dst:
    for i,expected in enumerate(meta['hashes']):
        path=root/('tensors.%04d'%i)
        assert digest(path)==expected
        dst.write(path.read_bytes())
assert digest(root/'tensors.gz')=={compressed_sha!r}
with gzip.open(root/'tensors.gz','rb') as src, (root/'train.pt').open('wb') as dst:
    shutil.copyfileobj(src,dst,1024**2)
assert digest(root/'train.pt')=={DATA_SHA!r}
subprocess.run([sys.executable,'-m','pip','install','-q','mup==1.0.0'],check=True,timeout=300)
print('Input verified',flush=True)
"""
            )
            for width, dest in jobs:
                execute(
                    prelude
                    + f"""with subprocess.Popen([sys.executable,'-u','micro_full.py','--width','{width}','--digest',{DATA_SHA!r}], cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True) as worker:
    for line in worker.stdout: print(line.rstrip(),flush=True)
    if worker.wait(): raise RuntimeError('Training failed')
result=root/'result.pt'
meta={{'sha256':digest(result),'sizes':[],'hashes':[]}}
with result.open('rb') as f:
    while chunk:=f.read(8*1024**2):
        (root/('result-{width}.%04d'%len(meta['sizes']))).write_bytes(chunk)
        meta['sizes'].append(len(chunk))
        meta['hashes'].append(hashlib.sha256(chunk).hexdigest())
(root/'result-{width}.json').write_text(json.dumps(meta))
print('Checkpoint ready', meta['sha256'], flush=True)
"""
                )
                download_epoch(session, width, dest, folder)


if __name__ == "__main__":

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    with output_lock(BASE):
        run()
