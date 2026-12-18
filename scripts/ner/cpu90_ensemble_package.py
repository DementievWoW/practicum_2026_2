"""Create a reproducible offline text-model add-on for the frozen CPU90-11b image."""
import argparse
import hashlib
from importlib.metadata import distribution
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = """FROM practicum-cpu:cpu90-11b
WORKDIR /app
COPY scripts/ner/ scripts/ner/
COPY experiments/ experiments/
COPY checksums.txt /app/checksums-micro.txt
RUN sha256sum --strict -c checksums-micro.txt && \\
    python scripts/ner/cpu90_ensemble_cli.py --help >/dev/null
CMD ["python", "scripts/ner/cpu90_ensemble_cli.py", "--input", "/data/input", "--output", "/data/output"]
"""
MUP = ("__init__.py", "layer.py", "shape.py", "infshape.py", "optim.py", "init.py")


def contents():
    dist = distribution("mup")
    if dist.version != "1.0.0":
        raise ValueError("Expected mup==1.0.0")
    license_file, = [f for f in dist.files if f.name == "LICENSE" and ".dist-info" in str(f)]
    files = {"scripts/ner/mup/LICENSE": license_file.locate().read_bytes()}
    for name in MUP:
        files["scripts/ner/mup/" + name] = Path(dist.locate_file("mup/" + name)).read_bytes()
    # The six modules imported by mup 1.0.0 and its unmodified MIT license.
    if hashlib.sha256(b"".join(files.values())).hexdigest() != "e9310b942834fe92133293dcaa98c967b43f00cef5dfdc9fa2cf1429d4d96c72":
        raise ValueError("Unexpected mup sources or license")
    for name in ("cpu90_ensemble_cli.py", "paired_v3_train.py", "micro_train.py"):
        key = "scripts/ner/" + name
        files[key] = (ROOT / key).read_bytes()
    for name in ("manifest.json", "w128.pt", "w128.sha256", "w256.pt", "w256.sha256"):
        key = "experiments/ner/ml_scraber/micro-full/" + name
        files[key] = (ROOT / key).read_bytes()
    files["checksums.txt"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode()
    files["Dockerfile"] = DOCKERFILE.encode()
    files["README.md"] = (ROOT / "docs/cpu90-ensemble.md").read_bytes()
    return files


def package(path):
    files = contents()
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "x") as archive:
        for name, data in sorted(files.items()):
            info = ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=6)
    with ZipFile(path) as archive:
        if archive.namelist() != sorted(files) or any(archive.read(k) != v for k, v in files.items()):
            raise ValueError("Package verification failed")
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, sep="  ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    package(p.parse_args().archive)
