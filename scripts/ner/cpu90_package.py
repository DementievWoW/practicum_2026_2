"""Assemble the contest sources from explicit file includes in .dockerignore."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[2]


def files():
    yield from ("README.md", "Dockerfile", ".dockerignore")
    for line in (ROOT / ".dockerignore").read_text().splitlines():
        if line.startswith("!") and not line.endswith("/"):
            name = line[1:]
            path = ROOT / name
            # Only experimental 47a/48b builds require this extra checkpoint.
            if name == "experiments/ner/field47/mlp.npz" and not path.exists() and not path.is_symlink():
                continue
            if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT)
                    or Path(name).is_absolute() or ".." in Path(name).parts or "*" in name):
                raise ValueError(f"Only explicit project files are supported: {line}")
            yield name


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    args.archive.parent.mkdir(exist_ok=True, parents=True)
    names = list(files())
    if len(set(names)) != len(names) or "predict.py" not in names:
        raise ValueError("Invalid source selection")
    with ZipFile(args.archive, "x", ZIP_DEFLATED, compresslevel=6) as z:
        for name in names:
            z.write(ROOT/name, name)
    with ZipFile(args.archive) as z:
        if z.testzip() is not None or any(z.read(name) != (ROOT/name).read_bytes() for name in names):
            raise ValueError("Archive verification failed")
    print(len(names), "files verified,", args.archive.stat().st_size, "bytes")
