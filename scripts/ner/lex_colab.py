"""Run the synthetic LexTCN pilot on a single Colab GPU via google-colab-cli 0.8.1."""

import argparse
import subprocess
import tempfile
import zipfile
from pathlib import Path

CLI = """import sys,runpy,shutil,socket
orig=socket.getaddrinfo
socket.getaddrinfo=lambda host,port,family=0,*a,**kw:orig(host,port,family or socket.AF_INET,*a,**kw)
sys.argv[0]='colab'
runpy.run_path(shutil.which('colab'),run_name='__main__')"""


def colab(*args, code="", timeout=90):
    subprocess.run(
        ["uvx", "--offline", "--from", "google-colab-cli", "python", "-c", CLI, *args],
        input=code,
        text=True,
        timeout=timeout,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu", choices=["L4", "T4", "G4", "A100"])
    parser.add_argument(
        "--v3", action="store_true", help="Run only the synthetic 51-class paired study"
    )
    parser.add_argument(
        "--reuse-own-session",
        action="store_true",
        help="Use and release our interrupted lex-pilot-v1 VM",
    )
    args = parser.parse_args()
    out = Path("experiments/ner/v3-gpu" if args.v3 else "experiments/ner/lex-pilot")
    out.mkdir(exist_ok=True)
    expected = {f"E{i}.pt" for i in range(12)}
    if args.v3:
        expected = {f"{m}-{s}.pt" for m in ("clean", "mixed") for s in (42, 137, 431)}
    if any((out / name).exists() for name in expected):
        raise FileExistsError("Archive existing pilot checkpoints first")
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "pilot.zip"
        result = Path(tmp) / "result.zip"
        with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
            modules = (
                ("v3_gpu", "lex51_ocr")
                if args.v3
                else ("lex_run", "lex_features", "pii_names", "tcn", "corpus")
            )
            for name in modules:
                z.write(f"scripts/ner/{name}.py", f"{name}.py")
            if args.v3:
                z.write("experiments/ner/lex51-data/train.jsonl", "train.jsonl")
            for split in () if args.v3 else ("train", "dev", "transfer"):
                z.write(
                    f"experiments/ner/lex-data/{split}.jsonl", f"data/{split}.jsonl"
                )
        # Refuse ambiguous state or concurrent jobs instead of touching another session.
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
        session = ("-s", "lex-v3-51" if args.v3 else "lex-pilot-v1")
        if args.reuse_own_session:
            if f"[{session[1]}]" not in status.stdout + status.stderr:
                raise RuntimeError("Cannot find interrupted session")
        else:
            if (
                "No active sessions found on server"
                not in status.stdout + status.stderr
            ):
                raise RuntimeError(
                    "Expected empty account, check sessions before proceeding"
                )
            colab("new", *session, "--gpu", args.gpu)
        try:
            colab("upload", *session, str(bundle), "/content/pilot.zip")
            colab(
                "exec",
                *session,
                timeout=900,
                code="""import zipfile, subprocess, sys, pathlib, torch
print(torch.cuda.get_device_name(),torch.__version__,flush=True)
with zipfile.ZipFile('/content/pilot.zip') as z:
    z.extractall('/content/pilot')
v3 = pathlib.Path('/content/pilot/v3_gpu.py').exists()
command = ['v3_gpu.py'] if v3 else ['lex_run.py','train','--data','data','--out','result','--device','cuda']
with subprocess.Popen([sys.executable,*command],cwd='/content/pilot',stdout=subprocess.PIPE,text=True) as proc:
    for line in proc.stdout:
        print(line.strip(),flush=True)
    assert proc.wait()==0
with zipfile.ZipFile('/content/result.zip','w',zipfile.ZIP_DEFLATED) as z:
    for path in pathlib.Path('/content/pilot' if v3 else '/content/pilot/result').glob('*.pt'):
        z.write(path,path.name)
""",
            )
            colab("download", *session, "/content/result.zip", str(result), timeout=150)
            with zipfile.ZipFile(result) as z:
                if set(z.namelist()) != expected or z.testzip():
                    raise ValueError("Incomplete training results")
                z.extractall(out)
        finally:
            colab("stop", *session)
            colab("sessions")


if __name__ == "__main__":
    main()
