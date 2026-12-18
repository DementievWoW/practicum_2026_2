"""Host-only T4 launcher. Run from the repository root; evaluation stays local.

Launch both: python scripts/ner/micro_t4.py
Resume one: python scripts/ner/micro_t4.py --width 256
Only verified existing checkpoints are skipped. Failed training is never retried.
"""

import argparse
import concurrent.futures
import gzip
import json
import re
import signal
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from uuid import uuid4

from colab_disputes_train import (
    CHUNK,
    checkpoint_sha,
    join_file,
    output_lock,
    publish,
    sha256,
    transfer,
    valid_sha,
)
from colab_rotation import cli
from lex_colab import colab

BASE = Path("experiments/ner/ml_scraber/micro")
SCRIPT = Path("scripts/ner/micro_train.py")
REMOTE = Path("/content/micro")


def sessions(run):
    """Parse every server assignment, including untracked [?] sessions; fail closed."""
    rc, text = run("sessions")
    if rc:
        raise RuntimeError("Cannot verify all account sessions")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines == ["[colab] No active sessions found on server."]:
        return []
    found = []
    for line in lines:
        match = re.fullmatch(r"\[([^\]]+)\] (\S+) \| Hardware: (\S+) \| .+", line)
        if not match:
            raise RuntimeError("Unrecognized account session listing; refusing allocation")
        found.append(match.groups())
    if not found:
        raise RuntimeError("Empty account session response")
    return found


class Allocator:
    def __init__(self, *, run=cli, wait=time.sleep, clock=time.monotonic,
                 interval=10, window=600):
        if interval < 10 or window <= 0:
            raise ValueError("Allocation interval must be >=10 seconds and window positive")
        self.run, self.wait, self.clock = run, wait, clock
        self.interval, self.window = interval, window
        self.lock = threading.Lock()
        self.owned = set()
        self.next_request = 0
        self.blocked = False

    def acquire(self, name):
        # This lock also protects the CLI's shared local session store from stop/new races.
        with self.lock:
            deadline = self.clock() + self.window
            while self.clock() < deadline:
                if self.blocked:
                    raise RuntimeError("An earlier allocation is unresolved; refusing another")
                active = sessions(self.run)
                if any(alias not in self.owned for alias, _, _ in active):
                    raise RuntimeError("Another account job is present; skipping allocation")
                if len(active) >= 2:
                    return False
                delay = self.next_request - self.clock()
                if delay > 0:
                    self.wait(delay)
                    continue  # Recheck account state after waiting.
                self.next_request = self.clock() + self.interval
                self.owned.add(name)  # Cleanup must reconcile even when POST raises.
                print(f"Requesting T4 [{name}]", flush=True)
                try:
                    rc, text = self.run("new", "-s", name, "--gpu", "T4")
                    after = sessions(self.run)
                except BaseException:
                    self.blocked = True
                    raise
                ours = [row for row in after if row[0] == name]
                if rc == 0 and len(ours) == 1 and ours[0][2] == "T4":
                    if len(after) > 2 or any(a not in self.owned for a, _, _ in after):
                        raise RuntimeError("Account changed during allocation; releasing our T4")
                    return True
                if ours or any(a not in self.owned for a, _, _ in after):
                    self.blocked = True
                    raise RuntimeError("Uncertain allocation; no further allocation requests")
                self.owned.remove(name)
                if rc == 0:
                    self.blocked = True
                    raise RuntimeError("Successful allocation absent from account listing")
                if re.search(r"\b412\b|precondition failed|too many.*sessions", text, re.IGNORECASE):
                    print("Colab session limit: finish the current T4, then rerun the missing width.",
                          flush=True)
                    return False
                if not re.search(r"\b503\b", text):
                    raise RuntimeError("T4 allocation refused; not retrying")
                print("T4 HTTP 503; retrying no sooner than 10 seconds.", flush=True)
            raise TimeoutError("T4 allocation window expired")

    def release(self, name):
        with self.lock:
            if name not in self.owned:
                return
            # Retry release only, never training. Verify absence even if stop times out.
            for _ in range(2):
                try:
                    self.run("stop", "-s", name)
                except (OSError, RuntimeError, subprocess.SubprocessError, KeyboardInterrupt):
                    print(f"Checking server after interrupted release of {name}", flush=True)
                try:
                    active = sessions(self.run)
                except (OSError, RuntimeError, subprocess.SubprocessError):
                    print(f"Could not verify release of {name}; checking again", flush=True)
                    continue
                if not any(a == name for a, _, _ in active):
                    if any(a == "?" for a, _, _ in active):
                        break  # An uncertain POST may have left an untracked assignment.
                    self.owned.remove(name)
                    print(f"Verified release [{name}]", flush=True)
                    return
            self.blocked = True
            raise RuntimeError(f"Cannot confirm release of {name}; inspect Colab sessions before rerun")


def verify_inputs(base=BASE, script=SCRIPT):
    if not script.is_file():
        raise FileNotFoundError(script)
    expected = json.loads((base / "manifest.json").read_text())["sha256"]
    if not valid_sha(expected) or sha256(base / "train.pt") != expected:
        raise ValueError("train.pt does not match manifest.json sha256")
    return expected


def worker_code(width, digest, script_digest):
    # All transfer support is inline: no helper, manifest, eval data or bundle is uploaded.
    return f"""import gzip, hashlib, importlib.metadata, json, os, subprocess
from pathlib import Path
import torch
root = Path({str(REMOTE)!r})
os.chdir(root)
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(), 'T4 required'
Path('train.pt').write_bytes(gzip.decompress(Path('train.pt.gz').read_bytes()))
for filename, expected in [('train.pt', {digest!r}), ('micro_train.py', {script_digest!r})]:
    with open(filename, 'rb') as source:
        assert hashlib.file_digest(source, 'sha256').hexdigest() == expected, 'Upload SHA mismatch'
try:
    installed = importlib.metadata.version('mup')
except importlib.metadata.PackageNotFoundError:
    installed = None
if installed != '1.0.0':
    subprocess.run(['python', '-m', 'pip', 'install', 'mup==1.0.0'], check=True, timeout=600)
subprocess.run(['python', '-u', 'micro_train.py', '--width', {str(width)!r},
                '--data', 'train.pt', '--out', 'result.pt'], check=True, timeout=14400)
digest, sizes, hashes = hashlib.sha256(), [], []
with open('result.pt', 'rb') as source:
    while block := source.read({CHUNK}):
        Path(f'result.{{len(sizes):04d}}').write_bytes(block)
        sizes.append(len(block))
        hashes.append(hashlib.sha256(block).hexdigest())
        digest.update(block)
Path('result.json').write_text(json.dumps({{'sha256': digest.hexdigest(),
                                         'sizes': sizes, 'hashes': hashes}}))
print('Result ready for verified chunked download', flush=True)
"""


def download(session, dest, tmp):
    info = tmp / "result.json"
    transfer("download", session, REMOTE / info.name, info)
    if info.stat().st_size > 32768:
        raise ValueError("Oversized result manifest")
    meta = json.loads(info.read_text())
    chunk = tmp / "download.part"

    def fetch(i):
        transfer("download", session, REMOTE / f"result.{i:04d}", chunk)
        return chunk

    partial = dest.with_suffix(".partial")
    try:
        digest = join_file(meta, partial, fetch)
        publish(partial, dest, digest)
    finally:
        partial.unlink(missing_ok=True)


def run_width(width, allocator, digest, *, base=BASE, script=SCRIPT):
    name = f"micro-w{width}-{uuid4().hex[:12]}"
    session = ("-s", name)
    try:
        if not allocator.acquire(name):
            return False
        print(f"Width {width}: T4 [{name}]", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"micro-w{width}-") as temp:
            script_digest = sha256(script)
            colab("exec", *session, code=f"from pathlib import Path\nPath({str(REMOTE)!r}).mkdir()")
            transfer("upload", session, script, REMOTE / "micro_train.py")
            archive = Path(temp)/'train.pt.gz'
            archive.write_bytes(gzip.compress((base/'train.pt').read_bytes(), compresslevel=3, mtime=0))
            print(f'Width {width}: uploading {archive.stat().st_size} bytes', flush=True)
            transfer("upload", session, archive, REMOTE / archive.name)
            print(f'Width {width}: inputs uploaded', flush=True)
            colab("exec", *session, "--timeout", "15300", timeout=15400,
                  code=worker_code(width, digest, script_digest))
            download(session, base / f"w{width}.pt", Path(temp))
        return True
    finally:
        allocator.release(name)


def launch(widths, allocator, digest, *, base=BASE, script=SCRIPT):
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(run_width, w, allocator, digest, base=base, script=script): w
                for w in widths}
        for future in concurrent.futures.as_completed(jobs):
            width = jobs[future]
            try:
                if not future.result():
                    failed.append(width)
            except Exception as exc:  # noqa: BLE001 - sanitize remote errors at worker boundary
                # CLI failures can contain proxy credentials. Never print their payloads.
                print(f"Width {width} failed ({type(exc).__name__}); not retried.", flush=True)
                failed.append(width)
    return failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(128, 256), action="append",
                        help="Launch only this missing width; repeat to select both")
    parser.add_argument("--allocation-window", type=float, default=600)
    args = parser.parse_args(argv)
    allocator = Allocator(window=args.allocation_window)
    with output_lock(BASE):
        widths = []
        for width in dict.fromkeys(args.width or (128, 256)):
            dest = BASE / f"w{width}.pt"
            if dest.exists():
                checkpoint_sha(dest)
                print(f"Skipping verified {dest}", flush=True)
            else:
                widths.append(width)
        if not widths:
            return 0
        digest = verify_inputs()
        # Refuse unrelated jobs before submitting either worker.
        if sessions(allocator.run):
            print("Another account job is present; skipped both allocations.", flush=True)
            return 1
        failed = launch(widths, allocator, digest)
        for width in sorted(failed):
            print(f"Resume missing width: python scripts/ner/micro_t4.py --width {width}")
        if allocator.owned:
            raise RuntimeError("Unverified session release; inspect Colab sessions before rerun")
        if not failed:
            print("Checkpoints verified locally. Root runner should now perform local evaluation.")
        return int(bool(failed))


if __name__ == "__main__":
    def terminate(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit("Interrupted; check sessions and rerun only missing widths.") from None
    except Exception as exc:  # noqa: BLE001 - do not expose credentials in CLI output
        raise SystemExit(f"Launcher failed ({type(exc).__name__}); inspect sessions before rerun.") from None
