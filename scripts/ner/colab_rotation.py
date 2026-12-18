"""Sequential, rate-limited allocation for a ready Colab workload."""

import os
import re
import subprocess
import time
from contextlib import contextmanager
from uuid import uuid4

from lex_colab import CLI

ORDER = ('A100', 'G4', 'L4', 'T4')


def cli(*args):
    result = subprocess.run(
        ['uvx', '--offline', '--from', 'google-colab-cli', 'python', '-c', CLI, *args],
        input='', text=True, capture_output=True, timeout=90, check=False,
        env={**os.environ, 'COLAB_CLI_ASSIGN_RETRIES': '0'},
    )
    return result.returncode, result.stdout + result.stderr


def state(name, run):
    rc, text = run('sessions')
    if rc:
        raise RuntimeError(f'Cannot verify Colab sessions; check {name} before retrying')
    if f'[{name}]' in text:
        return 'ours'
    if 'No active sessions found on server' in text:
        return 'empty'
    return 'other'


@contextmanager
def rotating_gpu(*, order=ORDER, interval=10, window=1800, run=cli,
                 clock=time.monotonic, wait=time.sleep):
    """One unique alias per job. Never try another type after an uncertain POST."""
    name = 'ml-scraber-' + uuid4().hex[:12]
    deadline = clock() + window
    attempt = 0
    owned = False
    if state(name,run) != 'empty':
        raise RuntimeError('Account is not empty; leaving existing VMs untouched')
    try:
        while clock() < deadline:
            gpu = order[attempt % len(order)]
            attempt += 1
            start = clock()
            print(f'Colab request {attempt}: {gpu} [{name}]', flush=True)
            try:
                rc, text = run('new','-s',name,'--gpu',gpu)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                owned = state(name,run) == 'ours'
                raise
            if rc == 0:
                owned = True
                yield name, gpu
                return
            after = state(name,run)
            if after == 'ours':
                owned = True
                raise RuntimeError('Allocation outcome ambiguous; releasing our VM')
            if after != 'empty':
                raise RuntimeError('Session state changed; stopping rotation')
            if re.search(r'\b(401|403|412|429)\b|quota|retry-after|rate.limit',text,re.IGNORECASE):
                raise RuntimeError('Quota, authorization or server backoff; stopping rotation')
            if not re.search(r'\b503\b|out of capacity|no available (GPU|accelerator)',text,re.IGNORECASE):
                raise RuntimeError(f'Unexpected allocation failure; check {name} before retrying')
            delay = start + interval - clock()
            if delay > 0:
                wait(min(delay,max(0,deadline-clock())))
        raise TimeoutError('No GPU acquired within rotation window')
    finally:
        if owned:
            rc,_ = run('stop','-s',name)
            if state(name,run) == 'ours' or rc:
                raise RuntimeError(f'Could not confirm release of {name}; check sessions')
