"""Offline tests only: never invoke the Colab CLI or training."""

import hashlib
import json
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import micro_t4 as m


class FakeCLI:
    def __init__(self, responses=()):
        self.active = {}
        self.responses = list(responses)
        self.calls = []
        self.time = 0

    def __call__(self, cmd, *args):
        self.calls.append((self.time, cmd, args))
        if cmd == "sessions":
            return 0, "\n".join(
                f"[{a}] endpoint-{a} | Hardware: {gpu} | Shape: default | Variant: GPU"
                for a, gpu in self.active.items()
            ) or "[colab] No active sessions found on server."
        name = args[1]
        if cmd == "stop":
            self.active.pop(name, None)
            return 0, ""
        response = self.responses.pop(0) if self.responses else "ok"
        if response in ("ok", "timeout", "ambiguous"):
            self.active[name] = "T4"
        if response == "timeout":
            raise subprocess.TimeoutExpired("new", 90)
        return (0, "") if response == "ok" else (1, response)

    def wait(self, seconds):
        self.time += seconds

    def allocator(self):
        return m.Allocator(run=self, clock=lambda: self.time, wait=self.wait, window=30)


class AllocationTests(unittest.TestCase):
    def test_parallel_requests_serialized_and_at_most_two(self):
        cli = FakeCLI()
        allocator = cli.allocator()
        with m.concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            self.assertTrue(all(pool.map(allocator.acquire, ("a", "b"))))
        self.assertFalse(allocator.acquire("c"))
        requests = [(t, args[-1]) for t, cmd, args in cli.calls if cmd == "new"]
        self.assertEqual(requests, [(0, "T4"), (10, "T4")])
        allocator.release("a")
        allocator.release("b")
        self.assertFalse(cli.active)

    def test_unrelated_and_orphan_sessions_not_touched(self):
        for name in ("someone-else", "?"):
            cli = FakeCLI()
            cli.active[name] = "A100"
            with self.assertRaisesRegex(RuntimeError, "Another account job"):
                cli.allocator().acquire("ours")
            self.assertEqual([cmd for _, cmd, _ in cli.calls], ["sessions"])

    def test_503_retries_t4_only_with_backoff(self):
        cli = FakeCLI(["503", "503", "ok"])
        allocator = cli.allocator()
        self.assertTrue(allocator.acquire("ours"))
        self.assertEqual([(t, args[-1]) for t, cmd, args in cli.calls if cmd == "new"],
                         [(0, "T4"), (10, "T4"), (20, "T4")])
        allocator.release("ours")

    def test_uncertain_allocation_reconciled_and_stopped_without_retry(self):
        for response, error in (("timeout", subprocess.TimeoutExpired),
                                ("ambiguous", RuntimeError)):
            cli = FakeCLI([response])
            allocator = cli.allocator()
            with self.assertRaises(error):
                try:
                    allocator.acquire("ours")
                finally:
                    allocator.release("ours")
            self.assertFalse(cli.active)
            self.assertEqual(sum(cmd == "new" for _, cmd, _ in cli.calls), 1)

    def test_one_session_limit_preserves_first_job(self):
        cli = FakeCLI(["ok", "412 precondition failed"])
        allocator = cli.allocator()
        self.assertTrue(allocator.acquire("first"))
        self.assertFalse(allocator.acquire("second"))
        self.assertEqual(cli.active, {"first": "T4"})
        allocator.release("first")

    def test_auth_failure_not_retried(self):
        cli = FakeCLI(["429"])
        with self.assertRaises(RuntimeError):
            cli.allocator().acquire("ours")
        self.assertEqual(sum(cmd == "new" for _, cmd, _ in cli.calls), 1)

    def test_failed_release_reported(self):
        cli = FakeCLI()
        allocator = cli.allocator()
        allocator.acquire("ours")
        original = allocator.run
        allocator.run = lambda cmd, *args: (1, "") if cmd == "stop" else original(cmd, *args)
        with self.assertRaisesRegex(RuntimeError, "Cannot confirm release"):
            allocator.release("ours")

    def test_fail_closed_session_listing(self):
        for text in ("", "garbage", "[colab] No active sessions found on server.\n[?] orphan"):
            with self.assertRaises(RuntimeError):
                m.sessions(lambda *_, text=text: (0, text))


class WorkerTests(unittest.TestCase):
    def test_successful_worker_download_and_cleanup(self):
        cli = FakeCLI()
        allocator = cli.allocator()
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            script = base / "micro_train.py"
            script.write_bytes(b"# worker")
            (base / 'train.pt').write_bytes(b'toy')
            with patch.object(m, "transfer"), patch.object(m, "colab"), \
                    patch.object(m, "download") as download:
                self.assertTrue(m.run_width(256, allocator, "a" * 64,
                                            base=base, script=script))
                self.assertEqual(download.call_args.args[1], base / "w256.pt")
            self.assertFalse(cli.active)
            self.assertFalse(allocator.owned)

    def test_only_two_uploads_and_training_failure_cleanup(self):
        cli = FakeCLI()
        allocator = cli.allocator()
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            script = base / "micro_train.py"
            script.write_bytes(b"# synthetic worker")
            (base / 'train.pt').write_bytes(b'toy')
            with patch.object(m, "transfer") as transfer, patch.object(m, "colab") as colab:
                colab.side_effect = [None, RuntimeError("training failed")]
                with self.assertRaises(RuntimeError):
                    m.run_width(128, allocator, "a" * 64, base=base, script=script)
            self.assertEqual([c.args[2].name for c in transfer.call_args_list],
                             ["micro_train.py", "train.pt.gz"])
            self.assertEqual(colab.call_count, 2)
            self.assertFalse(cli.active)

    def test_manifest_digest(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            script = base / "micro_train.py"
            script.write_bytes(b"worker")
            (base / "train.pt").write_bytes(b"synthetic features")
            expected = hashlib.sha256(b"synthetic features").hexdigest()
            (base / "manifest.json").write_text(json.dumps({"sha256": expected}))
            self.assertEqual(m.verify_inputs(base, script), expected)
            (base / "train.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                m.verify_inputs(base, script)

    def test_worker_command_and_no_extra_dependencies(self):
        code = m.worker_code(256, "a" * 64, "b" * 64)
        compile(code, "remote-worker", "exec")
        self.assertIn("'--width', '256'", code)
        self.assertIn("['python', '-u', 'micro_train.py'", code)
        self.assertIn("'mup==1.0.0'", code)
        self.assertIn("'--data', 'train.pt', '--out', 'result.pt'", code)

    def test_parallel_workers_and_no_failed_training_retry(self):
        barrier = threading.Barrier(2)
        calls = []

        def worker(width, *_args, **_kwargs):
            calls.append(width)
            barrier.wait(timeout=5)
            if width == 128:
                raise RuntimeError("training failed")
            return True

        with patch.object(m, "run_width", side_effect=worker):
            self.assertEqual(m.launch([128, 256], object(), "digest"), [128])
        self.assertCountEqual(calls, [128, 256])

    def test_chunk_download_sha_and_corruption(self):
        for corrupt in (False, True):
            with tempfile.TemporaryDirectory() as temp:
                tmp = Path(temp)
                dest = tmp / "w128.pt"
                payload = b"checkpoint"
                digest = hashlib.sha256(payload).hexdigest()
                meta = {"sha256": digest, "sizes": [len(payload)], "hashes": [digest]}

                def transfer(_action, _session, source, target, meta=meta, corrupt=corrupt, payload=payload):
                    if source.suffix == ".json":
                        target.write_text(json.dumps(meta))
                    else:
                        target.write_bytes(b"corrupt" if corrupt else payload)

                with patch.object(m, "transfer", side_effect=transfer):
                    if corrupt:
                        with self.assertRaises(ValueError):
                            m.download(("-s", "ours"), dest, tmp)
                        self.assertFalse(dest.exists())
                    else:
                        m.download(("-s", "ours"), dest, tmp)
                        self.assertEqual(m.checkpoint_sha(dest), digest)
                self.assertFalse(dest.with_suffix(".partial").exists())


class MainTests(unittest.TestCase):
    def test_resume_skips_verified_width_and_submits_only_missing(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            (base / "w128.pt").write_bytes(b"verified checkpoint")
            with patch.object(m, "BASE", base), \
                    patch.object(m, "checkpoint_sha") as verify, \
                    patch.object(m, "verify_inputs", return_value="digest"), \
                    patch.object(m, "sessions", return_value=[]), \
                    patch.object(m, "launch", return_value=[256]) as launch:
                self.assertEqual(m.main([]), 1)
                verify.assert_called_once_with(base / "w128.pt")
                self.assertEqual(launch.call_args.args[0], [256])

    def test_corrupt_existing_checkpoint_blocks_launch(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            (base / "w128.pt").write_bytes(b"unverified checkpoint")
            with patch.object(m, "BASE", base), patch.object(m, "launch") as launch:
                with self.assertRaises(FileNotFoundError):
                    m.main(["--width", "128"])
                launch.assert_not_called()

    def test_other_job_skips_all_workers(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(m, "BASE", Path(temp)),
            patch.object(m, "verify_inputs", return_value="digest"),
            patch.object(m, "sessions", return_value=[("?", "endpoint", "T4")]),
            patch.object(m, "launch") as launch,
        ):
            self.assertEqual(m.main([]), 1)
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
