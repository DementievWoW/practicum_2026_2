import subprocess
import unittest

from colab_rotation import rotating_gpu


class RotationTest(unittest.TestCase):
    def setUp(self):
        self.t = 0
        self.requests = []
        self.active = None
        self.responses = []

    def run_cli(self, cmd, *args):
        if cmd == 'sessions':
            return 0, f'[{self.active}]' if self.active else 'No active sessions found on server'
        if cmd == 'stop':
            self.assertEqual(args, ('-s',self.active))
            self.active = None
            return 0, ''
        self.requests.append((self.t,args[-1]))
        response = self.responses.pop(0)
        if response == 'timeout':
            self.active = args[1]
            raise subprocess.TimeoutExpired('new', 90)
        if not response:
            self.active = args[1]
        return int(bool(response)), response

    def wait(self, seconds):
        self.t += seconds

    def lease(self):
        return rotating_gpu(run=self.run_cli, clock=lambda:self.t, wait=self.wait)

    def test_round_robin_and_release(self):
        self.responses = ['503']*4 + ['']
        with self.lease() as (name,gpu):
            self.assertEqual((self.active,gpu),(name,'A100'))
        self.assertEqual(self.requests,[(0,'A100'),(10,'G4'),(20,'L4'),(30,'T4'),(40,'A100')])
        self.assertIsNone(self.active)

    def test_429_stops(self):
        self.responses = ['HTTP 429']
        with self.assertRaises(RuntimeError), self.lease():
            self.fail()
        self.assertEqual(len(self.requests),1)

    def test_ambiguous_request_released(self):
        self.responses = ['timeout']
        with self.assertRaises(subprocess.TimeoutExpired), self.lease():
            self.fail()
        self.assertIsNone(self.active)
        self.assertEqual(len(self.requests),1)

    def test_training_failure_releases(self):
        self.responses = ['']
        with self.assertRaises(ValueError), self.lease():
            raise ValueError('training')
        self.assertIsNone(self.active)
