"""Native C++20 parity and equal-thread-count benchmark for multiscale fusion."""

import ctypes as C
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from cpu_fusion_multiscale import MultiScaleFusion


FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')


class NativeMultiScale:
    def __init__(self, library, head, workers=1):
        if workers not in (1, 3, 6):
            raise ValueError('workers must be 1, 3 or 6')
        self.library = C.CDLL(str(Path(library).resolve()))
        self.forward = self.library.cpu_fusion_multiscale_forward
        self.forward.restype = None
        self.forward.argtypes = [FLOATS, FLOATS, C.c_size_t, C.c_size_t, C.c_size_t, C.c_int,
                                 *([FLOATS] * 7)]
        self.workers = workers
        state = head.state_dict()
        self.gates = head.gate_logits.softmax(0).detach().cpu().contiguous().numpy().copy()
        self.weights = [torch.stack([state[f'branches.{s}.weight'] for s in range(3)]).detach().cpu().contiguous().numpy().copy(),
                        torch.stack([state[f'branches.{s}.bias'] for s in range(3)]).detach().cpu().contiguous().numpy().copy()]
        self.weights.extend(state[f'mix.{layer}.{key}'].detach().cpu().contiguous().numpy().copy()
                            for layer in (0, 2) for key in ('weight', 'bias'))
        expected = [(3, 8, 3, 3), (3, 8), (8, 10), (8,), (1, 8), (1,)]
        if [x.shape for x in self.weights] != expected or any(x.dtype != np.float32 for x in self.weights):
            raise ValueError('Unexpected multiscale checkpoint tensor shapes/dtypes')

    def __call__(self, x):
        if x.device.type != 'cpu' or x.dtype != torch.float32 or x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError('Expected CPU FP32 [batch, length, tags, 3]')
        data = x.detach().contiguous().numpy()
        out = np.empty(data.shape[:-1], dtype=np.float32)
        self.forward(data, out, *out.shape, self.workers, self.gates, *self.weights)
        return torch.from_numpy(out)


@torch.inference_mode()
def benchmark(library, head, batches, workers):
    torch.set_num_threads(workers)
    native = NativeMultiScale(library, head, workers)
    max_error, mismatch, tokens = 0., 0, 0
    for batch in batches:
        expected, actual = head(batch), native(batch)
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
        max_error = max(max_error, (actual - expected).abs().max().item())
        valid = batch[..., 0].sum(-1) > 0
        mismatch += ((actual.argmax(-1) != expected.argmax(-1)) & valid).sum().item()
        tokens += valid.sum().item()
    elapsed = {'torch': [], 'native': []}
    for rep in range(5):
        variants = [('torch', head), ('native', native)]
        for name, predict in variants if rep % 2 == 0 else variants[::-1]:
            start = perf_counter()
            for batch in batches:
                predict(batch)
            elapsed[name].append(perf_counter() - start)
    medians = {name: median(values) for name, values in elapsed.items()}
    return {'workers': workers, 'max_logit_error': max_error, 'bio_mismatches': mismatch,
            'tokens': tokens, 'torch_median_ms': medians['torch'] * 1000,
            'native_median_ms': medians['native'] * 1000,
            'speedup_vs_torch': medians['torch'] / medians['native']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, nargs=2, required=True)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.report.exists():
        parser.error('Report path must be unused')
    packed = torch.load(args.fit, map_location='cpu', weights_only=True)
    batches = [packed[0][0], packed[-1][0]]
    torch.manual_seed(2026)
    edge_batches = [torch.rand(2, length, 103, 3) for length in (1, 2)]
    batches.extend(edge_batches)
    results = {}
    for path in args.checkpoints:
        name = path.stem
        if name not in ('multiscale-42', 'multiscale-137'):
            parser.error(f'Expected real learned multiscale seed checkpoint: {path.name}')
        head = MultiScaleFusion().eval()
        head.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        results[name] = {}
        for workers in (1, 3, 6):
            results[name][str(workers)] = benchmark(args.library, head, batches, workers)
    report = {'scope': 'learned checkpoints, fit tensor batches, equal Torch/native CPU thread count',
              'edge_lengths': [1, 2],
              'checkpoints': [path.name for path in args.checkpoints], 'results': results}
    with args.report.open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write('\n')


if __name__ == '__main__':
    main()
