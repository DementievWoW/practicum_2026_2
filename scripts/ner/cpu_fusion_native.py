"""Optional C++20 CPU backend and paired benchmark for the experimental head."""

import argparse
import ctypes as C
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

from cpu_fusion import Fusion


FLOATS = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
WEIGHTS = ('context.weight', 'context.bias', 'mix.0.weight', 'mix.0.bias', 'mix.2.weight', 'mix.2.bias')


class NativeFusion:
    def __init__(self, library, head, *, workers=1):
        if not 1 <= workers <= 6:
            raise ValueError('Native head supports 1 to 6 threads')
        self.library = C.CDLL(str(Path(library).resolve()))
        self.forward = self.library.cpu_fusion_forward
        self.forward.restype = None
        self.forward.argtypes = [FLOATS, FLOATS, *([C.c_size_t] * 3), C.c_bool, C.c_bool,
                                 C.c_int, *([FLOATS] * 6)]
        self.early, self.lr, self.workers = head.early, head.lr, workers
        state = head.state_dict()
        self.weights = [state[k].detach().cpu().contiguous().numpy().copy() for k in WEIGHTS]
        expected = [(8, 3, 3), (8,), (8, 10), (8,), (1, 8), (1,)]
        if [w.shape for w in self.weights] != expected or any(w.dtype != np.float32 for w in self.weights):
            raise ValueError('Expected the FP32 Fusion architecture')

    def __call__(self, x):
        if x.device.type != 'cpu' or x.dtype != torch.float32 or x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError('Expected CPU FP32 [batch, length, tags, 3]')
        data = x.detach().contiguous().numpy()
        out = np.empty(data.shape[:-1], dtype=np.float32)
        self.forward(data, out, *out.shape, self.early, self.lr, self.workers, *self.weights)
        return torch.from_numpy(out)


@torch.inference_mode()
def benchmark(library, head, batches, workers):
    torch.set_num_threads(workers)
    native = NativeFusion(library, head, workers=workers)
    max_error, mismatches, padding, tokens = 0., 0, 0, 0
    for batch in batches:
        expected, actual = head(batch), native(batch)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        max_error = max(max_error, (actual - expected).abs().max().item())
        # A real token has a distribution even if its supervision is ignored.
        valid = batch[..., 0].sum(-1) > 0
        diff = actual.argmax(-1) != expected.argmax(-1)
        mismatches += (diff & valid).sum().item()
        padding += (diff & ~valid).sum().item()
        tokens += valid.sum().item()
    times = {'torch': [], 'native': []}
    variants = [('torch', head), ('native', native)]
    for rep in range(5):
        for name, predict in variants if rep % 2 == 0 else variants[::-1]:
            start = perf_counter()
            for batch in batches:
                predict(batch)
            times[name].append(perf_counter() - start)
    return dict(workers=workers, max_logit_error=max_error, bio_mismatches=mismatches,
                padding_mismatches=padding, tokens=tokens,
                median_ms={k: 1000 * median(v) for k, v in times.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, nargs='+', required=True)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--batches', type=Path, required=True)
    parser.add_argument('--threads', type=int, nargs='+', choices=range(1, 7), default=[1, 3, 6])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    batches = [x for x, _ in torch.load(args.batches, weights_only=True, map_location='cpu')]
    results = {}
    for path in args.checkpoint:
        mode = path.stem.rsplit('-', 1)[0]
        if mode not in ('early', 'early+lr', 'late', 'late+lr') or path.stem in results:
            parser.error(f'Invalid or repeated fusion checkpoint: {path.name}')
        head = Fusion(mode).eval()
        head.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
        results[path.stem] = [benchmark(args.library, head, batches, n) for n in args.threads]
    summary = dict(documents=sum(len(x) for x in batches), results=results,
                   scope='Fusion head forward only, training batches, five warm repetitions, CPU')
    if args.report:
        with args.report.open('x') as out:
            json.dump(summary, out, indent=2, allow_nan=False)
            out.write('\n')
    print(json.dumps(summary))
