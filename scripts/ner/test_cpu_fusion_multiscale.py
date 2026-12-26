from pathlib import Path
import shutil
import subprocess

import pytest
import torch

from cpu_fusion import Fusion, MODES
from cpu_fusion_multiscale import MultiScaleFusion, load_heads, pilot
from cpu_fusion_multiscale_native import NativeMultiScale


@pytest.mark.parametrize('length', [1, 2, 17])
def test_multiscale_shapes_gate_and_gradients(length):
    torch.manual_seed(47)
    head = MultiScaleFusion()
    x = torch.rand(2, length, 11, 3)
    output = head(x)
    assert output.shape == (2, length, 11)
    assert torch.allclose(head.gate_logits.softmax(0).sum(), torch.tensor(1.0))
    output.square().mean().backward()
    assert head.gate_logits.grad is not None
    assert torch.isfinite(head.gate_logits.grad).all()


def test_split_without_sol24_family_overlap():
    groups, held = pilot.split_train(pilot.load('train'))
    fit_families = {r['family'] for r in held}
    train_families = {r['family'] for group in groups for r in group}
    dev_families = {r['family'] for r in pilot.load('sol24')}
    assert len(held) == 2400 and len(train_families | fit_families) == 360
    assert not train_families & fit_families
    assert not (train_families | fit_families) & dev_families


def test_native_matches_both_seeds_at_all_thread_counts(tmp_path):
    compiler = shutil.which('g++')
    if compiler is None:
        pytest.skip('g++ is unavailable')
    library = tmp_path / 'fusion.so'
    source = Path(__file__).with_name('cpu_fusion_multiscale_native.cpp')
    subprocess.run([compiler, '-std=c++20', '-O3', '-fopenmp', '-fPIC', '-shared', str(source),
                    '-o', str(library)], check=True)
    for seed in (42, 137):
        torch.manual_seed(seed)
        batches = [torch.rand(2, n, pilot.SIZE, 3) for n in (1, 2, 17)]
        head = MultiScaleFusion().eval()
        with torch.no_grad():
            head.gate_logits.normal_()
        for workers in (1, 3, 6):
            native = NativeMultiScale(library, head, workers)
            for batch in batches:
                expected, actual = head(batch), native(batch)
                torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)
                valid = batch[..., 0].sum(-1) > 0
                assert torch.equal(actual.argmax(-1)[valid], expected.argmax(-1)[valid])


def test_cpu_and_multiscale_checkpoint_matrix_loads_all_ten_heads(tmp_path):
    folder = tmp_path
    paths = [folder / f'{mode}-{seed}.pt' for mode in MODES for seed in (42, 137)]
    paths += [folder / f'multiscale-{seed}.pt' for seed in (42, 137)]
    for path in paths:
        mode = path.stem.rsplit('-', 1)[0]
        model = MultiScaleFusion() if mode == 'multiscale' else Fusion(mode)
        torch.save(model.state_dict(), path)
    heads = load_heads(paths)
    assert len(heads) == 10
    assert sum(isinstance(head, MultiScaleFusion) for head in heads.values()) == 2
