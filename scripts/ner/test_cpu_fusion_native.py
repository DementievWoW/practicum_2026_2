from pathlib import Path
import shutil
import subprocess

import pytest
import torch

from cpu_fusion import Fusion
from cpu_fusion_native import NativeFusion


@pytest.fixture(scope='module')
def library(tmp_path_factory):
    compiler = shutil.which('g++')
    if not compiler:
        pytest.skip('g++ is not installed')
    out = tmp_path_factory.mktemp('fusion-native') / 'fusion.so'
    subprocess.run([compiler, '-std=c++20', '-O3', '-flto', '-fopenmp', '-fPIC', '-shared',
                    str(Path(__file__).with_name('cpu_fusion_native.cpp')), '-o', str(out)], check=True)
    return out


@pytest.mark.parametrize('mode', ['early', 'early+lr', 'late', 'late+lr'])
@pytest.mark.parametrize('length', [1, 17])
def test_native_matches_torch(library, mode, length):
    torch.manual_seed(47)
    model = Fusion(mode).eval()
    x = torch.rand(3, 103, length, 3).transpose(1, 2)
    x[1, length // 2, :, 0] = 0
    with torch.inference_mode():
        expected = model(x)
        one = NativeFusion(library, model)(x)
        six = NativeFusion(library, model, workers=6)(x)
    torch.testing.assert_close(one, expected, atol=2e-5, rtol=2e-5)
    assert torch.equal(one, six)
    assert torch.equal(one.argmax(-1), expected.argmax(-1))


def test_native_rejects_bad_inputs(library):
    head = Fusion('early')
    with pytest.raises(ValueError):
        NativeFusion(library, head, workers=7)
    with pytest.raises(ValueError):
        NativeFusion(library, head)(torch.zeros(1, 2, 3, 3, dtype=torch.float64))
