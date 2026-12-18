"""Synthetic-only sparse head and loss tests; no corpus access."""

import unittest

import numpy as np
import torch
from none_heads import HeadModel, loss
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import FeatureHasher
from torch.nn import functional as F


def toy_matrix():
    return FeatureHasher(n_features=65536, input_type="dict", dtype=np.float32).transform(
        [{"left": 1.0, "shared": -0.5}, {}, {"right": 2.0}]
    )


class Tests(unittest.TestCase):
    def test_sparse_forward_matches_projection(self):
        matrix = toy_matrix()
        self.assertIsInstance(matrix, csr_matrix)
        self.assertEqual(matrix.dtype, np.float32)
        model = HeadModel()
        with torch.no_grad():
            for index in np.unique(matrix.indices):
                model.weight[index].copy_(torch.linspace(-1, 1, 82) * (int(index) + 1))
            model.bias.copy_(torch.linspace(-2, 2, 82))
        outputs = model(matrix)
        self.assertIsInstance(outputs, tuple)
        self.assertEqual([tuple(x.shape) for x in outputs],
                         [(3,), (3, 70), (3, 5), (3, 5), (3,)])
        actual = torch.cat([x[:, None] if x.ndim == 1 else x for x in outputs], dim=1)
        expected = matrix @ model.weight.detach().numpy() + model.bias.detach().numpy()
        np.testing.assert_allclose(actual.detach().numpy(), expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual[1], model.bias)

    def test_masking_loss_and_gradients(self):
        generator = torch.Generator().manual_seed(7)
        outputs = tuple(torch.randn(shape, generator=generator, requires_grad=True)
                        for shape in [(3,), (3, 70), (3, 5), (3, 5), (3,)])
        types = torch.tensor([0, -1, 69])
        ds, de = torch.tensor([-2, 999, 2]), torch.tensor([2, -999, -2])
        ious = torch.tensor([1.0, 0.0, 0.4])
        actual = loss(outputs, types, ds, de, ious)
        expected = (
            F.binary_cross_entropy_with_logits(outputs[0], torch.tensor([1., 0., 1.]))
            + F.cross_entropy(outputs[1][[0, 2]], torch.tensor([0, 69]))
            + F.cross_entropy(outputs[2][[0, 2]], torch.tensor([0, 4]))
            + F.cross_entropy(outputs[3][[0, 2]], torch.tensor([4, 0]))
            + F.mse_loss(outputs[4].sigmoid(), ious)
        )
        torch.testing.assert_close(actual, expected)
        changed = tuple(x.detach().clone() for x in outputs)
        for head in changed[1:4]:
            head[1] = torch.linspace(-100, 100, head.shape[1])
        torch.testing.assert_close(loss(changed, types, ds, de, ious), actual)
        actual.backward()
        for head in outputs[1:4]:
            self.assertEqual(torch.count_nonzero(head.grad[1]).item(), 0)
            self.assertGreater(torch.count_nonzero(head.grad[[0, 2]]).item(), 0)
        for head in (outputs[0], outputs[4]):
            self.assertTrue(torch.all(head.grad != 0).item())
        self.assertLess(outputs[1].grad[0, 0].item(), 0)
        self.assertLess(outputs[1].grad[2, 69].item(), 0)

    def test_all_negative_is_finite_and_masks_parameter_gradients(self):
        model = HeadModel()
        outputs = model(toy_matrix())
        value = loss(outputs, torch.full((3,), -1), torch.full((3,), 999),
                     torch.full((3,), -999), torch.zeros(3))
        torch.testing.assert_close(value, torch.tensor(np.log(2) + 0.25, dtype=torch.float32))
        value.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all().item())
            self.assertEqual(torch.count_nonzero(parameter.grad[..., 1:81]).item(), 0)
            self.assertGreater(torch.count_nonzero(parameter.grad[..., 0]).item(), 0)
            self.assertGreater(torch.count_nonzero(parameter.grad[..., 81]).item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_toy_training(self):
        matrix = toy_matrix()
        cpu = HeadModel()
        model = HeadModel().to("cuda")
        model.load_state_dict(cpu.state_dict())
        for actual, expected in zip(model(matrix), cpu(matrix)):
            self.assertEqual(actual.device.type, "cuda")
            torch.testing.assert_close(actual.cpu(), expected)
        targets = tuple(torch.tensor(values, device="cuda") for values in
                        ([0, -1, 69], [-2, 0, 2], [2, 0, -2], [1., 0., 0.5]))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        initial = loss(model(matrix), *targets).item()
        for _ in range(5):
            optimizer.zero_grad()
            value = loss(model(matrix), *targets)
            value.backward()
            for parameter in model.parameters():
                self.assertEqual(parameter.grad.device.type, "cuda")
                self.assertTrue(torch.isfinite(parameter.grad).all().item())
            optimizer.step()
        self.assertLess(loss(model(matrix), *targets).item(), initial)


if __name__ == "__main__":
    unittest.main()
