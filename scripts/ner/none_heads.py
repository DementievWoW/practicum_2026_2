"""Sparse candidate heads. Importing this module does not load any data."""

import torch
from torch import nn
from torch.nn import functional as F


class HeadModel(nn.Module):
    """Linear heads over 65536-wide float32 FeatureHasher CSR rows."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(65536, 82))
        self.bias = nn.Parameter(torch.zeros(82))

    def forward(self, matrix):
        if matrix.shape[1] != self.weight.shape[0]:
            raise ValueError("Expected 65536 hashed features")
        device = self.weight.device
        indices = torch.as_tensor(matrix.indices, dtype=torch.long, device=device)
        offsets = torch.as_tensor(matrix.indptr, dtype=torch.long, device=device)
        values = torch.as_tensor(matrix.data, dtype=self.weight.dtype, device=device)
        scores = (
            F.embedding_bag(
                indices,
                self.weight,
                offsets,
                mode="sum",
                per_sample_weights=values,
                include_last_offset=True,
            )
            + self.bias
        )
        return (
            scores[:, 0],
            scores[:, 1:71],
            scores[:, 71:76],
            scores[:, 76:81],
            scores[:, 81],
        )


def loss(outputs, types, ds, de, ious):
    """Sum entity BCE, positive-only CEs, and all-row sigmoid quality MSE.

    Types are zero-based (0..69), with -1 for negatives. Signed boundary
    corrections (-2..2) map to classes 0..4. Negative corrections are ignored.
    """
    entity, kind, start, end, quality = outputs
    positive = types >= 0
    count = positive.sum().clamp_min(1)
    classification = (
        F.cross_entropy(kind[positive], types[positive], reduction="sum")
        + F.cross_entropy(start[positive], ds[positive] + 2, reduction="sum")
        + F.cross_entropy(end[positive], de[positive] + 2, reduction="sum")
    ) / count
    return (
        F.binary_cross_entropy_with_logits(entity, positive.to(entity.dtype))
        + classification
        + F.mse_loss(quality.sigmoid(), ious.to(quality.dtype))
    )
