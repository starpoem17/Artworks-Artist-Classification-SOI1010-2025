from __future__ import annotations

import torch
import torch.nn as nn

from src.models.convnext_v2 import ConvNeXtBackbone
from src.models.ssl.moco import ProjectionHead


class SimCLRModel(nn.Module):
    def __init__(self, drop_path_prob: float = 0.1, projection_dim: int = 128, depths=None, dims=None):
        super().__init__()
        self.encoder = ConvNeXtBackbone(drop_path_prob=drop_path_prob, depths=depths, dims=dims)
        self.projector = ProjectionHead(self.encoder.out_dim, hidden_dim=2048, out_dim=projection_dim)

    def forward(self, x):
        z = self.projector(self.encoder(x))
        return nn.functional.normalize(z, dim=1)


def nt_xent_loss(z1, z2, temperature: float):
    batch_size = z1.size(0)
    z = torch.cat([z1, z2], dim=0)
    similarity = torch.mm(z, z.t()) / temperature
    mask = torch.eye(2 * batch_size, device=z.device, dtype=torch.bool)
    similarity = similarity.masked_fill(mask, float("-inf"))
    positives = torch.cat([
        torch.diag(similarity, batch_size),
        torch.diag(similarity, -batch_size),
    ]).unsqueeze(1)
    negatives = similarity[~mask].view(2 * batch_size, -1)
    logits = torch.cat([positives, negatives], dim=1)
    labels = torch.zeros(2 * batch_size, dtype=torch.long, device=z.device)
    return nn.CrossEntropyLoss()(logits, labels)

