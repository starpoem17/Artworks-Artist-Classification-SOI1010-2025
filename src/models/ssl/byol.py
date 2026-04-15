from __future__ import annotations

import copy

import torch
import torch.nn as nn

from src.models.convnext_v2 import ConvNeXtBackbone
from src.models.ssl.moco import ProjectionHead


class PredictionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class BYOLModel(nn.Module):
    def __init__(self, drop_path_prob: float = 0.1, projection_dim: int = 128, ema_momentum: float = 0.996, depths=None, dims=None):
        super().__init__()
        self.ema_momentum = ema_momentum
        self.online_encoder = ConvNeXtBackbone(drop_path_prob=drop_path_prob, depths=depths, dims=dims)
        self.online_projector = ProjectionHead(self.online_encoder.out_dim, hidden_dim=2048, out_dim=projection_dim)
        self.online_predictor = PredictionHead(projection_dim, hidden_dim=2048, out_dim=projection_dim)

        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.online_projector)
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update_target(self):
        for online, target in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            target.data = target.data * self.ema_momentum + online.data * (1.0 - self.ema_momentum)
        for online, target in zip(self.online_projector.parameters(), self.target_projector.parameters()):
            target.data = target.data * self.ema_momentum + online.data * (1.0 - self.ema_momentum)

    def forward(self, view1, view2):
        proj1 = self.online_projector(self.online_encoder(view1))
        proj2 = self.online_projector(self.online_encoder(view2))
        pred1 = self.online_predictor(proj1)
        pred2 = self.online_predictor(proj2)

        with torch.no_grad():
            target1 = self.target_projector(self.target_encoder(view1))
            target2 = self.target_projector(self.target_encoder(view2))

        pred1 = nn.functional.normalize(pred1, dim=1)
        pred2 = nn.functional.normalize(pred2, dim=1)
        target1 = nn.functional.normalize(target1, dim=1)
        target2 = nn.functional.normalize(target2, dim=1)
        return pred1, pred2, target1.detach(), target2.detach()


def byol_loss(pred1, pred2, target1, target2):
    loss1 = 2 - 2 * (pred1 * target2).sum(dim=1)
    loss2 = 2 - 2 * (pred2 * target1).sum(dim=1)
    return (loss1 + loss2).mean()

