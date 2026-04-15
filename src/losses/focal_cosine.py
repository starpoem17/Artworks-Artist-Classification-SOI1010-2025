from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalCosineLoss(nn.Module):
    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _, num_classes = logits.shape
        features = F.normalize(logits, p=2, dim=1)

        if target.dim() == 1:
            if target.dtype != torch.long:
                target = target.long()
            soft_target = F.one_hot(target, num_classes=num_classes).float()
        elif target.dim() == 2:
            soft_target = target.float()
        else:
            raise ValueError(f"Unexpected target shape: {target.shape}")

        if self.label_smoothing > 0.0:
            eps = self.label_smoothing
            uniform = torch.full_like(soft_target, 1.0 / num_classes)
            soft_target = (1 - eps) * soft_target + eps * uniform

        soft_target_norm = F.normalize(soft_target, p=2, dim=1)
        cos_sim = (features * soft_target_norm).sum(dim=1)
        loss = 1.0 - cos_sim
        loss = loss.pow(self.gamma) * loss

        if self.weight is not None:
            if target.dim() == 1:
                sample_weight = self.weight[target]
            else:
                sample_weight = (soft_target * self.weight).sum(dim=1)
            loss = loss * sample_weight

        return loss.mean()

