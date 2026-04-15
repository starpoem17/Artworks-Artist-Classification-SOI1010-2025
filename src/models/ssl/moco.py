from __future__ import annotations

import torch
import torch.nn as nn

from src.models.convnext_v2 import ConvNeXtBackbone


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class MoCoModel(nn.Module):
    def __init__(
        self,
        drop_path_prob: float = 0.1,
        dim: int = 128,
        queue_size: int = 4096,
        momentum: float = 0.999,
        temperature: float = 0.2,
        depths=None,
        dims=None,
    ):
        super().__init__()
        self.K = queue_size
        self.m = momentum
        self.T = temperature

        self.encoder_q = ConvNeXtBackbone(drop_path_prob=drop_path_prob, depths=depths, dims=dims)
        self.head_q = ProjectionHead(self.encoder_q.out_dim, hidden_dim=2048, out_dim=dim)

        self.encoder_k = ConvNeXtBackbone(drop_path_prob=drop_path_prob, depths=depths, dims=dims)
        self.head_k = ProjectionHead(self.encoder_k.out_dim, hidden_dim=2048, out_dim=dim)

        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        self.register_buffer("queue", torch.randn(dim, queue_size))
        self.queue = nn.functional.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data = param_k.data * self.m + param_q.data * (1.0 - self.m)

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)

        if ptr + batch_size <= self.K:
            self.queue[:, ptr:ptr + batch_size] = keys.T
            ptr = (ptr + batch_size) % self.K
        else:
            rem = self.K - ptr
            self.queue[:, ptr:self.K] = keys[:rem].T
            self.queue[:, 0:batch_size - rem] = keys[rem:].T
            ptr = batch_size - rem

        self.queue_ptr[0] = ptr

    def forward(self, im_q, im_k):
        q = nn.functional.normalize(self.head_q(self.encoder_q(im_q)), dim=1)

        with torch.no_grad():
            self._momentum_update_key_encoder()
            k = nn.functional.normalize(self.head_k(self.encoder_k(im_k)), dim=1)

        l_pos = torch.einsum("nc,nc->n", [q, k]).unsqueeze(-1)
        l_neg = torch.einsum("nc,ck->nk", [q, self.queue.clone().detach()])
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits /= self.T
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        self._dequeue_and_enqueue(k)
        return logits, labels

