from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn import init


class DropPath(nn.Module):
    def __init__(self, drop_prob: float):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x * random_tensor / keep_prob


class GRN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, dim, 1, 1))

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(2, 3), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return (self.gamma * (x * nx)) + (self.beta + x)


def _init_weights(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
        if module.bias is not None:
            init.constant_(module.bias, 0.0)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, drop_path_prob: float):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.ln = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Conv2d(dim, 4 * dim, kernel_size=1)
        self.act = nn.GELU()
        self.grn = GRN(4 * dim)
        self.pw2 = nn.Conv2d(4 * dim, dim, kernel_size=1)
        self.drop_path = DropPath(drop_path_prob)

    def forward(self, x):
        shortcut = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.ln(x)
        x = x.permute(0, 3, 1, 2)
        x = self.pw1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pw2(x)
        x = self.drop_path(x)
        return x + shortcut


class ConvNeXtV2(nn.Module):
    def __init__(self, drop_path_prob: float = 0.0, depths=None, dims=None, num_classes: int = 50):
        super().__init__()
        depths = depths or [2, 2, 6, 2]
        dims = dims or [48, 96, 192, 384]
        total_blocks = sum(depths)
        dp_rates = torch.linspace(0, drop_path_prob, total_blocks).tolist()
        cnt = 0

        self.stem = nn.Conv2d(3, dims[0], kernel_size=4, stride=4)
        self.stem_norm = nn.LayerNorm(dims[0], eps=1e-6)

        self.stage1 = nn.Sequential(*[ConvNeXtBlock(dims[0], dp_rates[cnt + i]) for i in range(depths[0])])
        self.down1 = nn.Sequential(
            nn.LayerNorm(dims[0], eps=1e-6),
            nn.Conv2d(dims[0], dims[1], kernel_size=2, stride=2),
        )
        cnt += depths[0]

        self.stage2 = nn.Sequential(*[ConvNeXtBlock(dims[1], dp_rates[cnt + i]) for i in range(depths[1])])
        self.down2 = nn.Sequential(
            nn.LayerNorm(dims[1], eps=1e-6),
            nn.Conv2d(dims[1], dims[2], kernel_size=2, stride=2),
        )
        cnt += depths[1]

        self.stage3 = nn.Sequential(*[ConvNeXtBlock(dims[2], dp_rates[cnt + i]) for i in range(depths[2])])
        self.down3 = nn.Sequential(
            nn.LayerNorm(dims[2], eps=1e-6),
            nn.Conv2d(dims[2], dims[3], kernel_size=2, stride=2),
        )
        cnt += depths[2]

        self.stage4 = nn.Sequential(*[ConvNeXtBlock(dims[3], dp_rates[cnt + i]) for i in range(depths[3])])
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head_norm = nn.LayerNorm(dims[3], eps=1e-6)
        self.fc = nn.Linear(dims[3], num_classes)
        self.apply(_init_weights)

    def forward_features(self, x):
        x = self.stem(x)
        x = self.stem_norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        x = self.stage1(x)
        x = self.down1[1](self.down1[0](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))

        x = self.stage2(x)
        x = self.down2[1](self.down2[0](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))

        x = self.stage3(x)
        x = self.down3[1](self.down3[0](x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))

        x = self.stage4(x)
        x = self.gap(x).view(x.size(0), -1)
        x = self.head_norm(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        return self.fc(x)


class ConvNeXtBackbone(nn.Module):
    def __init__(self, drop_path_prob: float, depths=None, dims=None):
        super().__init__()
        self.backbone = ConvNeXtV2(drop_path_prob=drop_path_prob, depths=depths, dims=dims)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.out_dim = in_features

    def forward(self, x):
        return self.backbone(x)


class ConvNeXtForClassification(nn.Module):
    def __init__(self, pretrained_encoder: ConvNeXtBackbone, num_classes: int = 50):
        super().__init__()
        self.encoder = pretrained_encoder
        self.fc = nn.Linear(self.encoder.out_dim, num_classes)

    def forward(self, x):
        return self.fc(self.encoder(x))

