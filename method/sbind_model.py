"""Scaled SBIND implementation used for the reproducibility benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


class PatchSelfAttention(nn.Module):
    def __init__(
        self,
        channels: int,
        patch_size: int = 4,
        heads: int = 8,
        embed_dim: int = 256,
        scaling_factor: float = 0.15,
    ):
        super().__init__()
        self.patch_size = patch_size
        patch_dim = channels * patch_size * patch_size
        self.token_in = nn.Linear(patch_dim, embed_dim)
        self.pos = nn.Parameter(torch.zeros(1, 256, embed_dim))
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.token_out = nn.Linear(embed_dim, patch_dim)
        self.scaling_factor = nn.Parameter(torch.tensor(float(scaling_factor)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        p = self.patch_size
        pad_h = (p - h % p) % p
        pad_w = (p - w % p) % p
        xr = F.pad(x, (0, pad_w, 0, pad_h))
        _, c, hp, wp = xr.shape
        tokens = xr.unfold(2, p, p).unfold(3, p, p)
        gh, gw = tokens.shape[2], tokens.shape[3]
        tokens = tokens.permute(0, 2, 3, 1, 4, 5).reshape(b, gh * gw, c * p * p)
        residual = xr
        tokens = self.token_in(tokens)
        tokens = tokens + self.pos[:, : tokens.shape[1], :]
        attended, _ = self.attn(self.norm1(tokens), self.norm1(tokens), self.norm1(tokens), need_weights=False)
        tokens = self.token_out(self.norm2(attended))
        patches = tokens.reshape(b, gh, gw, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, hp, wp)
        patches = residual + self.scaling_factor * patches
        return patches[:, :, :h, :w]


class Encoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 5, stride=2, padding=2),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.2),
            nn.Conv2d(hidden, hidden, 5, stride=2, padding=2),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.2),
            nn.Conv2d(hidden, out_channels, 5, stride=1, padding=2),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ImageDecoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 1, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_channels, hidden, 4, stride=2, padding=1),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(hidden, hidden, 4, stride=2, padding=1),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.2),
            nn.Conv2d(hidden, out_channels, 5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BehaviorDecoder(nn.Module):
    def __init__(self, in_channels: int, behavior_dims: int, hidden: int = 64, dropout: float = 0.4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 5, stride=2, padding=2),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden, 5, stride=2, padding=2),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden, 5, stride=2, padding=2),
            nn.BatchNorm2d(hidden),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(hidden, behavior_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).flatten(1))


class Recurrence(nn.Module):
    def __init__(self, channels: int, input_channels: int, patch_size: int, use_attention: bool = True):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(channels + input_channels, channels, 3, padding=1), nn.LeakyReLU(0.2))
        self.attn = PatchSelfAttention(channels, patch_size=patch_size) if use_attention else nn.Identity()

    def forward(self, state: torch.Tensor, encoded: torch.Tensor) -> torch.Tensor:
        local_state = self.local(torch.cat([state, encoded], dim=1))
        return self.attn(local_state)


@dataclass
class SBINDConfig:
    n1: int = 8
    n2: int = 8
    patch_size: int = 2
    use_attention: bool = True
    behavior_dims: int = 3


class ScaledSBIND(nn.Module):
    def __init__(self, config: SBINDConfig):
        super().__init__()
        self.config = config
        self.k1 = Encoder(1, config.n1)
        self.rnn1 = Recurrence(config.n1, config.n1, config.patch_size, config.use_attention)
        self.c1 = ImageDecoder(config.n1)
        self.d1 = BehaviorDecoder(config.n1, config.behavior_dims)
        self.k2 = Encoder(1, config.n2)
        self.x1_to_k2 = nn.Conv2d(config.n1, config.n2, kernel_size=1)
        self.rnn2 = Recurrence(config.n2, config.n2, config.patch_size, config.use_attention)
        self.c2 = ImageDecoder(config.n2)

    def rollout(self, y: torch.Tensor, stage: str = "full") -> dict[str, torch.Tensor]:
        b, t, _, h, w = y.shape
        hp, wp = h // 4, w // 4
        x1 = y.new_zeros((b, self.config.n1, hp, wp))
        x2 = y.new_zeros((b, self.config.n2, hp, wp))
        y1_preds, y2_preds, z_preds, x1_states = [], [], [], []
        for k in range(t - 1):
            x1 = self.rnn1(x1, self.k1(y[:, k]))
            x1_states.append(x1)
            z_preds.append(self.d1(x1))
            y1 = self.c1(x1)
            y1_preds.append(y1)
            if stage == "full":
                x2_in = self.k2(y[:, k]) + self.x1_to_k2(x1.detach())
                x2 = self.rnn2(x2, x2_in)
                y2_preds.append(self.c2(x2))
        out = {
            "z": torch.stack(z_preds, dim=1),
            "y1": torch.stack(y1_preds, dim=1),
            "x1": torch.stack(x1_states, dim=1),
        }
        if stage == "full":
            out["y2"] = torch.stack(y2_preds, dim=1)
            out["y"] = out["y1"] + out["y2"]
        else:
            out["y"] = out["y1"]
        return out


def neural_loss(pred: torch.Tensor, target: torch.Tensor, lambda_l1: float = 2.0, lambda_grad: float = 0.3) -> torch.Tensor:
    mse = F.mse_loss(pred, target)
    l1 = F.l1_loss(pred, target)
    grad_x = F.l1_loss(pred[..., 1:] - pred[..., :-1], target[..., 1:] - target[..., :-1])
    grad_y = F.l1_loss(pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :])
    return mse + lambda_l1 * l1 + lambda_grad * (grad_x + grad_y)
