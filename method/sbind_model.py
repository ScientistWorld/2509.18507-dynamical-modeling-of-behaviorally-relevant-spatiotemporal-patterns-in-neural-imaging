"""Scaled SBIND (Hosseini & Shanechi, ICML 2025) for the 64x64 neural-imaging benchmark.

Two ConvRNNs with patch self-attention in the recurrence (Eq. A.12 form):
    X1_{k+1} = f_A1(X1_k, K1(Y_k));   z_{k+1} = D1(X1_{k+1});   Y1_{k+1} = C1(X1_{k+1})
    X2_{k+1} = f_A2(X2_k, K2(Y_k) + P(X1_{k+1}));             Y_{k+1} = Y1_{k+1} + C2(X2_{k+1})
f_A = GlobalAttn(A * [X_k, K(Y_k)]): a 3x3 convolution followed by multi-head
self-attention over P x P patches of the latent map (scaled residual update).
Latent maps are n x H/4 x W/4 (paper: n x 32 x 32 for 128 x 128 inputs).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


class PatchSelfAttention(nn.Module):
    def __init__(self, channels: int, patch_size: int = 4, heads: int = 8, embed_dim: int = 256,
                 max_tokens: int = 256, scaling_factor: float = 0.15):
        super().__init__()
        self.patch_size = patch_size
        patch_dim = channels * patch_size * patch_size
        self.token_in = nn.Linear(patch_dim, embed_dim)
        self.pos = nn.Parameter(torch.zeros(1, max_tokens, embed_dim))
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.token_out = nn.Linear(embed_dim, patch_dim)
        self.scaling_factor = nn.Parameter(torch.tensor(float(scaling_factor)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        p = self.patch_size
        gh, gw = h // p, w // p
        tokens = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).reshape(b, gh * gw, c * p * p)
        tokens = self.token_in(tokens) + self.pos[:, : gh * gw, :]
        normed = self.norm1(tokens)
        attended, _ = self.attn(normed, normed, normed, need_weights=False)
        tokens = self.token_out(self.norm2(attended))
        patches = tokens.reshape(b, gh, gw, c, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)
        return x + self.scaling_factor * patches


class Encoder(nn.Module):
    """K: three 5x5 convolutions (strides 2, 2, 1) with BatchNorm + LeakyReLU."""

    def __init__(self, in_channels: int, out_channels: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 5, stride=2, padding=2), nn.BatchNorm2d(hidden), nn.LeakyReLU(0.2),
            nn.Conv2d(hidden, hidden, 5, stride=2, padding=2), nn.BatchNorm2d(hidden), nn.LeakyReLU(0.2),
            nn.Conv2d(hidden, out_channels, 5, stride=1, padding=2), nn.BatchNorm2d(out_channels), nn.LeakyReLU(0.2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ImageDecoder(nn.Module):
    """C: two stride-2 transposed convolutions back to the image grid."""

    def __init__(self, in_channels: int, out_channels: int = 1, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(in_channels, hidden, 4, stride=2, padding=1), nn.BatchNorm2d(hidden), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(hidden, hidden, 4, stride=2, padding=1), nn.BatchNorm2d(hidden), nn.LeakyReLU(0.2),
            nn.Conv2d(hidden, out_channels, 5, padding=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BehaviorDecoder(nn.Module):
    """D: three stride-2 5x5 convolutions (64 kernels, channel dropout 0.4) + a 64-unit FC layer."""

    def __init__(self, in_channels: int, behavior_dims: int, latent_hw: int, hidden: int = 64,
                 fc_hidden: int = 64, dropout: float = 0.4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 5, stride=2, padding=2), nn.BatchNorm2d(hidden), nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden, 5, stride=2, padding=2), nn.BatchNorm2d(hidden), nn.LeakyReLU(0.2),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden, hidden, 5, stride=2, padding=2), nn.BatchNorm2d(hidden), nn.LeakyReLU(0.2),
        )
        out_hw = max(1, latent_hw // 8)
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(hidden * out_hw * out_hw, fc_hidden), nn.LeakyReLU(0.2),
                                nn.Linear(fc_hidden, behavior_dims))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class Recurrence(nn.Module):
    """f_A(X_k, K(Y_k)) = GlobalAttn(A * [X_k, K(Y_k)])  (paper Eq. A.12)."""

    def __init__(self, channels: int, input_channels: int, patch_size: int, use_attention: bool = True):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(channels + input_channels, channels, 3, padding=1), nn.LeakyReLU(0.2))
        self.attn = PatchSelfAttention(channels, patch_size=patch_size) if use_attention else nn.Identity()

    def forward(self, state: torch.Tensor, encoded: torch.Tensor) -> torch.Tensor:
        return self.attn(self.local(torch.cat([state, encoded], dim=1)))


@dataclass
class SBINDConfig:
    n1: int = 8
    n2: int = 8
    patch_size: int = 4
    use_attention: bool = True
    use_stage2: bool = True
    behavior_dims: int = 4
    image_size: int = 64


class ScaledSBIND(nn.Module):
    def __init__(self, config: SBINDConfig):
        super().__init__()
        self.config = config
        hw = config.image_size // 4
        self.k1 = Encoder(1, config.n1)
        self.rnn1 = Recurrence(config.n1, config.n1, config.patch_size, config.use_attention)
        self.c1 = ImageDecoder(config.n1)
        self.d1 = BehaviorDecoder(config.n1, config.behavior_dims, hw)
        if config.use_stage2:
            self.k2 = Encoder(1, config.n2)
            self.x1_to_k2 = nn.Conv2d(config.n1, config.n2, kernel_size=1)
            self.rnn2 = Recurrence(config.n2, config.n2, config.patch_size, config.use_attention)
            self.c2 = ImageDecoder(config.n2)

    def init_state(self, batch: int, device, dtype=torch.float32):
        hw = self.config.image_size // 4
        x1 = torch.zeros((batch, self.config.n1, hw, hw), device=device, dtype=dtype)
        x2 = torch.zeros((batch, self.config.n2, hw, hw), device=device, dtype=dtype) if self.config.use_stage2 else None
        return x1, x2

    def step1(self, x1: torch.Tensor, y_k: torch.Tensor) -> torch.Tensor:
        return self.rnn1(x1, self.k1(y_k))

    def step2(self, x2: torch.Tensor, y_k: torch.Tensor, x1_next: torch.Tensor) -> torch.Tensor:
        return self.rnn2(x2, self.k2(y_k) + self.x1_to_k2(x1_next))

    @torch.no_grad()
    def predict_step(self, state, y_k: torch.Tensor):
        """One inference step: frame Y_k -> (prediction of Y_{k+1}, prediction of z_{k+1}, new state)."""
        x1, x2 = state
        x1 = self.step1(x1, y_k)
        z = self.d1(x1)
        y = self.c1(x1)
        if self.config.use_stage2:
            x2 = self.step2(x2, y_k, x1)
            y = y + self.c2(x2)
        return y, z, (x1, x2)


def neural_loss(pred: torch.Tensor, target: torch.Tensor, lambda_l1: float = 2.0, lambda_grad: float = 0.3) -> torch.Tensor:
    """L2 + lambda_L1 * L1 + lambda_grad * gradient-difference loss (paper Eq. A.5, mean-reduced)."""
    mse = F.mse_loss(pred, target)
    l1 = F.l1_loss(pred, target)
    gdl_x = torch.mean(torch.abs(torch.abs(target[..., 1:] - target[..., :-1]) - torch.abs(pred[..., 1:] - pred[..., :-1])))
    gdl_y = torch.mean(torch.abs(torch.abs(target[..., 1:, :] - target[..., :-1, :])
                                 - torch.abs(pred[..., 1:, :] - pred[..., :-1, :])))
    return mse + lambda_l1 * l1 + lambda_grad * (gdl_x + gdl_y)


def mse_only_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.mse_loss(pred, target)
