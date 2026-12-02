import torch
import torch.nn as nn


class CausalConv1dBlock(nn.Module):
    """Residual causal dilated 1D convolution block (strictly left-padded, zero future leakage)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=self.pad, dilation=dilation)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=self.pad, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.norm = nn.LayerNorm(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        h = self.conv1(x)
        if self.pad > 0:
            h = h[:, :, : -self.pad]
        h = self.drop(self.act(h))

        h = self.conv2(h)
        if self.pad > 0:
            h = h[:, :, : -self.pad]
        h = self.drop(self.act(h))

        out = h + self.res(x)
        return self.norm(out.transpose(1, 2)).transpose(1, 2)


class CausalTCN(nn.Module):
    """Multi-horizon Causal Temporal Convolutional Network predicting (B, horizon, 2)."""

    def __init__(self, num_features: int, horizon: int = 6, channels: int = 48):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(
            CausalConv1dBlock(num_features, channels, kernel_size=3, dilation=1),
            CausalConv1dBlock(channels, channels, kernel_size=3, dilation=2),
            CausalConv1dBlock(channels, channels, kernel_size=3, dilation=4),
        )
        self.head = nn.Sequential(
            nn.Linear(channels, channels),
            nn.GELU(),
            nn.Linear(channels, horizon * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F) -> (B, F, L)
        h = self.net(x.transpose(1, 2))[:, :, -1]
        return self.head(h).view(x.size(0), self.horizon, 2)
