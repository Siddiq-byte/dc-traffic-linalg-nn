import torch
import torch.nn as nn


class MultiHorizonMLP(nn.Module):
    """Multi-horizon feed-forward baseline predicting (B, horizon, 2) [RX, TX]."""

    def __init__(self, lookback: int, num_features: int, horizon: int = 6, hidden_dim: int = 128):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(lookback * num_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, horizon * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.view(x.size(0), self.horizon, 2)
