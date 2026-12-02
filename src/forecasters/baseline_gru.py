import torch
import torch.nn as nn


class MultiHorizonGRU(nn.Module):
    """Multi-horizon GRU baseline predicting (B, horizon, 2) [RX, TX]."""

    def __init__(self, num_features: int, horizon: int = 6, hidden_dim: int = 64, num_layers: int = 2):
        super().__init__()
        self.horizon = horizon
        self.gru = nn.GRU(
            input_size=num_features,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, horizon * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        pred = self.head(out[:, -1, :])
        return pred.view(x.size(0), self.horizon, 2)
