import torch
import torch.nn as nn
from src.forecasters.tcn import CausalConv1dBlock


class TCNGRUAttention(nn.Module):
    """
    Hybrid Causal TCN + GRU + Temporal Attention with Multi-Task RX/TX Heads.
    1. Causal dilated TCN extracts multi-scale local temporal motifs without future leakage.
    2. GRU encodes sequential dynamics over the TCN feature sequence.
    3. Additive temporal attention weights all lookback steps.
    4. Dedicated RX and TX multi-horizon heads predict (B, horizon, 2).
    """

    def __init__(
        self,
        num_features: int,
        horizon: int = 6,
        tcn_channels: int = 48,
        gru_hidden: int = 64,
        num_layers: int = 2,
    ):
        super().__init__()
        self.horizon = horizon
        self.tcn = nn.Sequential(
            CausalConv1dBlock(num_features, tcn_channels, kernel_size=3, dilation=1),
            CausalConv1dBlock(tcn_channels, tcn_channels, kernel_size=3, dilation=2),
        )
        self.gru = nn.GRU(
            input_size=tcn_channels,
            hidden_size=gru_hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.attn_proj = nn.Sequential(
            nn.Linear(gru_hidden, gru_hidden // 2),
            nn.Tanh(),
            nn.Linear(gru_hidden // 2, 1),
        )
        feat_dim = gru_hidden * 2
        self.rx_head = nn.Sequential(
            nn.Linear(feat_dim, gru_hidden),
            nn.GELU(),
            nn.Linear(gru_hidden, horizon),
        )
        self.tx_head = nn.Sequential(
            nn.Linear(feat_dim, gru_hidden),
            nn.GELU(),
            nn.Linear(gru_hidden, horizon),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, F)
        tcn_out = self.tcn(x.transpose(1, 2)).transpose(1, 2)  # (B, L, C)
        seq_out, _ = self.gru(tcn_out)  # (B, L, H)

        scores = self.attn_proj(seq_out).squeeze(-1)  # (B, L)
        attn_weights = torch.softmax(scores, dim=-1)  # (B, L)
        context = torch.bmm(attn_weights.unsqueeze(1), seq_out).squeeze(1)  # (B, H)

        rep = torch.cat([context, seq_out[:, -1, :]], dim=-1)  # (B, 2H)
        rx_pred = self.rx_head(rep)  # (B, horizon)
        tx_pred = self.tx_head(rep)  # (B, horizon)
        out = torch.stack([rx_pred, tx_pred], dim=-1)  # (B, horizon, 2)

        if return_attention:
            return out, attn_weights
        return out
