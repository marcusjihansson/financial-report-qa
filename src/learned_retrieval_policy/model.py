"""Single-block transformer with a low-rank update to the fused QKV projection."""

import torch
from torch import nn
from torch.nn.utils import parametrize


class LowRankUpdate(nn.Module):
    def __init__(self, width: int, rank: int):
        super().__init__()
        self.down = nn.Parameter(torch.randn(rank, width) / width**0.5)
        self.up = nn.Parameter(torch.zeros(3 * width, rank))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        # LoRA alpha = rank; the effective scale is one.
        return weight + self.up @ self.down


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        width = 32
        self.project = nn.Linear(2, width)
        self.position = nn.Parameter(torch.randn(1, 3, width) * 0.1)
        self.encoder = nn.TransformerEncoderLayer(
            width, nhead=4, dim_feedforward=64, dropout=0, batch_first=True
        )
        self.head = nn.Linear(width, 3)

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        states = self.encoder(self.project(scores) + self.position)
        return self.head(states[:, 0])

    def forward_with_attention(
        self, scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the exact same forward pass while returning per-head self-attention weights."""
        x = self.project(scores) + self.position
        enc = self.encoder
        attn_out, attn_weights = enc.self_attn(
            x, x, x, need_weights=True, average_attn_weights=False
        )
        x = enc.norm1(x + enc.dropout1(attn_out))
        ff = enc.linear2(enc.dropout(enc.activation(enc.linear1(x))))
        states = enc.norm2(x + enc.dropout2(ff))
        return self.head(states[:, 0]), attn_weights

    def adapt(self) -> None:
        self.requires_grad_(False)
        self.head.requires_grad_(True)
        attention = self.encoder.self_attn
        parametrize.register_parametrization(
            attention, "in_proj_weight", LowRankUpdate(attention.embed_dim, rank=4)
        )

    def merge(self) -> None:
        parametrize.remove_parametrizations(self.encoder.self_attn, "in_proj_weight")


class EvidenceModel(nn.Module):
    """Combine the original three Platt pairs with standardized context features."""

    def __init__(self, width: int):
        super().__init__()
        self.encoder = Policy()
        self.context = nn.Linear(width, self.encoder.head.out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x[:, :6].reshape(-1, 3, 2)) + self.context(x[:, 6:])
