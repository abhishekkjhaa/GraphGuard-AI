"""Capacity-matched account-feature MLP with no graph message passing."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SelfOnlyMLP(nn.Module):
    """Two-hidden-layer MLP operating independently on each node's features.

    Width 48 gives 3,361 trainable parameters for 19 inputs, closely matching
    the 3,377 parameters in the comparison's directional GraphSAGE (width 16).
    """

    def __init__(self, in_channels: int = 19, hidden_channels: int = 48, dropout: float = 0.1) -> None:
        super().__init__()
        if in_channels < 1 or hidden_channels < 1:
            raise ValueError("in_channels and hidden_channels must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.dropout = dropout
        self.linear1 = nn.Linear(in_channels, hidden_channels)
        self.linear2 = nn.Linear(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.dropout(F.relu(self.linear1(x)), p=self.dropout, training=self.training)
        hidden = F.dropout(F.relu(self.linear2(hidden)), p=self.dropout, training=self.training)
        return self.classifier(hidden).squeeze(-1)
