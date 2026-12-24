"""Directed, duplicate-preserving GraphSAGE layers for AMLSim account classification."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch_geometric.nn import SAGEConv


def directional_edge_indices(edge_index: Tensor, num_nodes: int | None = None) -> tuple[Tensor, Tensor]:
    """Return source->target (incoming) and reversed (outgoing) edge indices.

    ``edge_index[0]`` is the transaction sender and ``edge_index[1]`` the receiver.
    No coalescing is performed: repeated transaction rows remain repeated columns.
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, number_of_transactions]")
    if edge_index.dtype != torch.long:
        raise TypeError("edge_index must use torch.long node indices")
    if num_nodes is not None and edge_index.numel():
        if int(edge_index.min()) < 0 or int(edge_index.max()) >= num_nodes:
            raise ValueError("edge_index contains a node index outside [0, num_nodes)")
    inbound = edge_index.contiguous()
    outbound = edge_index.flip(0).contiguous()
    return inbound, outbound


class DirectionalSAGEConv(nn.Module):
    """Mean-aggregate incoming and outgoing transaction neighbors independently."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.inbound = SAGEConv(in_channels, out_channels, aggr="mean", root_weight=True)
        self.outbound = SAGEConv(in_channels, out_channels, aggr="mean", root_weight=True)
        self.combine = nn.Linear(2 * out_channels, out_channels)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        inbound_edges, outbound_edges = directional_edge_indices(edge_index, x.shape[0])
        inbound_repr = self.inbound(x, inbound_edges)
        outbound_repr = self.outbound(x, outbound_edges)
        return self.combine(torch.cat((inbound_repr, outbound_repr), dim=-1))


class DirectedGraphSAGE(nn.Module):
    """Two-layer full-batch GraphSAGE with separate incoming/outgoing channels.

    Each directional SAGE operator includes its root transformation. Consequently,
    nodes with no inbound or outbound transactions still receive their own feature
    representation and remain classifiable.
    """

    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.3) -> None:
        super().__init__()
        if in_channels < 1 or hidden_channels < 1:
            raise ValueError("in_channels and hidden_channels must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.dropout = dropout
        self.conv1 = DirectionalSAGEConv(in_channels, hidden_channels)
        self.conv2 = DirectionalSAGEConv(hidden_channels, hidden_channels)
        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        hidden = F.relu(self.conv1(x, edge_index))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        hidden = F.relu(self.conv2(hidden, edge_index))
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.classifier(hidden).squeeze(-1)
