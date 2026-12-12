"""Shared encoder, fixed-budget full-batch metric learning and ablations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_mean_pool

from model.criteria import is_geometrically_reusable as is_geometrically_reusable
from model.criteria import relevance


class TopoJointGINE(nn.Module):
    def __init__(self, in_node_dim=15, in_edge_dim=6, hidden_dim=32, emb_dim=16, mode="GINE"):
        super().__init__()
        self.mode = mode
        self.node = nn.Linear(in_node_dim, hidden_dim)
        if mode != "MLP":
            self.edge = nn.Linear(in_edge_dim, hidden_dim)
        self.layers = nn.ModuleList()
        for _ in range(2):
            block = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            self.layers.append(block if mode == "MLP" else GINEConv(block, train_eps=True))
        self.proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x, edge_index, edge_attr, batch):
        if self.mode == "No semantics":
            x = x.clone()
            x[:, :5] = 0
        if self.mode == "No relative geometry":
            x = x.clone()
            x[:, 5:8] = 0
            x[:, 12:] = 0
        h = F.relu(self.node(x))
        if self.mode != "MLP":
            e = self.edge(edge_attr)
            if self.mode in ("No edge attributes", "No relative geometry"):
                e = torch.zeros_like(e)
        for layer in self.layers:
            h = F.relu(layer(h) if self.mode == "MLP" else layer(h, edge_index, e))
        return F.normalize(self.proj(global_mean_pool(h, batch)), dim=-1)


def encode(net, batch):
    return net(batch.x, batch.edge_index, batch.edge_attr, batch.batch)


def triplets(specs, seed, steps):
    rng = np.random.default_rng(seed)
    all_ids = set(range(len(specs)))
    positives = relevance(specs, specs)
    pos = [sorted(s - {i}) for i, s in enumerate(positives)]
    neg = [sorted(all_ids - s) for s in positives]
    if not all(pos) or not all(neg):
        raise ValueError("Every anchor needs both a nonself positive and a negative")
    return [
        tuple(
            torch.tensor([group[rng.integers(len(group))] for group in groups])
            for groups in (pos, neg)
        )
        for _ in range(steps)
    ]


def train(graphs, mode, seed, samples):
    torch.manual_seed(seed)
    net = TopoJointGINE(mode=mode)
    batch = Batch.from_data_list(graphs)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=0.0001)
    for pos, neg in samples:
        optimizer.zero_grad()
        z = encode(net, batch)
        loss = F.triplet_margin_loss(z, z[pos], z[neg], margin=0.3)
        loss.backward()
        optimizer.step()
    return net.eval()


if __name__ == "__main__":
    from benchmarks.run_eval import main

    main()
