#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Lightweight GraphSAGE training (unsupervised InfoNCE) for report graph.

Inputs (from graph_build.py output):
  --graph_dir: directory containing
      - node_features.npy          [N_report, D0]  (initial report features)
      - edges.npy                  [E, 3]          (src, dst, edge_type)
      - report_id_map.json         mapping for order reference

We use edges with edge_type==1 (Report–Report) as positives.
If a node has no RR neighbors, we fallback to same-component positives via
edge_type==0 (Report–Component) grouping.

Outputs:
  graph_emb.npy   [N_report, hidden_dim]

Usage example:
  python util/graph_sage_train.py \
    --graph_dir /root/autodl-fs/spark/graph_out \
    --hidden_dim 128 --layers 2 --epochs 10 --lr 1e-3 --batch_size 1024
"""

import argparse
import json
import os
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class SparseGraph:
    def __init__(self, N: int, edges: np.ndarray):
        # edges: [E, 2], zero-based
        import scipy.sparse as sp
        if edges.size == 0:
            self.A = sp.csr_matrix((N, N), dtype=np.float32)
        else:
            src = edges[:, 0]
            dst = edges[:, 1]
            data = np.ones_like(src, dtype=np.float32)
            A = sp.csr_matrix((data, (src, dst)), shape=(N, N), dtype=np.float32)
            A = A + A.T  # symmetrize
            A[A > 0] = 1.0
            self.A = A.tocsr()
        # row-normalize (mean neighbor)
        deg = np.asarray(self.A.sum(axis=1)).reshape(-1)
        deg[deg == 0] = 1.0
        inv_deg = 1.0 / deg
        self.inv_deg = torch.from_numpy(inv_deg).float()

    def mean_aggregate(self, X: torch.Tensor) -> torch.Tensor:
        # X: [N, d]
        try:
            # optional accel if torch_sparse is available
            # fast path with torch_sparse if installed
            from torch_sparse import SparseTensor  # type: ignore
            coo = self.A.tocoo()
            st = SparseTensor(row=torch.from_numpy(coo.row), col=torch.from_numpy(coo.col),
                              value=torch.from_numpy(coo.data).float(),
                              sparse_sizes=torch.Size(self.A.shape)).to(X.device)
            out = st.matmul(X)
        except Exception:
            # fallback: use torch.sparse
            coo = self.A.tocoo()
            indices = torch.vstack((torch.from_numpy(coo.row), torch.from_numpy(coo.col))).long()
            values = torch.from_numpy(coo.data).float()
            A_torch = torch.sparse_coo_tensor(indices, values, torch.Size(self.A.shape), device=X.device)
            out = torch.sparse.mm(A_torch, X)
        inv_deg = self.inv_deg.to(X.device).unsqueeze(1)
        return out * inv_deg


class SAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.num_layers = num_layers
        dims: List[Tuple[int, int]] = []
        last = in_dim
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropout = nn.Dropout(dropout)
        for _ in range(num_layers):
            # concat(h, meanN) -> hidden
            self.layers.append(nn.Linear(last + last, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))
            last = hidden_dim
        self.out_dim = last

    def forward(self, X: torch.Tensor, graph: SparseGraph) -> torch.Tensor:
        H = X
        for lin, ln in zip(self.layers, self.norms):
            m = graph.mean_aggregate(H)
            H = torch.cat([H, m], dim=1)
            H = lin(H)
            H = F.gelu(H)
            H = ln(H)
            H = self.dropout(H)
        return H


def sample_pairs(rr_neighbors: List[List[int]], comp_group: List[List[int]], batch_idx: np.ndarray,
                 rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    pos = []
    anchors = []
    for i in batch_idx:
        neigh = rr_neighbors[i]
        if not neigh:
            neigh = comp_group[i]
        if not neigh:
            continue
        j = int(rng.choice(neigh))
        anchors.append(int(i))
        pos.append(j)
    return np.asarray(anchors, dtype=np.int64), np.asarray(pos, dtype=np.int64)


def info_nce(anchor: torch.Tensor, pos: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    # anchor,pos: [B, d]
    anchor = F.normalize(anchor, dim=1)
    pos = F.normalize(pos, dim=1)
    logits = anchor @ pos.t()  # [B,B]
    logits = logits / temperature
    target = torch.arange(anchor.size(0), device=anchor.device)
    return F.cross_entropy(logits, target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_dir", required=True)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=1024)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    node_feat = np.load(os.path.join(args.graph_dir, "node_features.npy"))  # [N,D0]
    edges = np.load(os.path.join(args.graph_dir, "edges.npy"))  # [E,3]
    N, D0 = node_feat.shape

    # neighbors
    rr = edges[edges[:, 2] == 1]
    rc = edges[edges[:, 2] == 0]
    # keep report indices only (< N)
    rr = rr[(rr[:, 0] < N) & (rr[:, 1] < N)]
    rc = rc[(rc[:, 0] < N)]

    rr_neighbors: List[List[int]] = [[] for _ in range(N)]
    for s, d, _ in rr:
        rr_neighbors[int(s)].append(int(d))
        rr_neighbors[int(d)].append(int(s))

    # same-component groups as fallback
    comp_of = np.full(N, -1, dtype=np.int64)
    for s, d, _ in rc:
        comp_of[int(s)] = int(d)  # dst is component idx space
    comp_to_reports: dict = {}
    for i in range(N):
        c = int(comp_of[i])
        if c >= 0:
            comp_to_reports.setdefault(c, []).append(i)
    comp_group: List[List[int]] = [[] for _ in range(N)]
    for i in range(N):
        c = int(comp_of[i])
        if c >= 0:
            comp_group[i] = [j for j in comp_to_reports[c] if j != i]

    device = torch.device(args.device)
    X = torch.from_numpy(node_feat).float().to(device)
    graph = SparseGraph(N, rr[:, :2])

    model = SAGE(in_dim=D0, hidden_dim=args.hidden_dim, num_layers=args.layers, dropout=args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    rng = np.random.default_rng(941207)
    indices = np.arange(N)

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(indices)
        total_loss = 0.0
        total_pairs = 0
        for i in range(0, N, args.batch_size):
            batch = indices[i : i + args.batch_size]
            anchors_idx, pos_idx = sample_pairs(rr_neighbors, comp_group, batch, rng)
            if anchors_idx.size == 0:
                continue
            model.train()
            H = model(X, graph)  # [N, hidden]
            a = H[torch.from_numpy(anchors_idx).to(device)]
            p = H[torch.from_numpy(pos_idx).to(device)]
            loss = info_nce(a, p, temperature=args.temperature)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * anchors_idx.size
            total_pairs += anchors_idx.size
        avg = total_loss / max(1, total_pairs)
        print(f"epoch {epoch}/{args.epochs} loss={avg:.4f} pairs={total_pairs}")

    model.eval()
    with torch.no_grad():
        H = model(X, graph).detach().cpu().numpy().astype(np.float32)
    out_path = os.path.join(args.graph_dir, "graph_emb.npy")
    np.save(out_path, H)
    print("Saved graph embeddings:", out_path, H.shape)


if __name__ == "__main__":
    main()


