"""PyTorch sequence classifiers (GRU, 1-layer transformer encoder) + training loop.

Determinism: fixed seed, single CPU thread, NumPy-permuted mini-batches; no
dropout randomness outside the seeded torch RNG.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


class GRUClassifier(nn.Module):
    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        emb_dim: int = 4,
        hidden: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cat_cardinalities])
        in_dim = n_num + emb_dim * len(cat_cardinalities)
        self.gru = nn.GRU(in_dim, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        parts = [x_num]
        for j, emb in enumerate(self.embs):
            parts.append(emb(x_cat[:, :, j]))
        x = torch.cat(parts, dim=-1)
        out, _ = self.gru(x)
        last = (lengths - 1).clamp(min=0)
        h = out[torch.arange(out.size(0), device=out.device), last]
        return self.head(self.drop(h)).squeeze(-1)


class TransformerClassifier(nn.Module):
    """One transformer encoder layer over events + learned positional embedding."""

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        emb_dim: int = 4,
        d_model: int = 32,
        nhead: int = 4,
        dim_feedforward: int = 64,
        max_len: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cat_cardinalities])
        in_dim = n_num + emb_dim * len(cat_cardinalities)
        self.proj = nn.Linear(in_dim, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        parts = [x_num]
        for j, emb in enumerate(self.embs):
            parts.append(emb(x_cat[:, :, j]))
        x = self.proj(torch.cat(parts, dim=-1))
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        x = x + self.pos(pos)
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        pad_mask = positions >= lengths.unsqueeze(1)  # True on padding
        out = self.encoder(x, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).float().unsqueeze(-1)
        pooled = (out * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.head(self.drop(self.norm(pooled))).squeeze(-1)


def _batch_tensors(data: dict, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.from_numpy(data["x_num"][idx]),
        torch.from_numpy(data["x_cat"][idx]),
        torch.from_numpy(data["lengths"][idx]),
    )


@torch.no_grad()
def predict(model: nn.Module, data: dict, batch_size: int = 256) -> np.ndarray:
    model.eval()
    n = len(data["y"])
    out = np.zeros(n, dtype=np.float64)
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(start + batch_size, n))
        logits = model(*_batch_tensors(data, idx))
        out[idx] = torch.sigmoid(logits).cpu().numpy()
    return out


def train_model(
    model: nn.Module,
    train: dict,
    val: dict,
    seed: int = 42,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    threads: int = 1,
) -> dict:
    """Train with BCE, early-stop on validation PR-AUC, restore the best epoch."""
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    n = len(train["y"])

    best_pr = -1.0
    best_state = None
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = gen.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            x_num, x_cat, lengths = _batch_tensors(train, idx)
            yb = torch.from_numpy(train["y"][idx])
            opt.zero_grad()
            loss = loss_fn(model(x_num, x_cat, lengths), yb)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        p_val = predict(model, val)
        val_pr = float(average_precision_score(np.asarray(val["y"], dtype=int), p_val))
        history.append(
            {"epoch": epoch, "train_loss": round(total / n, 4), "val_pr_auc": round(val_pr, 4)}
        )
        if val_pr > best_pr + 1e-6:
            best_pr = val_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return {
        "best_epoch": best_epoch,
        "best_val_pr_auc": round(float(best_pr), 4),
        "epochs_run": len(history),
        "history": history,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
    }
