"""Gate A's setup for activations too large for memory: the same quantities as gate_a.setup, read from disk in chunks."""
import os, sys

import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import encode

CHUNK = 65536


class Rows:
    """Rows of a file of width d, returned as float32 tensors."""
    def __init__(self, path, d=512, dtype=np.float32): self.a = np.memmap(path, dtype=dtype, mode="r").reshape(-1, d)
    def __len__(self): return len(self.a)
    def __getitem__(self, t): return torch.from_numpy(np.array(self.a[t.numpy() if isinstance(t, torch.Tensor) else t], dtype=np.float32))
    def chunks(self):
        for i in range(0, len(self), CHUNK): yield i, self[slice(i, i + CHUNK)]


class Background:
    """gate_lib.Background for the rows in `use`. `keep` covers all rows and is False outside `use`."""
    def __init__(self, x, use, clip=3.0, columns=64):
        n, d = int(use.sum()), x.a.shape[1]; med = torch.empty(d)
        for c in range(0, d, columns):                        # exact column medians, a few columns at a time
            part = torch.empty(min(columns, d - c), n); at = 0
            for i, z in x.chunks(): z = z[use[i:i + CHUNK], c:c + columns]; part[:, at:at + len(z)] = z.T; at += len(z)
            for k in range(len(part)): med[c + k] = part[k].median()
        del part; r = torch.cat([(z - med).norm(dim=1) for _, z in x.chunks()]); self.keep = use & (r < clip * r[use].median()); m = int(self.keep.sum())
        self.mean = (sum(z[self.keep[i:i + CHUNK]].double().sum(0) for i, z in x.chunks()) / m).float(); cov = torch.zeros(d, d, dtype=torch.float64)
        for i, z in x.chunks(): y = (z[self.keep[i:i + CHUNK]] - self.mean).double(); cov += y.T @ y
        cov = (cov / (m - 1)).float(); lam, u = torch.linalg.eigh(cov + 1e-6 * cov.trace() / d * torch.eye(d))
        self.whiten, self.color = u @ torch.diag(lam.rsqrt()) @ u.T, u @ torch.diag(lam.sqrt()) @ u.T
        self.sample = x[self.keep.nonzero()[:, 0][::20]] - self.mean


def encode_all(x, sae):
    parts = [encode(sae, z) for _, z in x.chunks()]; return torch.cat([i.int() for i, _ in parts]), torch.cat([v for _, v in parts])


def setup(path, sae, first):
    """The dictionary that gate_a and power_check work from. `first` marks tokens of the first half of the documents."""
    x = Rows(path); idx, val = encode_all(x, sae); every = torch.ones(len(x), dtype=torch.bool); full = Background(x, every); sides = [Background(x, m) for m in (first, ~first)]
    kept = full.keep.nonzero()[:, 0]; g = torch.Generator().manual_seed(0); noise = (x[kept[torch.randperm(len(kept), generator=g)[:60000]]] - full.mean) @ full.whiten
    return dict(x=x, idx=idx, val=val, full=full, noise=noise, half=[(slice(None), s) for s in sides], use=[s.keep for s in sides], first=first)
