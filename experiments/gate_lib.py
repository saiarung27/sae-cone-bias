"""Shared pieces of Gate A (docs/Real-flags-protocol.md): documents, force-splitting, matching, one-group clouds. No truth is used here."""
import ctypes, math, os, subprocess, sys

import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import ConeTightener, fit_rays
from scan_decide import RULES
from scan_stats import DATA

DEG, COS_TOL, MIN_HALF = 15.0, 0.1, 150


def documents(n_seq=5200, ctx=128):
    """Document number of every row of acts.npy, by repeating the tokenisation of collect_activations.py."""
    path = os.path.join(DATA, "docs.npy")
    if not os.path.exists(path):
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer
        from collect_activations import MODEL, MODEL_REV
        tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV); doc = []
        for k, text in enumerate(pq.read_table(os.path.join(DATA, "pile10k.parquet"), columns=["text"]).column("text").to_pylist()):
            doc += [k] * (len(tok(text[:6000])["input_ids"]) + 1)
            if len(doc) >= n_seq * ctx: break
        np.save(path, np.array(doc[:len(doc) // ctx * ctx]).reshape(-1, ctx)[:n_seq, 1:].reshape(-1))
    return torch.from_numpy(np.load(path))


def halves(docs, seed=0):
    """True for tokens whose document falls in the first half of a seeded shuffle of the documents."""
    ids = docs.unique(); first = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed))[:len(ids) // 2]]
    return torch.isin(docs, first)


class Background:
    """Mean, whitening and background noise estimated from the given tokens only."""
    def __init__(self, x):
        f = ConeTightener(x, None, None); self.keep, self.mean, self.whiten, self.color, self.sample = f.keep, f.mean, f.whiten, f.color, f.sample


def split(z, bg):
    """Force a two-ray split of centred tokens z, with the scan's own steps and no threshold."""
    m = z.mean(0); m = m / m.norm(); p = z @ m; res = (z - torch.outer(p, m)) @ bg.whiten
    lam, w = torch.linalg.eigh(res.T @ res / len(z)); e = w[:, -1] @ bg.color; e = e - (e @ m) * m; e = e / e.norm()
    ok = p > .25 * p.median(); gain, t, share = fit_rays(p[ok], (z @ e)[ok], (bg.sample @ e).std().item())
    return dict(n=len(z), gain=gain, share=share, rays=torch.stack([(m + s * e) / (m + s * e).norm() for s in t]))


def _library():
    """groups.c, compiled on first use."""
    lib = os.path.join(DATA, "groups.so"); src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "groups.c")
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", src, "-o", f"{lib}.{os.getpid()}", "-lm"], check=True); os.replace(f"{lib}.{os.getpid()}", lib)
    f = ctypes.CDLL(lib).evidence; f.restype = ctypes.c_double; fp, dp = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
    f.argtypes = [fp, fp, ctypes.c_int, ctypes.c_double, dp, dp, ctypes.c_int, ctypes.c_int]; return f


def evidence(p, q, noise, tails=(.05, .2), iters=40):
    """Evidence for two groups over one spread-out group, per token (groups.c)."""
    global _evidence
    if "_evidence" not in globals(): _evidence = _library()
    r = (q / p).float().contiguous(); base = ((noise / p) ** 2).float().contiguous(); k = len(tails); D = ctypes.c_double * k
    ptr = lambda t: ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))
    return _evidence(ptr(r), ptr(base), len(r), max(r.std().item(), 1e-6), D(*[r.quantile(t).item() for t in tails]), D(*[r.quantile(1 - t).item() for t in tails]), k, iters)


def merge(parts):
    """The scan's rule for turning one or two latents into one pair of directions."""
    if len(parts) == 1: return tuple(parts[0]["rays"])
    a, b = parts; m = a["rays"] @ b["rays"].T; order = [0, 1] if m[0, 0] + m[1, 1] >= m[0, 1] + m[1, 0] else [1, 0]
    if min(m[0, order[0]], m[1, order[1]]) >= math.cos(math.radians(RULES["agree_deg"])):
        avg = a["rays"] + b["rays"][order]; return tuple(avg / avg.norm(dim=1, keepdim=True))
    pool = torch.stack([t for s in parts for t, w in zip(s["rays"], s["share"]) if w >= RULES["share_pool"]])
    i = int((pool @ pool.T).argmin()); return pool[i // len(pool)], pool[i % len(pool)]


def agree(a, b):
    """Both directions within 15 degrees across halves, and the two similarities within 0.1."""
    (p, q), (r, s) = a, b; worst = max(min(p @ r, q @ s), min(p @ s, q @ r)).item()
    return worst >= math.cos(math.radians(DEG)) and abs(float(p @ q) - float(r @ s)) <= COS_TOL


def look(z, bg):
    """Two-group evidence for centred tokens z along their main extra direction, and what is needed to imitate them."""
    m = z.mean(0); m = m / m.norm(); p = z @ m; res = (z - torch.outer(p, m)) @ bg.whiten
    lam, w = torch.linalg.eigh(res.T @ res / len(z)); e = w[:, -1] @ bg.color; e = e - (e @ m) * m; e = e / e.norm(); ok = p > .25 * p.median()
    return evidence(p[ok], (z @ e)[ok], (bg.sample @ e).std().item()), dict(p=p, lam=lam.clamp(min=0), w=w, mean=m)


def one_group(s, bg, g, noise=None):
    """A cloud with the mean direction, strengths and covariance in s, but a single group. Spread beyond the background
    grows with strength, as for one feature whose direction varies smoothly. Background noise is Gaussian, or drawn from
    `noise`, a pool of whitened real tokens, which keeps the heavy tails of real activations."""
    n, d = len(s["p"]), len(s["mean"]); lam, p = s["lam"], s["p"]; grow = (p / p.pow(2).mean().sqrt())[:, None]
    base = torch.randn(n, d, generator=g) if noise is None else noise[torch.randint(len(noise), (n,), generator=g)] @ s["w"]
    r = base * lam.clamp(max=1).sqrt() + grow * torch.randn(n, d, generator=g) * (lam - 1).clamp(min=0).sqrt()
    return torch.outer(p, s["mean"]) + r @ (s["w"].T @ bg.color)


class Clouds:
    """look(one_group(s, bg, g, noise), bg)[0] without the products that cancel: coordinates stay whitened, in the basis s["w"],
    where colouring followed by whitening is the identity."""
    def __init__(self, s, bg, noise):
        self.s, self.bg, self.noise = s, bg, noise @ s["w"]; self.back = s["w"].T @ bg.color; self.white = bg.whiten @ s["w"]
        lam, p = s["lam"], s["p"]; self.a, self.b = lam.clamp(max=1).sqrt(), (lam - 1).clamp(min=0).sqrt(); self.on = self.b > 0
        self.grow = (p / p.pow(2).mean().sqrt())[:, None]

    def draw(self, g):
        s, bg, n = self.s, self.bg, len(self.s["p"]); y = self.noise[torch.randint(len(self.noise), (n,), generator=g)] * self.a
        y[:, self.on] += self.grow * torch.randn(n, int(self.on.sum()), generator=g) * self.b[self.on]
        along = lambda v: s["p"] * (s["mean"] @ v) + y @ (self.back @ v)                                         # z @ v
        m = s["p"].mean() * s["mean"] + y.mean(0) @ self.back; m = m / m.norm(); p = along(m)
        y0 = y + torch.outer(s["p"], s["mean"] @ self.white) - torch.outer(p, m @ self.white)
        e = torch.linalg.eigh(y0.T @ y0 / n)[1][:, -1] @ self.back; e = e - (e @ m) * m; e = e / e.norm(); ok = p > .25 * p.median()
        return evidence(p[ok], along(e)[ok], (bg.sample @ e).std().item())


def two_groups(clouds, bg, g, total, need, noise):
    """Does the real evidence beat at least `need` of `total` one-group clouds? Stops only when the answer can no longer
    change, so the verdict is the one a full run would give. `clouds` holds the centred tokens of each latent of an item."""
    n = sum(map(len, clouds)); seen = [look(z, bg) for z in clouds]; real = sum(e * len(z) for (e, _), z in zip(seen, clouds)) / n; wins = losses = 0
    sims = [Clouds(s, bg, noise) for _, s in seen]
    while wins < need and losses <= total - need:
        beat = real > sum(c.draw(g) * len(z) for c, z in zip(sims, clouds)) / n; wins += beat; losses += not beat
    return wins >= need, real, wins, losses


def tokens(latents, idx, val, keep):
    """Kept rows on which each latent is active."""
    return [(((idx == j) & (val > 0)).any(1) & keep).nonzero()[:, 0] for j in latents]
