"""Planting, training, and the cone-tightening correction. CPU only."""
import math
import numpy as np, torch

COSINES = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]   # true similarity of each planted pair
COFIRE = [0.0, 0.5]                          # share of u's firings that v copies (the rest is independent)
LAM_MIN, GAIN_MIN = 4.7, 0.03                # chosen on seed 1 only, then frozen
SHARE_MIN = 0.05                             # an outer ray must hold this share of a latent's tokens


def plant(background, seed, scale, reps=8, rate=0.01, strength=0.5, singles=0):
    """Add pairs of unit directions with known cosine to real activations. Returns data, directions, strengths, labels.
    `singles` more features with no partner are appended after the pairs (for measuring false alarms)."""
    n, d = background.shape
    g = torch.Generator().manual_seed(seed)
    rand, randn = (lambda: torch.rand(n, generator=g)), (lambda k: torch.randn(k, generator=g))
    x, dirs, coef, meta = background.clone(), [], [], []
    for c in COSINES:
        for q in COFIRE:
            for _ in range(reps):
                u = randn(d); u /= u.norm()
                w = randn(d); w -= w @ u * u; w /= w.norm()
                v = c * u + math.sqrt(1 - c * c) * w
                a = rand() < rate
                p = q + (1 - q) * rate
                b = torch.where(a, rand() < p, rand() < rate * (1 - p) / (1 - rate))
                ma = (1 + .25 * randn(n)).clamp(min=.2) * strength * scale * a
                mb = (1 + .25 * randn(n)).clamp(min=.2) * strength * scale * b
                ia, ib = a.nonzero()[:, 0], b.nonzero()[:, 0]
                x[ia] += ma[ia, None] * u; x[ib] += mb[ib, None] * v
                dirs += [u, v]; coef += [ma, mb]; meta.append((c, q))
    for _ in range(singles):
        u = randn(d); u /= u.norm(); a = rand() < rate
        ma = (1 + .25 * randn(n)).clamp(min=.2) * strength * scale * a
        ia = a.nonzero()[:, 0]; x[ia] += ma[ia, None] * u; dirs.append(u); coef.append(ma)
    return x, torch.stack(dirs), torch.stack(coef), meta


def train_topk(x, seed, steps, width=4096, k=32, batch=2048, lr=1e-3, log=None):
    """Plain TopK SAE with unit decoder atoms and an auxiliary loss that revives dead latents."""
    torch.manual_seed(seed)
    n, d = x.shape; n_train = int(.9 * n); scale = x.norm(dim=1).median() / math.sqrt(d)
    dec = torch.randn(width, d); dec /= dec.norm(dim=1, keepdim=True)
    enc = torch.nn.Parameter(dec.clone()); dec = torch.nn.Parameter(dec)
    b = torch.nn.Parameter(torch.zeros(width)); bd = torch.nn.Parameter(x.mean(0) / scale)
    params = [enc, dec, b, bd]; opt = torch.optim.Adam(params, lr=lr); last = torch.zeros(width, dtype=torch.long)
    for t in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr * min(1, (t + 1) / 100) * min(1, (steps - t) / (.2 * steps))
        y = x[torch.randint(0, n_train, (batch,))] / scale
        pre = torch.relu((y - bd) @ enc.T + b); val, idx = pre.topk(k)
        r = y - torch.zeros_like(pre).scatter(1, idx, val) @ dec - bd; loss = (r ** 2).mean()
        last += 1; last[idx[val > 0]] = 0; dead = last > 150
        if t % 4 == 0 and dead.sum() > 64:
            va, ia = torch.where(dead, pre, torch.zeros(())).topk(64)
            loss = loss + ((r.detach() - torch.zeros_like(pre).scatter(1, ia, va) @ dec) ** 2).mean() / 8
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): dec /= dec.norm(dim=1, keepdim=True)
        if log and t % 200 == 0: log(f"step {t} loss {loss.item():.4f}")
    return dict(enc=enc.detach(), dec=dec.detach(), b=b.detach(), bd=bd.detach(), scale=scale)


def encode(sae, x, k=32, chunk=8192):
    idx, val = [], []
    for i in range(0, len(x), chunk):
        v, j = torch.relu((x[i:i + chunk] / sae["scale"] - sae["bd"]) @ sae["enc"].T + sae["b"]).topk(k)
        idx.append(j); val.append(v)
    return torch.cat(idx), torch.cat(val)


def match(idx, val, coef, width, chunk=8192):
    """Correlation of every latent with every planted strength. Uses the truth: for scoring only."""
    n, f = coef.shape[1], coef.shape[0]
    s, s2, sc = torch.zeros(width), torch.zeros(width), torch.zeros(width, f)
    for i in range(0, n, chunk):
        z = torch.zeros(len(idx[i:i + chunk]), width).scatter(1, idx[i:i + chunk], val[i:i + chunk])
        s += z.sum(0); s2 += (z ** 2).sum(0); sc += z.T @ coef[:, i:i + chunk].T
    sd = (s2 / n - (s / n) ** 2).clamp(min=1e-12).sqrt()
    return (sc / n - s[:, None] / n * coef.mean(1)) / (sd[:, None] * coef.std(1))


def fit_rays(p, q, noise, iters=80):
    """Points (p, q) lie on rays q = slope * p plus noise. Compare one ray with two outer rays
    and a wider middle group (tokens where both features fire).
    Returns log-likelihood gain, the outer slopes, and the shares (low, high, middle)."""
    logp = lambda t, w: -.5 * ((q - t * p) / w) ** 2 - torch.log(w) - .5 * math.log(2 * math.pi)
    w0 = torch.full_like(p, noise); t0 = ((p * q).sum() / (p * p).sum()).item()
    base = logp(t0, w0).sum().item(); ratio = q / p; best = None
    for tail in (.03, .1, .25):
        t = [ratio.quantile(tail).item(), ratio.quantile(1 - tail).item()]; mid = sum(t) / 2
        share = torch.tensor([.4, .4, .2])
        for _ in range(iters):
            wide = torch.sqrt(noise ** 2 + (.15 * (t[1] - t[0]) * p) ** 2)
            like = torch.stack([logp(t[0], w0).exp(), logp(t[1], w0).exp(), logp(mid, wide).exp()]) * share[:, None] + 1e-12
            ll = torch.log(like.sum(0)).sum().item(); resp = like / like.sum(0); share = resp.mean(1)
            slope = lambda j: ((resp[j] * p * q).sum() / (resp[j] * p * p).sum().clamp(min=1e-9)).item()
            lo, hi, mid = slope(0), slope(1), slope(2)
            if lo > hi: lo, hi, share = hi, lo, share[[1, 0, 2]]
            t = [lo, hi]; mid = min(max(mid, lo), hi)
        if best is None or ll > best[0]: best = (ll, t, share.tolist())
    return best[0] - base, best[1], best[2]


class ConeTightener:
    """Re-estimates feature directions of a trained SAE from activations. Never sees the truth or retrains."""

    def __init__(self, x, idx, val, clip=3.0):
        self.x, self.idx, self.val = x, idx, val
        r = (x - x.median(0).values).norm(dim=1); self.keep = r < clip * r.median()   # drop massive-activation tokens
        kept = x[self.keep]; self.mean = kept.mean(0); cov = torch.cov(kept.T); d = x.shape[1]
        lam, u = torch.linalg.eigh(cov + 1e-6 * cov.trace() / d * torch.eye(d))
        self.whiten, self.color = u @ torch.diag(lam.rsqrt()) @ u.T, u @ torch.diag(lam.sqrt()) @ u.T
        self.sample = kept[::20] - self.mean

    def latent(self, j, min_on=300):
        """Rays seen by latent j: its mean direction, or two or more rays if its tokens clearly split."""
        on = (((self.idx == j) & (self.val > 0)).any(1) & self.keep).nonzero()[:, 0]
        if len(on) < min_on: return None
        z = self.x[on] - self.mean; m = z.mean(0); m = m / m.norm(); p = z @ m
        res = (z - torch.outer(p, m)) @ self.whiten                      # spread not explained by strength
        lam, u = torch.linalg.eigh(res.T @ res / len(on))
        e = u[:, -1] @ self.color; e = e - (e @ m) * m; e = e / e.norm()
        ok = p > .25 * p.median()
        gain, slopes, share = fit_rays(p[ok], (z @ e)[ok], (self.sample @ e).std().item())
        gain /= int(ok.sum()); split = lam[-1].item() > LAM_MIN and gain > GAIN_MIN
        rays = [(m + t * e) / (m + t * e).norm() for t, s in zip(slopes, share) if s >= SHARE_MIN] if split else []
        return dict(n=len(on), lam=lam[-1].item(), gain=gain, share=share, split=split, rays=rays or [m])

    @staticmethod
    def pair(a, b, same):
        """Extreme rays of the cone spanned by two latents: the outermost pair. None if it cannot tell them apart."""
        rays = (a["rays"] if a else []) + ([] if same or not b else b["rays"])
        if len(rays) < 2: return None
        gram = torch.stack(rays) @ torch.stack(rays).T; i = int(gram.argmin()); return rays[i // len(rays)], rays[i % len(rays)]


def degrees(x, y): return math.degrees(math.acos(max(-1.0, min(1.0, float(x @ y)))))
