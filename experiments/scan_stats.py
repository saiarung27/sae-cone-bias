"""Stage 1 of the blind scan: per-latent evidence for all latents. No truth is used. Saves data/scan_seed*.pt."""
import argparse, os, sys, time

import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import ConeTightener, encode, fit_rays, plant, train_topk

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "../data")

def load(seed, steps, singles, log=print):
    x = torch.from_numpy(np.load(os.path.join(DATA, "acts.npy"))); x = x - x.mean(0)
    x, dirs, coef, meta = plant(x, seed, x.norm(dim=1).median().item(), singles=singles)
    ck = os.path.join(DATA, f"sae_seed{seed}_steps{steps}_singles{singles}.pt")
    if os.path.exists(ck): sae = torch.load(ck)
    else: sae = train_topk(x, seed, steps, log=log); torch.save(sae, ck)
    return x, dirs, coef, meta, sae

def scan(x, sae, k=32, min_on=300, log=print):
    idx, val = encode(sae, x, k); fix = ConeTightener(x, idx, val); width = len(sae["dec"]); d = x.shape[1]
    rows = torch.arange(len(x)).repeat_interleave(k); flat = idx.reshape(-1); live = (val.reshape(-1) > 0) & fix.keep[rows]
    rows, flat = rows[live], flat[live]; order = flat.argsort(stable=True); rows = rows[order]
    count = torch.bincount(flat, minlength=width); start = torch.cat([torch.zeros(1, dtype=torch.long), count.cumsum(0)])
    use = torch.where(val > 0, idx, torch.full_like(idx, width)); out = {}
    g = torch.Generator().manual_seed(0); t0 = time.time()
    for j in range(width):
        if count[j] < min_on: continue
        on = rows[start[j]:start[j + 1]]; z = x[on] - fix.mean; m = z.mean(0); m = m / m.norm(); p = z @ m
        res = (z - torch.outer(p, m)) @ fix.whiten; cov = res.T @ res / len(on)
        b = torch.linalg.qr(torch.randn(d, 8, generator=g))[0]                      # top directions by subspace iteration
        for _ in range(12): b = torch.linalg.qr(cov @ b)[0]
        lam, w = torch.linalg.eigh(b.T @ cov @ b); e = (b @ w[:, -1]) @ fix.color; e = e - (e @ m) * m; e = e / e.norm()
        ok = p > .25 * p.median(); q = (z @ e)[ok]; pk = p[ok]; noise = (fix.sample @ e).std().item()
        gain, t, share = fit_rays(pk, q, noise); r = [(m + s * e) / (m + s * e).norm() for s in t]
        side = (q - t[0] * pk).abs() < (q - t[1] * pk).abs(); toks = on[ok]          # nearest outer ray
        rate = lambda s: torch.bincount(use[toks[s]].reshape(-1), minlength=width + 1)[:width] / max(int(s.sum()), 1)
        lo, hi = rate(side), rate(~side); lo[j] = hi[j] = 0
        i_lo, i_hi = int((lo - hi).argmax()), int((hi - lo).argmax())
        out[j] = dict(n=int(count[j]), lam=lam[-1].item(), lam2=lam[-2].item(), gain=gain / int(ok.sum()), share=share, rays=torch.stack(r), mean=m,
                      sep=(t[1] - t[0]) * pk.median().item() / noise, partner=(i_lo, i_hi), excess=((lo - hi)[i_lo].item(), (hi - lo)[i_hi].item()))
        if j % 500 == 0: log(f"latent {j} {time.time() - t0:.0f}s")
    return out, time.time() - t0

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--singles", type=int, default=100); a = ap.parse_args(); torch.set_num_threads(os.cpu_count() or 1)
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    x, dirs, coef, meta, sae = load(a.seed, a.steps, a.singles, log); stats, sec = scan(x, sae, log=log)
    torch.save(dict(stats=stats, seconds=sec), os.path.join(DATA, f"scan_seed{a.seed}.pt")); log(f"scanned {len(stats)} latents in {sec:.0f}s")
