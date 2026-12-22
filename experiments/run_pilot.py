"""First pilot: raw SAE angles for planted pairs, undertrained SAEs (800 steps), no correction.
Backgrounds: real activations (seeds 1 and 2) and Gaussian noise with the same covariance (seed 1).
Latents are matched on the held-out last tenth of tokens. Writes results/pilot_pairs_800steps.csv."""
import os, sys

import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import degrees, encode, match, plant, train_topk

HERE = os.path.dirname(os.path.abspath(__file__)); COLS = ["ra", "rb"], ["probe_a", "probe_b"], ["erra", "errb"]

def probe(x, coef, cut):
    """How well a supervised linear probe recovers each planted strength on held-out tokens (a ceiling)."""
    m = x[:cut].mean(0); d = x.shape[1]; z = x[:cut] - m; y = coef[:, :cut]; y = y - y.mean(1, keepdim=True)
    w = torch.linalg.solve(z.T @ z / cut + 1e-3 * torch.eye(d), z.T @ y.T / cut)
    p = (x[cut:] - m) @ w; p = p - p.mean(0); t = coef[:, cut:].T; t = t - t.mean(0)
    return (p * t).sum(0) / (p.norm(dim=0) * t.norm(dim=0))

if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 1)
    base = torch.from_numpy(np.load(os.path.join(HERE, "../data/acts.npy"))); base = base - base.mean(0); n, d = base.shape
    scale = base.norm(dim=1).median().item(); chol = torch.linalg.cholesky(base.T @ base / n + 1e-4 * torch.eye(d)); cut = int(.9 * n); rows = []
    for name, seed in (("real", 1), ("gauss", 1), ("real", 2)):
        bg = base if name == "real" else torch.randn(n, d, generator=torch.Generator().manual_seed(99)) @ chol.T
        x, dirs, coef, meta = plant(bg, seed, scale); sae = train_topk(x, seed, 800, log=lambda s: print(name, seed, s, flush=True))
        idx, val = encode(sae, x[cut:]); corr = match(idx, val, coef[:, cut:], len(sae["dec"])); best = corr.argmax(0).tolist(); pr = probe(x, coef, cut); D = sae["dec"]
        for k, (c, q) in enumerate(meta):
            a, b = 2 * k, 2 * k + 1; la, lb = best[a], best[b]; angle = float(np.degrees(np.arccos(c)))
            row = dict(cos=c, cofire=q, merged=la == lb, rep_cos=float(D[la] @ D[lb]), ra=corr[la, a].item(), rb=corr[lb, b].item(), erra=degrees(D[la], dirs[a]),
                       errb=degrees(D[lb], dirs[b]), angle=angle, probe_a=pr[a].item(), probe_b=pr[b].item(), bg=name, seed=seed)
            row["ok"] = la != lb and min(row["ra"], row["rb"]) > .8 and max(row["erra"], row["errb"]) < min(18, angle / 2); rows.append(row)
    t = pd.DataFrame(rows); t["r"], t["probe"], t["err"] = t[COLS[0]].min(axis=1), t[COLS[1]].min(axis=1), t[COLS[2]].max(axis=1)
    t = t[["cos", "cofire", "merged", "rep_cos", "ra", "rb", "erra", "errb", "angle", "probe_a", "probe_b", "ok", "bg", "seed", "r", "probe", "err"]]
    t.to_csv(os.path.join(HERE, "../results/pilot_pairs_800steps.csv"), index=False)
    print(t.groupby(["bg", "cofire", "cos"])[["ok", "merged", "rep_cos", "r", "probe", "err"]].mean().round(2).to_string())
