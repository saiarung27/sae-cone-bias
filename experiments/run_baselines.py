"""Do simpler methods do as well? Same data, SAEs, latent matching and scoring as run_planted.py.

raw    decoder atoms as trained
mean   average activation over the tokens where the latent fires, minus the overall average
solo   the same, but only over tokens where the partner latent is off (falls back to `mean` below 100 such tokens)
cone   ConeTightener, unchanged
"""
import argparse, os, sys

import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import ConeTightener, degrees, encode, match, plant

HERE = os.path.dirname(os.path.abspath(__file__)); DATA, OUT = os.path.join(HERE, "../data"), os.path.join(HERE, "../results")
unit = lambda t: t / t.norm()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=1600)
    a = ap.parse_args(); torch.set_num_threads(os.cpu_count() or 1)
    x = torch.from_numpy(np.load(os.path.join(DATA, "acts.npy"))); x = x - x.mean(0)
    x, dirs, coef, meta = plant(x, a.seed, x.norm(dim=1).median().item())
    sae = torch.load(os.path.join(DATA, f"sae_seed{a.seed}_steps{a.steps}.pt")); idx, val = encode(sae, x)
    best = match(idx, val, coef, len(sae["dec"])).argmax(0).tolist(); fix = ConeTightener(x, idx, val)
    on = {j: ((idx == j) & (val > 0)).any(1) & fix.keep for j in set(best)}; info = {j: fix.latent(j) for j in on}
    avg = lambda mask: unit(x[mask].mean(0) - fix.mean); rows = []
    for k, (c, q) in enumerate(meta):
        u, v = dirs[2 * k], dirs[2 * k + 1]; la, lb = best[2 * k], best[2 * k + 1]; same = la == lb
        solo = lambda j, other: avg(on[j] & ~on[other]) if int((on[j] & ~on[other]).sum()) >= 100 else avg(on[j])
        pairs = dict(raw=None if same else (sae["dec"][la], sae["dec"][lb]), mean=None if same else (avg(on[la]), avg(on[lb])),
                     solo=None if same else (solo(la, lb), solo(lb, la)), cone=fix.pair(info[la], info[lb], same))
        for name, p in pairs.items():
            row = dict(seed=a.seed, steps=a.steps, true_cos=c, cofire=q, merged=same, method=name, cos=np.nan, err=np.nan)
            if p: row.update(cos=float(p[0] @ p[1]), err=min(max(degrees(p[0], u), degrees(p[1], v)), max(degrees(p[0], v), degrees(p[1], u))))
            rows.append(row)
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, f"baselines_seed{a.seed}_steps{a.steps}.csv"), index=False)

if __name__ == "__main__": main()
