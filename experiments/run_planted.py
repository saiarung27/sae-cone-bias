"""End-to-end test: plant pairs, train a TopK SAE, compare raw and corrected angles with the truth."""
import argparse, os, sys, time

import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import ConeTightener, degrees, encode, match, plant, train_topk

HERE = os.path.dirname(os.path.abspath(__file__)); DATA, OUT = os.path.join(HERE, "../data"), os.path.join(HERE, "../results")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=1600)
    a = ap.parse_args(); torch.set_num_threads(os.cpu_count() or 1); t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    x = torch.from_numpy(np.load(os.path.join(DATA, "acts.npy"))); x = x - x.mean(0)
    x, dirs, coef, meta = plant(x, a.seed, x.norm(dim=1).median().item())
    ck = os.path.join(DATA, f"sae_seed{a.seed}_steps{a.steps}.pt")
    if os.path.exists(ck): sae = torch.load(ck); log("loaded trained SAE")
    else: sae = train_topk(x, a.seed, a.steps, log=log); torch.save(sae, ck)
    idx, val = encode(sae, x); corr = match(idx, val, coef, len(sae["dec"])); fixer = ConeTightener(x, idx, val)
    best = corr.argmax(0).tolist(); info = {j: fixer.latent(j) for j in set(best)}; rows = []
    for k, (c, q) in enumerate(meta):
        u, v = dirs[2 * k], dirs[2 * k + 1]; la, lb = best[2 * k], best[2 * k + 1]; da, db = sae["dec"][la], sae["dec"][lb]
        pr = fixer.pair(info[la], info[lb], la == lb)
        row = dict(seed=a.seed, true_cos=c, cofire=q, merged=la == lb, raw_cos=float(da @ db),
                   raw_err=max(degrees(da, u), degrees(db, v)), fixed_cos=np.nan, fixed_err=np.nan)
        if pr: row.update(fixed_cos=float(pr[0] @ pr[1]), fixed_err=min(max(degrees(pr[0], u), degrees(pr[1], v)), max(degrees(pr[0], v), degrees(pr[1], u))))
        rows.append(row)
    single = [info[j]["split"] for j in info if info[j] and int((corr[j] > .3).sum()) == 1]
    d = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True); d.to_csv(os.path.join(OUT, f"planted_seed{a.seed}" + ("" if a.steps == 1600 else f"_steps{a.steps}") + ".csv"), index=False)
    g = d.groupby(["cofire", "true_cos"]); log("done")
    print(g.agg(n=("merged", "size"), merged=("merged", "sum"), raw_cos=("raw_cos", "median"), fixed_cos=("fixed_cos", "median"),
                raw_err=("raw_err", "median"), fixed_err=("fixed_err", "median"), worst=("fixed_err", "max"), unresolved=("fixed_cos", lambda s: int(s.isna().sum()))).round(2).to_string())
    print(f"single-feature latents wrongly split: {sum(single)} of {len(single)}")

if __name__ == "__main__": main()
