"""Truth for scoring only: planted directions, labels, and the latent that best tracks each planted feature."""
import argparse, os, sys

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import encode, match
from scan_stats import DATA, load

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--singles", type=int, default=100); a = ap.parse_args()
    x, dirs, coef, meta, sae = load(a.seed, a.steps, a.singles); idx, val = encode(sae, x)
    corr = match(idx, val, coef, len(sae["dec"])); best = corr.max(0)
    torch.save(dict(dirs=dirs, meta=meta, latent=best.indices, corr=best.values), os.path.join(DATA, f"truth_seed{a.seed}.pt"))
