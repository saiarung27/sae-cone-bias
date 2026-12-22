"""Blind scan end to end: train, scan every latent, flag pairs, and only then load the truth and score."""
import argparse, json, os, sys, time

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import encode, match
from scan_decide import RULES, decide, score
from scan_stats import DATA, load, scan

OUT = os.path.join(DATA, "../results")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--singles", type=int, default=100); a = ap.parse_args(); torch.set_num_threads(os.cpu_count() or 1)
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    x, dirs, coef, meta, sae = load(a.seed, a.steps, a.singles, log); log("SAE ready")
    t1 = time.time(); stats, _ = scan(x, sae, log=log); flags = decide(stats); seconds = time.time() - t1; log(f"{len(flags)} flags")
    idx, val = encode(sae, x); best = match(idx, val, coef, len(sae["dec"])).max(0)          # truth enters here, for scoring only
    r = score(flags, dict(dirs=dirs, meta=meta, latent=best.indices), len(stats)); width = len(sae["dec"])
    r.update(seed=a.seed, latents=width, scan_seconds=round(seconds), threads=torch.get_num_threads(), rules=RULES,
             cells={f"cofire {q} true {c}": v for (q, c), v in sorted(r["cells"].items())},
             passed=r["found"] >= .8 * r["of"] and r["single_alarms"] <= .05 * r["singles"])
    json.dump(r, open(os.path.join(OUT, f"scan_seed{a.seed}.json"), "w"), indent=1); print(json.dumps(r, indent=1))
