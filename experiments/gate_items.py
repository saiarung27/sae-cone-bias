"""Fixes the Gate A items for a seed before anything is tested: the flags on the model's own features and one control per flag.
The truth is used only to leave planted features out. Writes results/gate_a_items.json."""
import argparse, json, math, os, random, sys

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import encode, match
from gate_lib import DATA, documents, halves
from scan_decide import decide
from scan_stats import load, scan

OWN = 0.1                                                    # a latent is the model's own if it tracks no planted feature this well


def planted_flags(flags, dirs, meta):
    """The best correct flag for each planted pair with similarity .5 to .9 (scoring rule of docs/Scan-protocol.md)."""
    best = {}
    for f in flags:
        p, q = f["rays"]
        for k, (c, _) in enumerate(meta):
            u, v = dirs[2 * k], dirs[2 * k + 1]; near = max(min(p @ u, q @ v), min(p @ v, q @ u)).item()
            if .5 <= c <= .9 and near >= math.cos(math.radians(15)) and abs(f["cos"] - c) <= .1 and near > best.get(k, (0,))[0]: best[k] = (near, f["latents"])
    return [v[1] for _, v in sorted(best.items())]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=4); a = ap.parse_args(); torch.set_num_threads(1)
    x, dirs, coef, meta, sae = load(a.seed, 1600, 100); path = os.path.join(DATA, f"scan_seed{a.seed}.pt")
    stats = torch.load(path, weights_only=False)["stats"] if os.path.exists(path) else scan(x, sae)[0]
    idx, val = encode(sae, x); corr = match(idx, val, coef, len(sae["dec"])); top = corr.max(1).values; flags = decide(stats)
    own = sorted(f["latents"] for f in flags if max(top[j].item() for j in f["latents"]) < OWN); used = {j for f in flags for j in f["latents"]}
    reject = [j for j, s in stats.items() if s["lam"] / s["lam2"] < 1.3 and top[j] < OWN and j not in used]
    rnd = random.Random(0); controls = []
    for lat in own:                                           # one control per flag: random among the five closest in token count
        n = min(stats[j]["n"] for j in lat); near = sorted((j for j in reject if j not in controls), key=lambda j: (abs(math.log(stats[j]["n"] / n)), j))
        controls.append(rnd.choice(near[:5]))
    singles = sorted({int(j) for j in corr.max(0).indices[2 * len(meta):]} & set(stats)); docs = documents(); first = halves(docs)
    out = dict(seed=a.seed, flags=own, controls=[(j,) for j in controls], planted=planted_flags(flags, dirs, meta), singles=[(j,) for j in singles],
               flag_tokens=[[stats[j]["n"] for j in f] for f in own], control_tokens=[stats[j]["n"] for j in controls],
               documents=len(docs.unique()), documents_first_half=len(docs[first].unique()), tokens_first_half=int(first.sum()))
    name = "gate_a_items.json" if a.seed == 4 else f"../data/gate_a_items_seed{a.seed}.json"
    json.dump(out, open(os.path.join(DATA, "../results", name), "w")); print({k: len(v) if isinstance(v, list) else v for k, v in out.items()})
