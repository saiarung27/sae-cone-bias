"""Can the Gate A test see true pairs as rare as the flags? (docs/More-text-protocol.md, optional first step.)
Planted pairs of seed 4, old text, cut at random to the flags' token counts. No flag is tested: only their counts are read.
Rule fixed before the run: among draws at 300 to 3,500 tokens, at least 80% replicating means scarcity is not the main cause of Gate A's failure.
Writes results/power_check.json."""
import json, math, multiprocessing as mp, os, random, sys, time

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_a
from gate_lib import DATA, MIN_HALF, agree, merge, split, tokens, two_groups

OUT = os.path.join(DATA, "../results"); GROUPS = [(0, 600), (600, 1200), (1200, 3500), (3500, 10 ** 9)]; CURVE = [309, 600, 900, 1200, 2200, 3500]


def cut(rows, n, seed):
    if n is None or n >= len(rows): return rows
    return rows[torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))[:n]].sort().values


def draw(job):
    what, i, lat, n = job; D = gate_a.D; rows = [cut(t, n, 1000 * i + k) for k, t in enumerate(tokens(lat, D["idx"], D["val"], D["full"].keep))]
    r = dict(what=what, latents=list(lat), tokens=n, replicates=False, few_tokens=False); pairs = []
    for h, (_, bg) in enumerate(D["half"]):
        side = [t[D["use"][h][t]] for t in rows]
        if min(map(len, side)) < MIN_HALF: r["few_tokens"] = True; break
        pairs.append(merge([split(D["x"][t] - bg.mean, bg) for t in side]))
    if len(pairs) == 2:
        (p, q), (u, v) = pairs; near = max(min(p @ u, q @ v), min(p @ v, q @ u)).item()
        r.update(replicates=agree(*pairs), degrees=math.degrees(math.acos(max(-1., min(1., near)))), cos=[float(p @ q), float(u @ v)])
    if what == "matched" and r["replicates"]:
        r["two_groups"] = two_groups([D["x"][t] - D["full"].mean for t in rows], D["full"], torch.Generator().manual_seed(90000 + i), gate_a.CLOUDS, gate_a.NEED, D["noise"])[0]
    r["both"] = r["replicates"] and r.get("two_groups", False); return r


if __name__ == "__main__":
    torch.set_num_threads(1); t0 = time.time(); items = json.load(open(os.path.join(OUT, "gate_a_items.json"))); D = gate_a.D = gate_a.setup(items["seed"]); D["use"] = []
    for h, (at, bg) in enumerate(D["half"]): u = torch.zeros(len(D["x"]), dtype=torch.bool); u[at] = bg.keep; D["use"].append(u)
    pairs = [tuple(l) for l in items["planted"]]; counts = [min(t) for t in items["flag_tokens"]]; order = pairs[:]; random.Random(0).shuffle(order)
    jobs = [("full", i, l, None) for i, l in enumerate(pairs)] + [("matched", i, order[i % len(order)], n) for i, n in enumerate(counts)]
    jobs += [("curve", 100 + 50 * c + i, l, n) for c, n in enumerate(CURVE) for i, l in enumerate(pairs)]
    print(f"[{time.time() - t0:.0f}s] ready, {len(jobs)} draws", flush=True)
    with mp.get_context("fork").Pool(os.cpu_count()) as pool: rows = pool.map(draw, jobs, chunksize=1)
    m = [r for r in rows if r["what"] == "matched"]; low = [r for r in m if r["tokens"] < 3500]; n = lambda R, k: sum(bool(r.get(k)) for r in R)
    s = dict(low=len(low), low_replicate=n(low, "replicates"), low_both=n(low, "both"), low_few_tokens=n(low, "few_tokens"), all=len(m), all_replicate=n(m, "replicates"), all_both=n(m, "both"),
             groups=[dict(tokens=g, draws=len(R), replicate=n(R, "replicates"), both=n(R, "both"), few_tokens=n(R, "few_tokens")) for g in GROUPS for R in [[r for r in m if g[0] <= r["tokens"] < g[1]]]],
             by_kind={k: [n(R, "replicates"), len(R)] for k, w in (("one latent", 1), ("two latents", 2)) for R in [[r for r in low if len(r["latents"]) == w]]},
             curve=[dict(tokens=c, replicate=n(R, "replicates"), few_tokens=n(R, "few_tokens"), of=len(R)) for c in CURVE for R in [[r for r in rows if r["what"] == "curve" and r["tokens"] == c]]],
             uncut_replicate=n([r for r in rows if r["what"] == "full"], "replicates"), uncut=len(pairs), seconds=round(time.time() - t0))
    s["scarcity_not_main_cause"] = s["low_replicate"] >= .8 * s["low"]
    json.dump(dict(**s, rows=rows), open(os.path.join(OUT, "power_check.json"), "w"), indent=1); print(json.dumps(s, indent=1))
