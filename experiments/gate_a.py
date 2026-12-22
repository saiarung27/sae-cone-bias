"""Gate A (docs/Real-flags-protocol.md). First checks the two-group test on planted features; only if that holds are the flags opened.
Writes results/gate_a_validity.json and results/gate_a.json."""
import argparse, json, math, multiprocessing as mp, os, sys, time

import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import encode
from gate_lib import DATA, MIN_HALF, Background, agree, documents, halves, merge, split, tokens, two_groups
from scan_stats import load

CLOUDS, NEED = 200, 190                                      # beat 95% of one-group clouds
KINDS = ["planted", "singles", "controls", "flags"]


def setup(seed):
    x, _, _, _, sae = load(seed, 1600, 100); idx, val = encode(sae, x); first = halves(documents()); full = Background(x)
    kept = full.keep.nonzero()[:, 0]; g = torch.Generator().manual_seed(0)
    noise = (x[kept[torch.randperm(len(kept), generator=g)[:60000]]] - full.mean) @ full.whiten
    return dict(x=x, idx=idx, val=val, full=full, noise=noise, half=[(m.nonzero()[:, 0], Background(x[m])) for m in (first, ~first)], first=first)


def replicates(D, lat):
    pairs = []
    for h, (_, bg) in enumerate(D["half"]):
        side = D["first"] if h == 0 else ~D["first"]; keep = torch.zeros_like(side); keep[D["half"][h][0]] = bg.keep
        rows = tokens(lat, D["idx"], D["val"], side & keep)
        if min(map(len, rows)) < MIN_HALF: return dict(replicates=False, few_tokens=True)
        pairs.append(merge([split(D["x"][t] - bg.mean, bg) for t in rows]))
    (p, q), (r, s) = pairs; near = max(min(p @ r, q @ s), min(p @ s, q @ r)).item()
    return dict(replicates=agree(*pairs), few_tokens=False, degrees=math.degrees(math.acos(max(-1., min(1., near)))), cos=[float(p @ q), float(r @ s)])


def item(job):
    kind, i, lat = job; t = time.time(); r = dict(kind=kind, latents=list(lat), **replicates(D, lat))
    if r["replicates"] or kind == "planted":                 # an item that does not replicate has already failed the combined test
        g = torch.Generator().manual_seed(10000 * KINDS.index(kind) + i)                                   # own seed, so early stops elsewhere change nothing
        ok, e, w, l = two_groups([D["x"][t] - D["full"].mean for t in tokens(lat, D["idx"], D["val"], D["full"].keep)], D["full"], g, CLOUDS, NEED, D["noise"])
        r.update(two_groups=ok, evidence=e, clouds_beaten=w, clouds_not_beaten=l)
    r["both"] = r["replicates"] and r.get("two_groups", False); r["seconds"] = round(time.time() - t, 1); return r


def run(items, kinds, log):
    jobs = [(k, i, tuple(l)) for k in kinds for i, l in enumerate(items[k])]; out = []
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for r in pool.imap(item, jobs):
            out.append(r)
            if len(out) % 20 == 0: log(f"{len(out)}/{len(jobs)} items")
    return out


count = lambda rows, kind, key: sum(bool(r.get(key)) for r in rows if r["kind"] == kind)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--items", default=os.path.join(DATA, "../results/gate_a_items.json")); ap.add_argument("--out", default=os.path.join(DATA, "../results"))
    a = ap.parse_args(); torch.set_num_threads(1); t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    items = json.load(open(a.items)); D = setup(items["seed"]); log("ready")
    rows = run(items, ["planted", "singles"], log); n, m = len(items["planted"]), len(items["singles"])
    v = dict(planted=n, planted_two_groups=count(rows, "planted", "two_groups"), planted_replicate=count(rows, "planted", "replicates"), planted_both=count(rows, "planted", "both"),
             singles=m, singles_replicate=count(rows, "singles", "replicates"), singles_both=count(rows, "singles", "both"))
    v["valid"] = v["planted_two_groups"] >= .8 * n and v["singles_both"] <= .1 * m
    json.dump(dict(**v, rows=rows), open(os.path.join(a.out, "gate_a_validity.json"), "w"), indent=1); log(f"validity {v}")
    if not v["valid"]: sys.exit("The two-group test is not valid: the flags stay unopened.")
    rows = run(items, ["controls", "flags"], log); n, c = len(items["flags"]), len(items["controls"]); f = {k: count(rows, "flags", k) for k in ("replicates", "both")}; o = {k: count(rows, "controls", k) for k in ("replicates", "both")}
    checks = dict(replicate_60=f["replicates"] >= .6 * n, both_60=f["both"] >= .6 * n, replicate_gap_20=f["replicates"] / n - o["replicates"] / c >= .2, both_gap_20=f["both"] / n - o["both"] / c >= .2)
    r = dict(flags=n, flags_replicate=f["replicates"], flags_both=f["both"], controls=c, controls_replicate=o["replicates"], controls_both=o["both"],
             few_tokens_flags=count(rows, "flags", "few_tokens"), few_tokens_controls=count(rows, "controls", "few_tokens"),
             linked_flags=sum(len(l) == 2 for l in items["flags"]), linked_flags_both=sum(x["both"] for x in rows if x["kind"] == "flags" and len(x["latents"]) == 2),
             checks=checks, passed=all(checks.values()), seconds=round(time.time() - t0))
    json.dump(dict(**r, rows=rows), open(os.path.join(a.out, "gate_a.json"), "w"), indent=1); log(json.dumps(r))
