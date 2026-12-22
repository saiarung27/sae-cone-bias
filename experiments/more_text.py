"""The same 74 flags on five times more text (docs/More-text-protocol.md). Three steps, in this order:
collect: new activations plus planted features -> data/more_acts.f32
items:   token counts, controls and planted draws -> results/more_text_items.json (commit before the next step)
run:     validity checks, and only if they hold, controls and flags -> results/more_text_validity.json, results/more_text.json"""
import argparse, json, math, multiprocessing as mp, os, random, sys, threading, time

import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gate_a, gate_stream, power_check
from conebias import COFIRE, COSINES, degrees, encode, match, plant
from gate_lib import DATA, halves, merge, split, tokens
from scan_decide import decide
from scan_stats import load

OUT = os.path.join(DATA, "../results"); ACTS = os.path.join(DATA, "more_acts.f32"); DOCS = os.path.join(DATA, "more_docs.npy"); DONE = os.path.join(DATA, "more_text_rows.jsonl")
CTX, SEQUENCES, FIRST_DOC, PLANT_SEED = 128, 26000, 1117, 104      # documents 0 to 1,116 were used before
GROUPS = [(0, 3000), (3000, 6000), (6000, 17500), (17500, 10 ** 9)]; peak = 0.


def watch():
    """Peak private memory of this script and its workers, in GB."""
    global peak
    while True:
        total = 0
        for p in filter(str.isdigit, os.listdir("/proc")):
            try:
                if b"more_text.py" in open(f"/proc/{p}/cmdline", "rb").read(): total += sum(int(l.split()[1]) for l in open(f"/proc/{p}/smaps_rollup") if l.startswith("Pss_Anon"))
            except OSError: pass
        peak = max(peak, total / 1e6); time.sleep(1)


def firings(n, d, seed, scale, reps=8, rate=0.01, strength=0.5, singles=100):
    """The random draws of conebias.plant without the data: directions, and for each feature the rows it fires on and how strongly."""
    g = torch.Generator().manual_seed(seed); rand, randn = (lambda: torch.rand(n, generator=g)), (lambda k: torch.randn(k, generator=g)); dirs, fire = [], []
    def add(on, m): i = on.nonzero()[:, 0]; fire.append((i, m[i]))
    size = lambda on: (1 + .25 * randn(n)).clamp(min=.2) * strength * scale * on
    for c in COSINES:
        for q in COFIRE:
            for _ in range(reps):
                u = randn(d); u /= u.norm(); w = randn(d); w -= w @ u * u; w /= w.norm(); a = rand() < rate; p = q + (1 - q) * rate
                b = torch.where(a, rand() < p, rand() < rate * (1 - p) / (1 - rate)); ma = size(a); mb = size(b); add(a, ma); add(b, mb); dirs += [u, c * u + math.sqrt(1 - c * c) * w]
    for _ in range(singles): u = randn(d); u /= u.norm(); a = rand() < rate; add(a, size(a)); dirs.append(u)
    return torch.stack(dirs), fire


def collect(path, docs_path, first_doc, sequences, mean, dirs, fire, log):
    """Activations of the documents from `first_doc` on, centred on the old mean, with the planted features added, written in batches."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    from collect_activations import MODEL, MODEL_REV
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV); lm = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32).eval(); ids, doc = [], []
    for k, text in enumerate(pq.read_table(os.path.join(DATA, "pile10k.parquet"), columns=["text"]).column("text").to_pylist()):
        if k < first_doc: continue
        t = tok(text[:6000])["input_ids"] + [0]; ids += t; doc += [k] * len(t)
        if len(ids) >= sequences * CTX: break
    assert len(ids) >= sequences * CTX, "not enough text"
    ids = torch.tensor(ids[:sequences * CTX]).view(-1, CTX); np.save(docs_path, np.array(doc[:sequences * CTX]).reshape(-1, CTX)[:, 1:].reshape(-1)); n = sequences * (CTX - 1)
    row = torch.cat([i for i, _ in fire]); feature = torch.cat([torch.full((len(i),), f, dtype=torch.int32) for f, (i, _) in enumerate(fire)]); size = torch.cat([m for _, m in fire])
    order = row.argsort(stable=True); row, feature, size = row[order], feature[order], size[order]; store = {}
    lm.gpt_neox.layers[3].register_forward_hook(lambda m, i, o: store.__setitem__("x", o[0] if isinstance(o, tuple) else o))
    with torch.no_grad(), open(path + ".part", "wb") as f:
        for b in range(0, len(ids), 64):
            lm.gpt_neox(ids[b:b + 64]); x = store["x"][:, 1:].reshape(-1, 512) - mean; at = b * (CTX - 1); lo, hi = torch.searchsorted(row, torch.tensor([at, at + len(x)])).tolist()
            x = x + torch.zeros(len(x), len(dirs)).index_put((row[lo:hi] - at, feature[lo:hi].long()), size[lo:hi]) @ dirs; x.numpy().astype(np.float32).tofile(f)
            if b % 6400 == 0: log(f"{b}/{len(ids)} sequences, peak {peak:.1f} GB")
    os.replace(path + ".part", path); assert os.path.getsize(path) == n * 512 * 4


def old_values():
    """Mean and planting scale of the old text, and the seed 4 directions."""
    x = torch.from_numpy(np.load(os.path.join(DATA, "acts.npy"))); mean = x.mean(0); scale = (x - mean).norm(dim=1).median().item(); return mean, scale, len(x)


def sae(): return torch.load(os.path.join(DATA, "sae_seed4_steps1600_singles100.pt"))


def make_items():
    old = json.load(open(os.path.join(OUT, "gate_a_items.json"))); x, dirs, coef, meta, s = load(4, 1600, 100); idx, val = encode(s, x); top = match(idx, val, coef, 4096).max(1).values; del x, coef, idx, val
    stats = torch.load(os.path.join(DATA, "scan_seed4.pt"), weights_only=False)["stats"]; used = {j for f in decide(stats) for j in f["latents"]}
    reject = [j for j, t in stats.items() if t["lam"] / t["lam2"] < 1.3 and top[j] < .1 and j not in used]
    new = gate_stream.Rows(ACTS); idx, val = gate_stream.encode_all(new, s); keep = gate_stream.Background(new, torch.ones(len(new), dtype=torch.bool)).keep; count = torch.bincount(idx[keep][val[keep] > 0].long(), minlength=4096).tolist()
    rnd = random.Random(1); controls, need = [], [min(count[j] for j in f) for f in old["flags"]]
    for n in need:
        near = sorted((j for j in reject if j not in controls), key=lambda j: (abs(math.log(max(count[j], 1) / max(n, 1))), j)); controls.append(rnd.choice(near[:5]))
    pairs, singles = old["planted"][:], old["singles"][:]; rnd.shuffle(pairs); draws = need * 2; rnd.shuffle(draws); docs = torch.from_numpy(np.load(DOCS)); first = halves(docs)
    r = dict(flags=old["flags"], flag_tokens=need, controls=[[j] for j in controls], control_tokens=[count[j] for j in controls], power=[[pairs[i % len(pairs)], n] for i, n in enumerate(need)],
             power_available=[min(count[j] for j in pairs[i % len(pairs)]) for i in range(len(need))], singles=[[l, n] for l, n in zip(singles, draws)],
             documents=len(docs.unique()), first_document=int(docs.min()), documents_first_half=len(docs[first].unique()), tokens=len(docs), tokens_first_half=int(first.sum()))
    json.dump(r, open(os.path.join(OUT, "more_text_items.json"), "w")); return r


def work(job):
    kind, i, lat, n = job; t = time.time()
    if kind in ("power", "singles"): r = power_check.draw(("matched", i + 1000 * (kind == "singles"), lat, n))
    else:
        r = gate_a.item((kind, i, lat))
        if kind == "flags":                                   # against the directions first reported; no mark depends on it
            D = gate_a.D; a, b = merge([split(D["x"][t] - D["full"].mean, D["full"]) for t in tokens(lat, D["idx"], D["val"], D["full"].keep)]); p, q = D["claim"][tuple(lat)]
            r["claim_degrees"] = min(max(degrees(a, p), degrees(b, q)), max(degrees(a, q), degrees(b, p)))
    return dict(r, kind=kind, i=i, tokens=n, seconds=round(time.time() - t, 1))


def run_items(jobs, log):
    """Runs what is not yet on disk. Every item has its own seed, so stopping and continuing gives the same verdicts as one go."""
    rows = {(r["kind"], r["i"]): r for r in map(json.loads, open(DONE))} if os.path.exists(DONE) else {}; left = [j for j in jobs if j[:2] not in rows]
    with mp.get_context("fork").Pool(os.cpu_count()) as pool, open(DONE, "a") as f:
        for k, r in enumerate(pool.imap(work, left)):
            rows[(r["kind"], r["i"])] = r; f.write(json.dumps(r) + "\n"); f.flush()
            if k % 20 == 19: log(f"{k + 1}/{len(left)} items, peak {peak:.1f} GB")
    return [rows[j[:2]] for j in jobs]


n_of = lambda rows, key: sum(bool(r.get(key)) for r in rows)
grouped = lambda rows: [dict(tokens=g, items=len(R), replicate=n_of(R, "replicates"), both=n_of(R, "both"), few_tokens=n_of(R, "few_tokens")) for g in GROUPS for R in [[r for r in rows if g[0] <= r["tokens"] < g[1]]]]


def run(log):
    it = json.load(open(os.path.join(OUT, "more_text_items.json"))); t0 = time.time(); torch.set_num_threads(2); D = gate_a.D = gate_stream.setup(ACTS, sae(), halves(torch.from_numpy(np.load(DOCS)))); torch.set_num_threads(1)
    D["claim"] = {tuple(f["latents"]): f["rays"] for f in decide(torch.load(os.path.join(DATA, "scan_seed4.pt"), weights_only=False)["stats"])}; log(f"ready, peak {peak:.1f} GB")
    rows = run_items([(k, i, tuple(l), n) for k in ("power", "singles") for i, (l, n) in enumerate(it[k])], log); P, S = ([r for r in rows if r["kind"] == k] for k in ("power", "singles"))
    v = dict(power=len(P), power_replicate=n_of(P, "replicates"), power_both=n_of(P, "both"), singles=len(S), singles_replicate=n_of(S, "replicates"), singles_both=n_of(S, "both"), power_groups=grouped(P))
    v["valid"] = v["power_both"] >= .8 * len(P) and v["singles_both"] <= .1 * len(S); json.dump(dict(**v, seconds=round(time.time() - t0), peak_gb=round(peak, 1), rows=rows), open(os.path.join(OUT, "more_text_validity.json"), "w"), indent=1); log(f"validity {v}")
    if not v["valid"]: sys.exit("Validity failed: the flags stay unopened.")
    rows = run_items([(k, i, tuple(l), n) for k, t in (("controls", "control_tokens"), ("flags", "flag_tokens")) for i, (l, n) in enumerate(zip(it[k], it[t]))], log); C, F = ([r for r in rows if r["kind"] == k] for k in ("controls", "flags"))
    old = {tuple(r["latents"]): r["replicates"] for r in json.load(open(os.path.join(OUT, "gate_a.json")))["rows"] if r["kind"] == "flags"}; a, b, c, e = n_of(F, "replicates"), n_of(F, "both"), n_of(C, "replicates"), n_of(C, "both"); f, m = len(F), len(C)
    checks = dict(replicate_60=a >= .6 * f, both_60=b >= .6 * f, replicate_gap_20=a / f - c / m >= .2, both_gap_20=b / f - e / m >= .2)
    r = dict(flags=f, flags_replicate=a, flags_both=b, controls=m, controls_replicate=c, controls_both=e, checks=checks, passed=all(checks.values()), flag_groups=grouped(F), control_groups=grouped(C),
             before_after={f"old {o} new {w}": sum(old[tuple(x["latents"])] == o and x["replicates"] == w for x in F) for o in (True, False) for w in (True, False)},
             within_15_of_claim=sum(x["claim_degrees"] <= 15 for x in F), one_latent=[n_of([x for x in F if len(x["latents"]) == 1], "both"), sum(len(x["latents"]) == 1 for x in F)],
             two_latents=[n_of([x for x in F if len(x["latents"]) == 2], "both"), sum(len(x["latents"]) == 2 for x in F)], seconds=round(time.time() - t0), peak_gb=round(peak, 1))
    json.dump(dict(**r, rows=rows), open(os.path.join(OUT, "more_text.json"), "w"), indent=1); log(json.dumps(r))


if __name__ == "__main__":
    step = argparse.ArgumentParser(); step.add_argument("step", choices=["collect", "items", "run"]); step = step.parse_args().step; t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True); threading.Thread(target=watch, daemon=True).start()
    if step == "collect":
        if os.path.exists(ACTS): sys.exit("already collected")
        mean, scale, n_old = old_values(); dirs, _ = firings(n_old, 512, 4, scale); _, fire = firings(SEQUENCES * (CTX - 1), 512, PLANT_SEED, scale); collect(ACTS, DOCS, FIRST_DOC, SEQUENCES, mean, dirs, fire, log)
    elif step == "items": r = make_items(); log({k: len(v) if isinstance(v, list) else v for k, v in r.items()})
    else: run(log)
    log(f"done, peak {peak:.1f} GB")
