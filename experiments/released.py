"""The blind scan on a released SAE (docs/Released-SAE-protocol.md). Steps, in this order; each result is committed before the next:
validity  planted features on fresh text. If it fails, nothing else may run.
scan      collect side A, scan it with the frozen rules, fix flags and controls.
gate      collect side B, run Gate A once."""
import argparse, io, json, math, multiprocessing as mp, os, random, sys, threading, time

import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import fit_rays
from gate_lib import agree, merge, split, two_groups
from gate_stream import Background, Rows
from scan_decide import decide
from scan_stats import DATA

DIR = os.environ.get("RELEASED_DIR", os.path.join(DATA, "released")); OUT = os.environ.get("RELEASED_OUT", os.path.join(DATA, "../results")); FILES = os.path.join(DATA, "released")
MODEL, MODEL_REV, K, CTX, N = "EleutherAI/pythia-70m", "a39f36b100fe", 16, 128, 3000               # N: tokens per latent on each side
FIRST_DOC, VALIDITY_SEQ, SIDE_SEQ = 1949, 10000, 50000                                            # documents 0 to 1,948 were the pilot's
CLOUDS, NEED, MIN_FLAGS, MAX_FLAGS, NEAR = 200, 190, 40, 150, 50; peak = 0.; t0 = time.time(); D = {}
at = lambda name: os.path.join(DIR, name)
log = lambda s: print(f"[{time.time() - t0:5.0f}s, peak {peak:.1f} GB] {s}", flush=True)


def watch():
    """Peak private memory of this script and its workers, in GB."""
    global peak
    while True:
        total = 0
        for p in filter(str.isdigit, os.listdir("/proc")):
            try:
                if b"released.py" in open(f"/proc/{p}/cmdline", "rb").read(): total += sum(int(l.split()[1]) for l in open(f"/proc/{p}/smaps_rollup") if l.startswith("Pss_Anon"))
            except OSError: pass
        peak = max(peak, total / 1e6); time.sleep(.5)


def save(name, r): json.dump(dict(r, seconds=round(time.time() - t0), peak_gb=round(peak, 1)), open(os.path.join(OUT, name), "w"), indent=1)


def sae():
    from safetensors.torch import load_file
    w = load_file(os.path.join(FILES, "el.safetensors")); return w["encoder.weight"], w["encoder.bias"], w["W_dec"], w["b_dec"]


def encode(w, x): v, j = torch.relu((x - w[3]) @ w[0].T + w[1]).topk(K); return j, v


def text(first, sequences):
    """Token blocks and their document numbers, reading whole documents in order from `first`."""
    import zstandard
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV); ids, doc = [], []
    with open(os.path.join(FILES, "pile_test.zst"), "rb") as f:
        for k, line in enumerate(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")):
            if k < first: continue
            t = tok(json.loads(line)["text"][:6000])["input_ids"] + [0]; ids += t; doc += [k] * len(t)
            if len(ids) >= sequences * CTX: break
    assert len(ids) >= sequences * CTX; n = sequences * CTX; return torch.tensor(ids[:n]).view(-1, CTX), np.array(doc[:n]).reshape(-1, CTX)


def activations(ids):
    from transformers import GPTNeoXForCausalLM
    lm = GPTNeoXForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, dtype=torch.float32).eval(); store = {}
    lm.gpt_neox.layers[3].register_forward_hook(lambda m, i, o: store.__setitem__("x", o[0] if isinstance(o, tuple) else o))
    for b in range(0, len(ids), 64): lm.gpt_neox(ids[b:b + 64]); yield b, store["x"][:, 1:].reshape(-1, 512).clone()


def collect(part, first, sequences, w, half=True):
    """Activations (half precision for sides A and B), active latents and strengths of one part of the text, written as it goes."""
    if os.path.exists(at(part + ".done")): return json.load(open(at(part + ".done")))
    ids, doc = text(first, sequences); np.save(at(part + "_ids.npy"), ids.numpy().astype(np.uint16)); np.save(at(part + "_docs.npy"), doc.astype(np.int32)); r = dict(part=part, first=int(doc.min()), last=int(doc.max()), documents=len(np.unique(doc)), tokens=sequences * (CTX - 1))
    with open(at(part + ".x"), "wb") as fx, open(at(part + ".i"), "wb") as fi, open(at(part + ".v"), "wb") as fv:
        for b, x in activations(ids):
            j, v = encode(w, x); x.numpy().astype(np.float16 if half else np.float32).tofile(fx); j.numpy().astype(np.uint16).tofile(fi); v.numpy().astype(np.float32).tofile(fv)
            if b % 6400 == 0: log(f"{part}: {b}/{sequences} blocks")
    json.dump(r, open(at(part + ".done"), "w")); log(f"collected {r}"); return r


def side(part, half=True):
    """One part, ready to use: rows on disk, background, and a pool of whitened real tokens for the one-group clouds."""
    x = Rows(at(part + ".x"), dtype=np.float16 if half else np.float32); bg = Background(x, torch.ones(len(x), dtype=torch.bool)); return dict(x=x, bg=bg, noise=pool_of(x, bg), i=np.memmap(at(part + ".i"), dtype=np.uint16, mode="r").reshape(-1, K), v=np.memmap(at(part + ".v"), dtype=np.float32, mode="r").reshape(-1, K))


def pool_of(x, bg): kept = bg.keep.nonzero()[:, 0]; g = torch.Generator().manual_seed(1); return (x[kept[torch.randperm(len(kept), generator=g)[:60000]].sort().values] - bg.mean) @ bg.whiten


def picks(s, wanted=None, block=2048):
    """For each latent (or each wanted one) with at least N kept tokens: N of them, at random with the latent's own seed. Also the count."""
    keep = s["bg"].keep.numpy(); counts = np.zeros(32768, dtype=np.int64); out = {}; want = np.ones(32768, dtype=bool) if wanted is None else np.isin(np.arange(32768), list(wanted)); step = 1 << 20
    for a in range(0, 32768, block):
        if not want[a:a + block].any(): continue
        R, L = [], []
        for c in range(0, len(keep), step):
            i = s["i"][c:c + step]; r, q = np.nonzero((i >= a) & (i < a + block) & (s["v"][c:c + step] > 0) & keep[c:c + step, None]); R.append((r + c).astype(np.int32)); L.append(i[r, q])
        R, L = np.concatenate(R), np.concatenate(L); order = np.argsort(L, kind="stable"); R, L = R[order], L[order]; edge = np.searchsorted(L, np.arange(a, a + block + 1))
        for j in range(a, a + block):
            r = R[edge[j - a]:edge[j - a + 1]]; counts[j] = len(r)
            if want[j] and len(r) >= N: out[j] = r[torch.randperm(len(r), generator=torch.Generator().manual_seed(j))[:N].sort().values.numpy()]
    return out, counts


def evidence(z, bg):
    """The scan's per-latent evidence (scan_stats.scan) for centred tokens z, with exact top directions."""
    m = z.mean(0); m = m / m.norm(); p = z @ m; res = (z - torch.outer(p, m)) @ bg.whiten; lam, u = torch.linalg.eigh(res.T @ res / len(z)); e = u[:, -1] @ bg.color; e = e - (e @ m) * m; e = e / e.norm()
    ok = p > .25 * p.median(); gain, t, share = fit_rays(p[ok], (z @ e)[ok], (bg.sample @ e).std().item())
    return dict(n=len(z), lam=lam[-1].item(), lam2=lam[-2].item(), gain=gain / int(ok.sum()), share=share, rays=torch.stack([(m + q * e) / (m + q * e).norm() for q in t]))


def scan_one(j): s = D["A"]; return j, evidence(s["x"][torch.from_numpy(D["pick"][j]).long()] - s["bg"].mean, s["bg"])


def scan_all(js):
    with mp.get_context("fork").Pool(os.cpu_count()) as pool: return dict(pool.imap(scan_one, js, chunksize=16))


def second_side(job):
    """Splits an item again on side B and compares with the directions from side A. A2 is run only if it can still matter."""
    kind, i, lat, claim = job; t = time.time(); s = D["B"]; r = dict(kind=kind, i=i, latents=list(lat), replicates=False, few_tokens=any(j not in D["pickB"] for j in lat))
    if not r["few_tokens"]:
        Z = [s["x"][torch.from_numpy(D["pickB"][j]).long()] - s["bg"].mean for j in lat]; a, b = tuple(torch.tensor(claim)), merge([split(z, s["bg"]) for z in Z]); near = max(min(a[0] @ b[0], a[1] @ b[1]), min(a[0] @ b[1], a[1] @ b[0])).item()
        r.update(replicates=agree(a, b), degrees=math.degrees(math.acos(max(-1., min(1., near)))), cos=[float(a[0] @ a[1]), float(b[0] @ b[1])])
        if r["replicates"]: ok, e, win, lose = two_groups(Z, s["bg"], torch.Generator().manual_seed(100000 * ["planted", "single", "control", "flag", "near"].index(kind) + i), CLOUDS, NEED, s["noise"]); r.update(two_groups=ok, evidence=e, clouds_beaten=win, clouds_not_beaten=lose)
    r["both"] = r["replicates"] and r.get("two_groups", False); r["item_seconds"] = round(time.time() - t, 1); return r


def run_items(jobs, done):
    """Runs what is not yet on disk. Every item has its own seed, so stopping and continuing gives the same rows."""
    rows = {(r["kind"], r["i"]): r for r in map(json.loads, open(done))} if os.path.exists(done) else {}; left = [j for j in jobs if j[:2] not in rows]
    with mp.get_context("fork").Pool(os.cpu_count()) as pool, open(done, "a") as f:
        for k, r in enumerate(pool.imap(second_side, left)):
            rows[(r["kind"], r["i"])] = r; f.write(json.dumps(r) + "\n"); f.flush()
            if k % 25 == 24: log(f"{k + 1}/{len(left)} items")
    return [rows[j[:2]] for j in jobs]


n_of = lambda rows, key: sum(bool(r.get(key)) for r in rows)


def plant_hosts(w, x, i, v, counts, seed, skip, need, tries=4000):
    """Rare live latents (10 to 100 firings per million) that fire on at least half of the tokens given their planted directions, at their own strengths."""
    n = len(x); rnd, g = random.Random(seed), torch.Generator().manual_seed(seed); rare = [j for j in np.nonzero((counts / n * 1e6 >= 10) & (counts / n * 1e6 < 100))[0].tolist() if j not in skip]; rnd.shuffle(rare)
    base = x[torch.randperm(n, generator=g)[:400]]; got = {c: [] for c in need}; order = [c for c in need for _ in range(need[c] // 24)]
    def fires(h, d, s): j, a = encode(w, base + s[torch.randint(len(s), (400,), generator=g)][:, None] * d); return ((j == h) & (a > 0)).any(1).float().mean().item()
    for q, h in enumerate(rare[:tries]):
        c = order[q % len(order)]
        if len(got[c]) >= need[c]: continue
        d = w[2][h] / w[2][h].norm(); z = torch.randn(512, generator=g); z -= z @ d * d; z /= z.norm(); th = 0 if c is None else math.acos(c) / 2; u, y = math.cos(th) * d + math.sin(th) * z, math.cos(th) * d - math.sin(th) * z
        s = torch.from_numpy(np.array(v[(i == h) & (v > 0)])); 
        if min(fires(h, u, s), fires(h, y, s)) >= .5: got[c].append(dict(h=h, c=c, u=u, v=y, s=s))
        if all(len(got[k]) >= need[k] for k in need): break
    assert all(len(got[k]) >= need[k] for k in need), "not enough hosts"; return [p for c in need for p in got[c]], g


def add_planted(w, x, plan, g, out, per_host=13500):
    """Writes the text again with every planted feature firing at random, half of the time along u and half along v."""
    n = len(x); fire = []
    for q, p in enumerate(plan): on = (torch.rand(n, generator=g) < per_host / n).nonzero()[:, 0]; left = torch.rand(len(on), generator=g) < .5; fire.append((on, 2 * q + (~left).long(), p["s"][torch.randint(len(p["s"]), (len(on),), generator=g)]))
    r, which, m = (torch.cat([f[k] for f in fire]) for k in range(3)); o = r.argsort(stable=True); r, which, m = r[o], which[o], m[o]; dirs = torch.stack([d for p in plan for d in (p["u"], p["v"])])
    with open(at(out + ".x"), "wb") as fx, open(at(out + ".i"), "wb") as fi, open(at(out + ".v"), "wb") as fv:
        for a in range(0, n, 8192):
            y = x[slice(a, a + 8192)]; lo, hi = torch.searchsorted(r, torch.tensor([a, a + len(y)])).tolist(); y = y + torch.zeros(len(y), len(dirs)).index_put((r[lo:hi] - a, which[lo:hi]), m[lo:hi], accumulate=True) @ dirs
            j, v = encode(w, y); y.numpy().astype(np.float16).tofile(fx); j.numpy().astype(np.uint16).tofile(fi); v.numpy().astype(np.float32).tofile(fv)


def two_sides(name, docs):
    """Splits one part by document into sides A and B, each with its own background."""
    x = Rows(at(name + ".x"), dtype=np.float16); i, v = (np.memmap(at(name + e), dtype=t, mode="r").reshape(-1, K) for e, t in ((".i", np.uint16), (".v", np.float32))); d = torch.from_numpy(docs.astype(np.int64)); ids = d.unique()
    first = torch.isin(d, ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(0))[:len(ids) // 2]]); out = []
    for m in (first, ~first): bg = Background(x, m); out.append(dict(x=x, bg=bg, noise=pool_of(x, bg), i=i, v=v))
    return out


def validity():
    w = sae(); part = collect("V", FIRST_DOC, VALIDITY_SEQ, w, half=False); x = Rows(at("V.x")); i, v = np.fromfile(at("V.i"), dtype=np.uint16).reshape(-1, K), np.fromfile(at("V.v"), dtype=np.float32).reshape(-1, K); counts = np.bincount(i[v > 0], minlength=32768)
    skip = set(json.load(open(os.path.join(OUT, "released_pilot_hosts.json")))); plan, g = plant_hosts(w, x, i, v, counts, 2, skip, {.5: 24, .8: 24, .9: 24, None: 48}); log("hosts chosen"); add_planted(w, x, plan, g, "P"); del i, v; log("planted")
    D["A"], D["B"] = two_sides("P", np.load(at("V_docs.npy"))[:, 1:].reshape(-1)); hosts = [p["h"] for p in plan]; D["pick"], _ = picks(D["A"], hosts); D["pickB"], _ = picks(D["B"], hosts); torch.set_num_threads(1); log("sides ready")
    stats = scan_all(list(D["pick"])); flagged = {j for f in decide(stats) for j in f["latents"]}
    jobs = [("single" if p["c"] is None else "planted", q, (p["h"],), stats[p["h"]]["rays"].tolist()) for q, p in enumerate(plan) if p["h"] in stats]; rows = run_items(jobs, at("validity.jsonl")); by = {r["i"]: r for r in rows}; full = []
    for q, p in enumerate(plan): r = by.get(q, dict(replicates=False, both=False, few_tokens=True)); full.append(dict(r, host=p["h"], similarity=p["c"], flagged=p["h"] in flagged))
    P, S = [r for r in full if r["similarity"]], [r for r in full if not r["similarity"]]
    r = dict(text=part, pairs=len(P), pairs_flagged=n_of(P, "flagged"), pairs_replicate=n_of(P, "replicates"), pairs_both=n_of(P, "both"), pairs_few_tokens=n_of(P, "few_tokens"), singles=len(S), singles_flagged=n_of(S, "flagged"), singles_replicate=n_of(S, "replicates"), singles_both=n_of(S, "both"),
             by_similarity={str(c): [n_of([p for p in P if p["similarity"] == c], k) for k in ("flagged", "both")] for c in (.5, .8, .9)})
    r["checks"] = dict(pairs_flagged_80=r["pairs_flagged"] >= .8 * len(P), pairs_both_80=r["pairs_both"] >= .8 * len(P), singles_flagged_5=r["singles_flagged"] <= .05 * len(S), singles_both_10=r["singles_both"] <= .1 * len(S)); r["valid"] = all(r["checks"].values())
    save("released_validity.json", dict(r, rows=full)); log(json.dumps(r)); return r["valid"]


def scan():
    assert json.load(open(os.path.join(OUT, "released_validity.json")))["valid"], "validity has not passed"; w = sae(); start = json.load(open(at("V.done")))["last"] + 1; part = collect("A", start, SIDE_SEQ, w); del w; D["A"] = side("A"); log("background ready")
    only = json.load(open(at("only.json"))) if os.path.exists(at("only.json")) else None                  # rehearsal on planted hosts
    D["pick"], counts = picks(D["A"], only); log(f"{len(D['pick'])} latents have {N} tokens"); torch.set_num_threads(1); stats = scan_all(sorted(D["pick"])); flags = decide(stats); log(f"{len(flags)} flags"); used = {j for f in flags for j in f["latents"]}; rnd = random.Random(3)
    ratio = {j: s["lam"] / s["lam2"] for j, s in stats.items()}; tested = sorted(rnd.sample(range(len(flags)), min(len(flags), MAX_FLAGS))); low = sorted(j for j in stats if ratio[j] < 1.3 and j not in used); near = sorted(j for j in stats if ratio[j] >= 1.3 and j not in used)
    item = lambda j: dict(latents=[j], rays=stats[j]["rays"].tolist(), lam=stats[j]["lam"], ratio=ratio[j])
    r = dict(text=part, scanned=len(stats), flags_found=len(flags), latents_flagged=len(used), linked=sum(len(f["latents"]) == 2 for f in flags), rejected=len(low), near_misses=len(near), enough=len(flags) >= MIN_FLAGS,
             flags=[dict(latents=[int(j) for j in flags[k]["latents"]], rays=[q.tolist() for q in flags[k]["rays"]], cos=flags[k]["cos"]) for k in tested], controls=[item(j) for j in rnd.sample(low, min(len(tested), len(low)))], near=[item(j) for j in rnd.sample(near, min(NEAR, len(near)))])
    save("released_flags.json", r); torch.save(dict(stats=stats, counts=counts), at("scan.pt")); log(str({k: v if not isinstance(v, list) else len(v) for k, v in r.items()})); return r["enough"]


def gate():
    F = json.load(open(os.path.join(OUT, "released_flags.json"))); assert F["enough"], "too few flags: this is a fail"; w = sae(); start = F["text"]["last"] + 1
    if not os.path.exists(at("only.json")) and os.path.exists(at("A.x")): os.remove(at("A.x"))                 # side A's activations are no longer needed
    part = collect("B", start, SIDE_SEQ, w); del w; D["B"] = side("B"); log("background ready"); jobs = [(k, i, tuple(f["latents"]), f["rays"]) for k, L in (("control", F["controls"]), ("flag", F["flags"]), ("near", F["near"])) for i, f in enumerate(L)]
    D["pickB"], _ = picks(D["B"], {j for q in jobs for j in q[2]}); torch.set_num_threads(1); log("items ready"); rows = run_items(jobs, at("gate.jsonl")); C, G, M = ([r for r in rows if r["kind"] == k] for k in ("control", "flag", "near")); f, c = len(G), len(C); a, b, d, e = n_of(G, "replicates"), n_of(G, "both"), n_of(C, "replicates"), n_of(C, "both")
    checks = dict(replicate_60=a >= .6 * f, both_60=b >= .6 * f, replicate_gap_20=a / f - d / c >= .2, both_gap_20=b / f - e / c >= .2); group = lambda R: dict(items=len(R), replicate=n_of(R, "replicates"), both=n_of(R, "both"))
    band = lambda r: "under 0.7" if r < .7 else "0.7 to 0.85" if r <= .85 else "over 0.85"
    r = dict(text=part, flags=f, flags_replicate=a, flags_both=b, flags_few_tokens=n_of(G, "few_tokens"), controls=c, controls_replicate=d, controls_both=e, controls_few_tokens=n_of(C, "few_tokens"), checks=checks, passed=all(checks.values()), near_misses=group(M),
             one_latent=group([r for r in G if len(r["latents"]) == 1]), two_latents=group([r for r in G if len(r["latents"]) == 2]), by_similarity={s: group([r for r, q in zip(G, F["flags"]) if band(q["cos"]) == s]) for s in ("under 0.7", "0.7 to 0.85", "over 0.85")})
    save("released_gate_a.json", dict(r, rows=rows)); log(json.dumps(r)); return r["passed"]


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["validity", "scan", "gate"]); a = a.parse_args(); torch.set_grad_enabled(False); torch.set_num_threads(2); os.makedirs(DIR, exist_ok=True); threading.Thread(target=watch, daemon=True).start()
    ok = dict(validity=validity, scan=scan, gate=gate)[a.step](); log("PASS" if ok else "FAIL"); sys.exit(0 if ok else 3)
