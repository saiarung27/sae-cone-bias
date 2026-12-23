"""Cone correction against decoder fine-tuning, two-group clustering and averages, on planted pairs. Protocol: docs/Fine-tuning-protocol.md
design --seed S   every setting of the rival methods, to pick one (seeds 2 and 3 only)
final  --seed S   the frozen settings (seeds 5 and 6, once each)
verdict           counts and pass marks over both final seeds"""
import argparse, json, math, os, sys, threading, time

import torch
import torch.nn.functional as Fn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conebias import ConeTightener, degrees, encode, match
from scan_stats import load

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("COMPARE_OUT", os.path.join(HERE, "../results"))
STEPS, BATCH, SINGLES, K, FINAL = 1600, 2048, 100, 32, (5, 6)
SETTINGS = json.load(open(os.path.join(HERE, "compare_settings.json"))) if os.path.exists(os.path.join(HERE, "compare_settings.json")) else {}
unit = lambda t: t / t.norm(dim=-1, keepdim=True).clamp(min=1e-12); t0 = time.time(); now = [0.]; cost = {}
log = lambda s: print(f"[{time.time() - t0:5.0f}s, {now[0]:.1f} GB] {s}", flush=True)
rss = lambda: next(int(l.split()[1]) for l in open("/proc/self/status") if l.startswith("RssAnon")) / 1e6


def watch():
    while True: now[0] = max(now[0], rss()); time.sleep(.2)


def timed(name, f):
    """Run f; record wall time, CPU time and the peak memory of the whole process while it runs."""
    before, now[0] = now[0], rss(); w, c = time.time(), time.process_time(); r = f()
    cost[name] = dict(seconds=round(time.time() - w, 1), cpu_seconds=round(time.process_time() - c, 1), peak_gb=round(max(now[0], rss()), 2)); now[0] = max(now[0], before); log(f"{name} {cost[name]}"); return r


# ---- rivals. Each gives decoder atoms or a pair of directions; none sees the truth.
def finetune(x, idx, val, rows, sae, lr, seed):
    """Wright & Sharkey 2024, 'Decoder' variant: encoder frozen; a scale per latent, decoder and bias trained on reconstruction alone."""
    s, W, b = (torch.nn.Parameter(t) for t in (torch.ones(len(sae["dec"])), sae["dec"].clone(), sae["bd"].clone())); opt = torch.optim.Adam([s, W, b], lr=lr); g = torch.Generator().manual_seed(seed)
    for t in range(STEPS):
        for q in opt.param_groups: q["lr"] = lr * min(1, (t + 1) / 100) * min(1, (STEPS - t) / (.2 * STEPS))
        i = rows[torch.randint(0, len(rows), (BATCH,), generator=g)]; j = idx[i]; r = x[i] / sae["scale"] - Fn.embedding_bag(j, W, per_sample_weights=val[i] * s[j], mode="sum") - b
        opt.zero_grad(); (r ** 2).mean().backward(); opt.step()
    return (s[:, None] * W).detach(), b.detach()


def exact(x, idx, val, rows, sae, chunk=4096):
    """The decoder and bias that minimise the same loss, by least squares. A tiny pull towards the trained decoder settles latents that never fire."""
    n = len(sae["dec"]) + 1; G, R = torch.zeros(n * n, dtype=torch.float64), torch.zeros(n, x.shape[1], dtype=torch.float64)
    for c in range(0, len(rows), chunk):
        t = rows[c:c + chunk]; i = torch.cat([idx[t], torch.full((len(t), 1), n - 1)], 1); v = torch.cat([val[t], torch.ones(len(t), 1)], 1).double(); y = (x[t] / sae["scale"]).double()
        G += torch.bincount((i[:, :, None] * n + i[:, None, :]).reshape(-1), weights=(v[:, :, None] * v[:, None, :]).reshape(-1), minlength=n * n)
        R.index_add_(0, i.reshape(-1), (v[:, :, None] * y[:, None]).reshape(-1, y.shape[1]))
    G = G.view(n, n); pull = 1e-6 * G.diagonal()[:-1].mean(); old = torch.cat([sae["dec"], sae["bd"][None]]).double()
    A = G + torch.diag(torch.full((n,), pull)); W = torch.cholesky_solve(R + pull * old, torch.linalg.cholesky(A)); return W[:-1].float(), W[-1].float()


def cluster(z, fix, k, white, seed, starts=8, iters=40):
    """Cluster a pair's tokens by direction into k groups; the group means are the directions (the outermost two if k is 3)."""
    p = unit(z @ fix.whiten if white else z); g = torch.Generator().manual_seed(seed); best = None
    for _ in range(starts):
        c = p[torch.randint(len(p), (1,), generator=g)]
        while len(c) < k: far = (1 - (p @ c.T).max(1).values).clamp(min=0); c = torch.cat([c, p[torch.multinomial(far + 1e-9, 1, generator=g)]])
        for _ in range(iters):
            a = (p @ c.T).argmax(1); new = unit(torch.stack([p[a == q].sum(0) if (a == q).any() else c[q] for q in range(k)]))
            if torch.allclose(new, c, atol=1e-6): break
            c = new
        s = p @ c.T; fit = s.max(1).values.sum().item()
        if best is None or fit > best[0]: best = (fit, s.argmax(1))
    m = [unit(z[best[1] == q].mean(0)) for q in range(k) if int((best[1] == q).sum()) >= 20]
    if len(m) < 2: return None
    m = torch.stack(m); i = int((m @ m.T).argmin()); return m[i // len(m)], m[i % len(m)]


# ---- reconstruction on held-out tokens
def refit(y, idx, val, W, extra, ext_id, chunk=2048, sweeps=60):
    """Nonnegative strengths refitted on each token's active latents (plus the second direction of a merged latent). Returns squared errors."""
    out, Z = [], torch.cat([extra, torch.zeros(1, W.shape[1])]) if len(extra) else torch.zeros(1, W.shape[1])
    for c in range(0, len(y), chunk):
        i, v, t = idx[c:c + chunk], val[c:c + chunk], y[c:c + chunk]; e = torch.where(v > 0, ext_id[i], torch.full_like(i, len(Z) - 1)).sort(1).values[:, :4]
        A = torch.cat([W[i] * (v > 0)[:, :, None], Z[e]], 1); G = A @ A.transpose(1, 2); h = (A @ t[:, :, None])[:, :, 0]; a = torch.cat([v, torch.zeros(len(v), 4)], 1); d = G.diagonal(dim1=1, dim2=2)
        for _ in range(sweeps):
            for q in range(a.shape[1]): a[:, q] = torch.where(d[:, q] > 1e-9, (a[:, q] + (h[:, q] - (G[:, q] * a).sum(1)) / d[:, q].clamp(min=1e-9)).clamp(min=0), torch.zeros(()))
        out.append(((t - (a[:, :, None] * A).sum(1)) ** 2).sum(1))
    return torch.cat(out)


def reconstruction(y, idx, val, b, W, W2, extra, ext_id, hit, base):
    kept = torch.cat([((y[c:c + 8192] - b - Fn.embedding_bag(idx[c:c + 8192], W, per_sample_weights=val[c:c + 8192], mode="sum")) ** 2).sum(1) for c in range(0, len(y), 8192)]); new = refit(y - b, idx, val, W2, extra, ext_id)
    return {k: dict(all=float(e.sum() / base.sum()), pair_fires=float(e[hit].sum() / base[hit].sum())) for k, e in (("strengths_kept", kept), ("strengths_refitted", new))}


def with_pairs(sae, best, pairs):
    """The trained decoder with each pair's two latents given the reported directions. A merged latent gets its second direction as an extra atom."""
    W, W2, extra, ext = sae["dec"].clone(), sae["dec"].clone(), [], torch.full((len(sae["dec"]),), 10 ** 6)
    for k, p in enumerate(pairs):
        if p is None: continue
        la, lb = best[2 * k], best[2 * k + 1]; p, q = p
        if la == lb: ext[la] = len(extra); extra.append(q); W2[la] = p; continue
        if sae["dec"][la] @ q + sae["dec"][lb] @ p > sae["dec"][la] @ p + sae["dec"][lb] @ q: p, q = q, p
        W[la] = W2[la] = p; W[lb] = W2[lb] = q
    extra = torch.stack(extra) if extra else torch.zeros(0, W.shape[1]); return W, W2, extra, ext.clamp(max=len(extra))


def run(seed, design):
    x, dirs, coef, meta, sae = timed("data and SAE", lambda: load(seed, STEPS, SINGLES, log)); n = int(.9 * len(x)); idx, val = encode(sae, x); best = match(idx[:n], val[:n], coef[:, :n], len(sae["dec"])).argmax(0).tolist()
    P = len(meta); same = [best[2 * k] == best[2 * k + 1] for k in range(P)]; tr, ti, tv = x[:n], idx[:n], val[:n]; fix = timed("background", lambda: ConeTightener(tr, ti, tv)); kn = fix.keep.nonzero()[:, 0]
    atoms = lambda W: [None if same[k] else (unit(W[best[2 * k]]), unit(W[best[2 * k + 1]])) for k in range(P)]; res, dec = {}, {}
    used = sorted(set(best)); on = {j: ((ti == j) & (tv > 0)).any(1) & fix.keep for j in used}; avg = lambda m: unit(tr[m].mean(0) - fix.mean)
    def solo(j, o): m = on[j] & ~on[o]; return avg(m if int(m.sum()) >= 100 else on[j])
    def ours(): info = {j: fix.latent(j) for j in used}; return info, [fix.pair(info[best[2 * k]], info[best[2 * k + 1]], same[k]) for k in range(P)]
    info, res["ours"] = timed("ours", ours); res["raw"] = atoms(sae["dec"])
    res["average"] = timed("average", lambda: [None if same[k] else (avg(on[best[2 * k]]), avg(on[best[2 * k + 1]])) for k in range(P)]); res["average, partner off"] = timed("average, partner off", lambda: [None if same[k] else (solo(best[2 * k], best[2 * k + 1]), solo(best[2 * k + 1], best[2 * k])) for k in range(P)])
    grid = dict(tune=[(lr, drop) for lr in (1e-4, 3e-4, 1e-3) for drop in (False, True)], exact=[False, True], cluster=[(k, w) for k in (2, 3) for w in (False, True)]) if design else dict(tune=[tuple(SETTINGS["tune"])], exact=[SETTINGS["exact"]], cluster=[tuple(SETTINGS["cluster"])])
    tag = (lambda name, s: f"{name} {s}") if design else (lambda name, s: name); rows = lambda drop: (tr, ti, tv, kn if drop else torch.arange(n))
    for s in grid["tune"]: q = tag("fine-tuned", s); dec[q] = timed(q, lambda: finetune(*rows(s[1]), sae, s[0], seed)); res[q] = atoms(dec[q][0])
    for s in grid["exact"]: q = tag("fine-tuned, exact", s); dec[q] = timed(q, lambda: exact(*rows(s), sae)); res[q] = atoms(dec[q][0])
    for s in grid["cluster"]: q = tag("two-group clustering", s); res[q] = timed(q, lambda: [cluster(tr[on[best[2 * k]] | on[best[2 * k + 1]]] - fix.mean, fix, *s, seed=1000 * seed + k) for k in range(P)])
    out = []                                                                                # the truth is used from here on, for scoring only
    for name, L in res.items():
        for k, (c, q) in enumerate(meta):
            u, v = dirs[2 * k], dirs[2 * k + 1]; r = dict(method=name, pair=k, true=c, cofire=q, merged=same[k], cos=None, err=None)
            if L[k]: a, b = L[k]; r.update(cos=float(a @ b), err=min(max(degrees(a, u), degrees(b, v)), max(degrees(a, v), degrees(b, u))))
            r["similarity_ok"] = r["cos"] is not None and abs(r["cos"] - c) <= .1; r["direction_ok"] = r["err"] is not None and r["err"] <= 10; out.append(r)
    split = [bool(info[best[2 * P + j]] and info[best[2 * P + j]]["split"]) for j in range(SINGLES)]; few = sum(info[best[2 * P + j]] is None for j in range(SINGLES)); rec = {}
    if not design or os.environ.get("COMPARE_RECON"):
        T = slice(n, len(x)); hit = (coef[:2 * P, T] > 0).any(0); yT = x[T] / sae["scale"]; base = ((yT - tr.mean(0) / sae["scale"]) ** 2).sum(1); none = (torch.zeros(0, x.shape[1]), torch.zeros(len(sae["dec"]), dtype=torch.long))
        for name, L in res.items(): b = dec[name][1] if name in dec else sae["bd"]; W = (dec[name][0], dec[name][0], *none) if name in dec else (sae["dec"], sae["dec"], *none) if name == "raw" else with_pairs(sae, best, L); rec[name] = timed("reconstruction, " + name, lambda: reconstruction(yT, idx[T], val[T], b, *W, hit, base)); log(rec[name])
    r = dict(seed=seed, pairs=out, singles=SINGLES, singles_split=sum(split), singles_too_few_tokens=few, reconstruction=rec, cost=cost, seconds=round(time.time() - t0), peak_gb=round(now[0], 2), threads=torch.get_num_threads())
    json.dump(r, open(os.path.join(OUT, f"compare_{'design' if design else 'final'}_seed{seed}.json"), "w"), indent=1); return r


def tally(runs, keep=lambda r: r["true"] <= .9):
    t = {}
    for R in runs:
        for r in R["pairs"]:
            if keep(r): a = t.setdefault(r["method"], dict(of=0, similarity=0, direction=0)); a["of"] += 1; a["similarity"] += r["similarity_ok"]; a["direction"] += r["direction_ok"]
    return t


def verdict(runs):
    full = tally(runs); sep = tally(runs, lambda r: r["true"] <= .9 and not r["merged"]); each = [tally([R]) for R in runs]; split, singles = sum(R["singles_split"] for R in runs), sum(R["singles"] for R in runs)
    def lead(t, s): return 100 * (t["ours"][s] - max(v[s] for k, v in t.items() if k != "ours")) / t["ours"]["of"]
    e = 1e-9; marks = {}
    for s in ("similarity", "direction"): marks |= {f"ours, {s}, 103 of 128": full["ours"][s] >= 103, f"lead, {s}, 20 points": lead(full, s) >= 20 - e, f"lead without merged pairs, {s}, 20 points": lead(sep, s) >= 20 - e, f"lead on each seed, {s}, 10 points": all(lead(t, s) >= 10 - e for t in each)}
    marks["false splits, at most 40 of 200"] = split <= 40; assert full["ours"]["of"] == 128 and singles == 200
    return dict(counts=full, without_merged=sep, each_seed=each, leads={s: dict(all=lead(full, s), without_merged=lead(sep, s), each_seed=[lead(t, s) for t in each]) for s in ("similarity", "direction")}, false_splits=[split, singles], marks=marks, passed=all(marks.values()))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("step", choices=["design", "final", "verdict"]); a.add_argument("--seed", type=int); a = a.parse_args(); torch.set_num_threads(os.cpu_count() or 1); threading.Thread(target=watch, daemon=True).start()
    if a.step == "verdict": r = verdict([json.load(open(os.path.join(OUT, f"compare_final_seed{s}.json"))) for s in FINAL]); json.dump(r, open(os.path.join(OUT, "compare_verdict.json"), "w"), indent=1); print(json.dumps(r, indent=1))
    else:
        assert (a.seed in (2, 3)) == (a.step == "design") and (a.step == "design" or (a.seed in FINAL and SETTINGS)), "design uses seeds 2 and 3; final uses 5 and 6 with frozen settings"
        r = run(a.seed, a.step == "design"); [log(f"{k}: {v}") for k, v in tally([r]).items()]; log(f"singles split {r['singles_split']} of {SINGLES}, too few tokens {r['singles_too_few_tokens']}")
