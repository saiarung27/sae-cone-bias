"""Stage 2 of the blind scan: turn per-latent evidence into flagged pairs. No truth is used.

A latent is a candidate if its tokens split into two rays along one dominant extra direction.
Two candidates that see the same plane and share a ray are linked. If they agree on both rays the
rays are averaged; otherwise each sees only part of the pair and the outermost rays are reported,
ignoring rays that hold under 8% of a latent's tokens.
Strong candidates are flagged alone; weaker ones only if linked."""
import math

import torch

# Chosen on seeds 2 and 3 (100 single features added), then frozen before seed 4.
RULES = dict(lam=3.4, gain=0.03, share_alone=0.03, share_linked=0.01, share_pool=0.08, agree_deg=12.0, cos=(0.30, 0.97),
             ratio_alone=2.3, ratio_linked=1.3, plane=0.35, shared_deg=20.0)


def decide(stats, rules=RULES):
    r = rules; js, rays = [], []
    for j, s in stats.items():
        c = float(s["rays"][0] @ s["rays"][1])
        if s["lam"] > r["lam"] and s["gain"] > r["gain"] and min(s["share"][:2]) >= r["share_linked"] and r["cos"][0] < c < r["cos"][1] and s["lam"] / s["lam2"] > r["ratio_linked"]:
            js.append(j); rays.append(s["rays"])
    if not js: return []
    k = len(js); g = torch.cat(rays); gram = (g @ g.T).view(k, 2, k, 2).permute(0, 2, 1, 3)       # k, k, 2, 2
    near = gram.reshape(k, k, 4).max(-1).values; near.fill_diagonal_(-1)
    link = [None] * k
    for a in range(k):
        best = None
        for b in (near[a] > math.cos(math.radians(r["shared_deg"]))).nonzero()[:, 0].tolist():
            flat = torch.linalg.svdvals(torch.cat([rays[a], rays[b]]))[2].item()                   # 0 if all four rays share a plane
            if flat < r["plane"] and (best is None or flat < best[1]): best = (b, flat)
        link[a] = best
    flags, used = [], set()
    for a in sorted(range(k), key=lambda i: link[i][1] if link[i] else 9):
        if a in used: continue
        if link[a] and link[a][0] not in used and link[link[a][0]] and link[link[a][0]][0] == a:   # mutual best link
            b = link[a][0]; m = rays[a] @ rays[b].T; tight = math.cos(math.radians(r["agree_deg"]))
            order = [0, 1] if m[0, 0] + m[1, 1] >= m[0, 1] + m[1, 0] else [1, 0]
            if min(m[0, order[0]], m[1, order[1]]) >= tight:
                avg = rays[a] + rays[b][order]; p, q = avg / avg.norm(dim=1, keepdim=True)
            else:
                keep = [t for i in (a, b) for t, w in zip(rays[i], stats[js[i]]["share"]) if w >= r["share_pool"]]   # ignore stray rays
                pool = torch.stack(keep); i = int((pool @ pool.T).argmin()); p, q = pool[i // len(keep)], pool[i % len(keep)]
            if r["cos"][0] < float(p @ q) < r["cos"][1]:                                          # otherwise each may still be flagged alone
                used |= {a, b}; flags.append(dict(latents=(js[a], js[b]), rays=(p, q), cos=float(p @ q)))
    for a in range(k):
        s = stats[js[a]]
        if a not in used and s["lam"] / s["lam2"] > r["ratio_alone"] and min(s["share"][:2]) >= r["share_alone"]:
            flags.append(dict(latents=(js[a],), rays=tuple(rays[a]), cos=float(rays[a][0] @ rays[a][1])))
    return flags


def score(flags, truth, scanned):
    """Protocol scoring (docs/Scan-protocol.md)."""
    dirs, meta, latent = truth["dirs"], truth["meta"], truth["latent"].tolist(); n = len(meta); lim = math.cos(math.radians(15)); found = {}; right = 0
    for f in flags:
        p, q = f["rays"]; hit = False
        for k, (c, _) in enumerate(meta):
            u, v = dirs[2 * k], dirs[2 * k + 1]
            if max(min(p @ u, q @ v), min(p @ v, q @ u)) >= lim and abs(f["cos"] - c) <= .1: found[k] = f["cos"]; hit = True
        right += hit
    flagged = {j for f in flags for j in f["latents"]}; cell = {}
    for k, (c, q) in enumerate(meta): cell.setdefault((q, c), [0, 0]); cell[(q, c)][1] += 1; cell[(q, c)][0] += k in found
    singles = latent[2 * n:]
    return dict(found=sum(v[0] for (q, c), v in cell.items() if .5 <= c <= .9), of=sum(v[1] for (q, c), v in cell.items() if .5 <= c <= .9),
                single_alarms=sum(j in flagged for j in singles), singles=len(singles), flags=len(flags), latents_flagged=len(flagged), scanned=scanned,
                precision=right / max(len(flags), 1), cells=cell)
