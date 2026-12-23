"""Draws the four figures of the paper from the committed files in results/. Needs numpy, pandas and matplotlib.
python paper/make_figures.py"""
import json, math, os

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.patches import Polygon

HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "../results"); OUT = os.path.join(HERE, "figures")
load = lambda f: json.load(open(os.path.join(RES, f)))
BLUE, ORANGE, GREY, DARK = "#1F5FA8", "#C4570E", "#7A7A7A", "#222222"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .03, "axes.linewidth": .7})
letter = lambda ax, s, x=-.16, y=1.04: ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return 100 * p, 100 * max(0, c - h), 100 * min(1, c + h)


def final_pairs(): return pd.DataFrame([dict(q, seed=s) for s in (5, 6) for q in load(f"compare_final_seed{s}.json")["pairs"]])


def problem(P):
    """Why two perpendicular atoms fit, and what a trained SAE and the correction report on planted pairs."""
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.45), gridspec_kw=dict(width_ratios=[.95, 1.15, 1.15], wspace=.4)); a = ax[0]
    ray = lambda deg, r=1.: np.array([r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg))]); lo, hi = 38, 75; rng = np.random.default_rng(3)
    a.add_patch(Polygon([[0, 0], ray(lo, 1.02), ray((lo + hi) / 2, 1.07), ray(hi, 1.02)], color=BLUE, alpha=.13, lw=0)); s = rng.uniform(.25, .95, (26, 1)); t = np.where(rng.random(26) < .4, lo, np.where(rng.random(26) < .6, hi, rng.uniform(lo, hi, 26)))
    pts = np.array([ray(q, r[0]) for q, r in zip(t, s)]); a.plot(pts[:, 0], pts[:, 1], "o", ms=2.2, color=BLUE, alpha=.65, mew=0)
    for deg, c, w, name, dx, dy in ((lo, BLUE, 1.6, "u", .05, -.02), (hi, BLUE, 1.6, "v", -.1, .06), (hi - 90, ORANGE, 1.4, r"$d_1$", .04, -.02)):
        a.annotate("", ray(deg, 1.1), (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=w, ls="-" if c == BLUE else (0, (4, 2)), shrinkA=0, shrinkB=0)); q = ray(deg, 1.16); a.text(q[0] + dx, q[1] + dy, name, color=c, ha="center", va="center", fontsize=8, fontstyle="italic" if len(name) == 1 else "normal")
    q = ray(hi, 1.16); a.text(q[0] + .19, q[1] + .06, r"and $d_2$", color=ORANGE, ha="center", va="center", fontsize=8)
    a.set(xlim=(-.1, 1.38), ylim=(-.45, 1.4), aspect="equal"); a.axis("off"); a.text(.5, 1.04, "Two answers, one fit", transform=a.transAxes, ha="center", va="bottom", fontsize=8); letter(a, "a", -.14)
    for a, q, name in ((ax[1], 0., "Pair fires together by chance"), (ax[2], .5, "Pair fires together half the time")):
        xs = [0, .5, .8, .9, .95, .99]; pos = np.arange(6)
        for k, c in enumerate(xs): a.plot([k - .42, k + .42], [c, c], color=DARK, lw=1.1, solid_capstyle="butt", zorder=1, label="true similarity" if k == 0 else None)
        for m, col, mk, off, lab in (("raw", ORANGE, "v", -.18, "trained SAE"), ("ours", BLUE, "o", .18, "cone correction")):
            for k, c in enumerate(xs):
                d = P[(P.method == m) & (P.cofire == q) & (P.true == c) & P.cos.notna() & ~((m == "raw") & P.merged)]; n = len(d); jit = np.linspace(-.13, .13, n) if n > 1 else np.zeros(n)
                a.plot(k + off + jit, np.sort(d.cos.values), mk, ms=2.8, mfc=col if m == "ours" else "none", mec=col, mew=.6, alpha=.85, zorder=3, label=lab if k == 0 else None)
            none = [16 - len(P[(P.method == m) & (P.cofire == q) & (P.true == c) & P.cos.notna() & ~((m == "raw") & P.merged)]) for c in xs]
            for k, z in enumerate(none):
                if z: a.text(k + off, 1.09 if m == "ours" else 1.2, str(z), color=col, ha="center", va="center", fontsize=7)
        a.set(xticks=pos, xticklabels=["0", ".5", ".8", ".9", ".95", ".99"], xlabel="True similarity of the pair", ylim=(-.42, 1.27), xlim=(-.6, 5.6)); a.set_title(name); a.set_yticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
    ax[1].set_ylabel("Reported similarity", labelpad=1); letter(ax[1], "b", -.24); letter(ax[2], "c", -.13); h, l = ax[1].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncols=3, bbox_to_anchor=(.66, -.13), columnspacing=1.6, handletextpad=.4); return fig


def methods(P):
    """Correct pairs out of 16 in every cell, for every method."""
    order = ["ours", "two-group clustering", "average", "average, partner off", "fine-tuned", "fine-tuned, exact", "raw"]; names = ["Cone correction", "Two-group clustering", "Token average", "Average, partner off", "Fine-tuning, published", "Fine-tuning, exact", "Trained SAE"]
    cells = [(q, c) for q in (0., .5) for c in (0, .5, .8, .9, .95)]; fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.35), sharey=True, gridspec_kw=dict(wspace=.06))
    for a, key, title, s in ((ax[0], "similarity_ok", "Similarity within 0.1", "a"), (ax[1], "direction_ok", "Both directions within 10°", "b")):
        M = np.array([[P[(P.method == m) & (P.cofire == q) & (P.true == c)][key].sum() for q, c in cells] for m in order], dtype=float); xs = [k + (.35 if k >= 5 else 0) for k in range(10)]
        for i in range(len(order)):
            for k, x in enumerate(xs): v = M[i, k]; a.add_patch(plt.Rectangle((x - .5, i - .5), 1, 1, fc=plt.cm.Blues(.04 + .8 * v / 16), ec="white", lw=.8)); a.text(x, i, int(v), ha="center", va="center", fontsize=7, color="white" if v >= 11 else DARK)
        a.set(xlim=(-.55, 9.9), ylim=(6.55, -.55), xticks=xs, xticklabels=["0", ".5", ".8", ".9", ".95"] * 2, yticks=range(7), yticklabels=names); a.tick_params(length=0); [sp.set_visible(False) for sp in a.spines.values()]
        for x, t in ((2, "together by chance"), (7.35, "together half the time")): a.text(x, 7.72, t, ha="center", va="center", fontsize=7)
        a.set_title(title, pad=5); letter(a, s, -.02 if s == "b" else -.02, 1.09); a.set_xlabel("True similarity, by how often the pair fires", labelpad=20)
    return fig


def real():
    """Share of items that pass, on the model's own latents and on planted features, for the four tests."""
    A, V, C, M, MV, G, GV, B = (load(f) for f in ("gate_a.json", "gate_a_validity.json", "power_check.json", "more_text.json", "more_text_validity.json", "released_gate_a.json", "released_validity.json", "released_gate_b.json"))
    tests = [("Test 1\nsmall SAE", (C["all_both"], 74), (A["flags_both"], 74), (A["controls_both"], 74), (V["singles_both"], 100), 60), ("Test 2\nfive times the text", (MV["power_both"], 74), (M["flags_both"], 74), (M["controls_both"], 74), (MV["singles_both"], 100), 60),
             ("Test 3\nreleased SAE", (GV["pairs_both"], 72), (G["flags_both"], 150), (G["controls_both"], 150), (GV["singles_both"], 48), 60), ("Test 4\ntwo judges", None, (B["both_judges"]["flag"], 60), (B["both_judges"]["control"], 60), (B["both_judges"]["halves"], 20), 50)]
    kinds = [("Planted pairs, at the flags' token counts", GREY, "^", -.33), ("Flagged latents", BLUE, "o", -.1), ("Matched latents the scan rejected", ORANGE, "s", .12), ("Planted single features (test 4: random halves)", DARK, "x", .35)]; fig, a = plt.subplots(figsize=(6.5, 2.7))
    for t, row in enumerate(tests):
        a.plot([t - .45, t + .45], [row[5]] * 2, color=DARK, lw=.9, ls=(0, (4, 2)), zorder=1, label="Mark set for the flags" if t == 0 else None)
        for (name, col, mk, off), v in zip(kinds, row[1:5]):
            if v is None: continue
            p, lo, hi = wilson(*v); a.errorbar(t + off, p, yerr=[[p - lo], [hi - p]], fmt=mk, color=col, ms=5, mfc=col if mk in "o^" else "white" if mk == "s" else col, mew=1.2, lw=1.1, capsize=2, zorder=3, label=name if t == 0 else None)
            up = mk in "ox" or (mk == "s" and t < 2); a.text(t + off, hi + 2 if up else lo - 2, f"{v[0]}/{v[1]}", fontsize=7, color=DARK, ha="center", va="bottom" if up else "top")
    a.set(xticks=range(4), xticklabels=[t[0] for t in tests], ylabel="Items that pass (%)", ylim=(-3, 108), xlim=(-.55, 3.55), yticks=range(0, 101, 20)); h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncols=2, bbox_to_anchor=(.52, -.24), columnspacing=2); return fig


def text_needed():
    """How much text a split needs before it repeats, and what more text does to flags and controls."""
    C, M, MV = load("power_check.json"), load("more_text.json"), load("more_text_validity.json"); fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.4), gridspec_kw=dict(wspace=.3, width_ratios=[1, 1.35]))
    n = [r["tokens"] for r in C["curve"]]; w = np.array([wilson(r["replicate"], r["of"]) for r in C["curve"]]); a.errorbar(n, w[:, 0], yerr=[w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]], fmt="^-", color="#555555", ms=4.5, lw=1.1, capsize=2); mid = float(np.median([r["tokens"] for r in C["rows"] if r["what"] == "matched"])); a.axvline(mid, color=BLUE, lw=.9, ls=(0, (4, 2))); a.text(mid * .95, 88, "median flag\nin test 1", ha="right", va="center", fontsize=7, color=BLUE)
    a.set(xscale="log", xticks=[300, 600, 1200, 2200, 3500], xticklabels=["300", "600", "1.2k", "2.2k", "3.5k"], xlabel="Tokens per latent", ylabel="Planted pairs that replicate (%)", ylim=(-4, 104), xlim=(270, 4000)); a.minorticks_off(); letter(a, "a", -.22)
    for rows, col, mk, off, name in ((MV["power_groups"], "#555555", "^", -.2, "Planted pairs"), (M["flag_groups"], BLUE, "o", 0, "Flagged latents"), (M["control_groups"], ORANGE, "s", .2, "Rejected latents")):
        w = np.array([wilson(r["both"], r["items"]) for r in rows]); b.errorbar(np.arange(4) + off, w[:, 0], yerr=[w[:, 0] - w[:, 1], w[:, 2] - w[:, 0]], fmt=mk, color=col, ms=4.5, mfc="white" if mk == "s" else col, mew=1.1, lw=1.1, capsize=2, label=name)
    b.set(xticks=range(4), xticklabels=[f"{t}\n(n = {r['items']})" for t, r in zip(("under 3k", "3k to 6k", "6k to 17.5k", "over 17.5k"), M["flag_groups"])], xlabel="Tokens per latent, test 2", ylabel="Items that pass (%)", ylim=(-4, 104)); letter(b, "b", -.15); fig.legend(*b.get_legend_handles_labels(), loc="lower center", ncols=3, bbox_to_anchor=(.66, -.25)); return fig


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); P = final_pairs()
    for name, fig in (("problem", problem(P)), ("methods", methods(P)), ("real", real()), ("text", text_needed())): fig.savefig(os.path.join(OUT, name + ".pdf")); plt.close(fig)
