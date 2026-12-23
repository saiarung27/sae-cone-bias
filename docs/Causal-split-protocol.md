# Causal split test — protocol draft, pilot only, no claim

Gate B failed: splitting almost any latent gives two readable groups
(flags 67%, controls 57%, gap 10 vs 30 needed). Meaning judging cannot
validate a split. This branch tests a causal alternative.

## Prior art (searched Dec 23, 2026)
- Causal audit of recovered SAE features (ablation+steering, causally
  inert features): arXiv:2607.12166. Tests recovered atoms, not
  post-hoc split directions vs controls.
- Feature clamping/steering generally: Templeton et al. 2024.
- Feature splitting across dictionary sizes: descriptive, Chanin et al.
- Single-token feature causal necessity: arXiv:2607.20596.
Gap: no published test steering the two post-hoc split directions of
one finished-SAE latent separately, against matched control splits,
measuring differential next-token effect. That is this protocol.

## Design (full run, marks fixed before running)
Items: 150 Gate A flags + 150 controls, rays frozen in
results/released_flags.json. Model EleutherAI/pythia-70m layer 3.
For each item, on 200 held-out prompts: add alpha * ray1, alpha * ray2,
alpha * original decoder direction, alpha * random direction
(alpha = median natural activation), at last position.
Score per item: KL(next-token || steered ray1) vs KL(ray2) divergence
between the two steered distributions, minus same for random pair.
Pass: median flag score exceeds controls by >= 0.05 nats AND
flag win rate >= 60% with binomial p < 0.01.
Kill: either mark missed closes causal-split claim; no retest.
Known-concept check if cheap: repeat on latents whose top tokens are
digits/colors; split sides should steer toward disjoint token sets.

## Pilot (this branch)
Full steering needs Pythia-70m weights; HF anonymous download quota
blocked this VM (403, Dec 23 2026), torch unavailable. Geometry pilot
only (experiments/causal_pilot.py, results/causal_pilot.json):
150 flags vs 150 controls, median ray cosine 0.656 vs 0.635,
AUC flag-more-separated 0.468. Flags are NOT more separated than
controls, so a causal effect, if any, is not explained by wider splits.
Runtime 0.37s, peak 54 MB, $0.
Verdict: protocol feasible where weights are cached (Claude env);
geometric signal weak, causal run is a genuine test, not a formality.
