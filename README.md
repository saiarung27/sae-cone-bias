# SAE cone bias

Sparse autoencoders (SAEs) report feature directions with the wrong angles: similar features come out too far apart, or merged into one. This repo explains why, with Lean proofs, and tests a correction that needs no GPU and no retraining.

**Status: work in progress, private.** The correction is tested on *planted* features inside real activations of a small language model. It is not yet tested on a model's own features.

**Blind scan (final test, run once):** scanning all 4,096 latents without being told where to look, it found 44 of 48 planted pairs with true similarity 0.5 to 0.9, and flagged none of 100 single features. It found none at 0.95 or above. 74 more flags fall on the model's own features, where the truth is unknown.

**Guided result:** with the method frozen in advance, the reported similarity was within 0.1 of the truth for 123 of 128 pairs after correction, against 37 of 128 before (true similarity 0 to 0.9). It fails for near-twins at 0.99, and at 0.95 when they often fire together. Details and open problems: [docs/Results.md](docs/Results.md).

## Why it happens (proved)

Two features `u`, `v` are unit vectors with similarity `c = ⟪u,v⟫ ≥ 0` and fire with positive strength. No noise. All statements are in [ConeBias.lean](ConeBias.lean).

| Theorem | In words |
| --- | --- |
| `relu_orthogonal_perfect` | A ReLU autoencoder with two *perpendicular* atoms rebuilds the data exactly, so reconstruction cannot reveal the angle. |
| `reported_le_true` | Any two atoms that rebuild both features look at most as similar as they truly are. The error has one direction. |
| `merge_error_ge`, `merge_error_attained` | Sharing one atom costs exactly `1 - c` in total squared error, so near-twins get merged. |
| `l1_true_le`, `l1_strict` | With two atoms, the true pair has the smallest total activation, and strictly beats a rival that needs both atoms for one feature. |
| `composite_cheaper` | With a spare atom, "both on" is cheaper as one composite atom, so a sparsity penalty alone is not a cure. |
| `tight_cone_recovers` | If the reported cone is no wider than the data, the atoms *are* the true features. This is what the correction aims for. |

The geometry of nested cones is classical (Donoho and Stodden, 2003, on nonnegative matrix factorization). The use for SAE angles is what is new here, as far as our search found.

## The correction

For each learned feature, take only the tokens where it fires, and test whether they lie along one direction or several. Then pool the directions from the two features and keep the outermost pair. Code: [`ConeTightener`](experiments/conebias.py). It never sees the true directions.

## Run it (CPU only)

```sh
pip install -r experiments/requirements.txt
python experiments/collect_activations.py      # Pythia-70m, layer 3, 660,400 tokens; about 3 minutes
python experiments/run_planted.py --seed 2     # guided test: trains an SAE (about 8 minutes on 2 cores), then corrects it
python experiments/run_scan.py --seed 4        # blind scan of every latent, about 14 minutes in total
lake exe cache get && lake build               # checks the proofs
```

Results are in [docs/Results.md](docs/Results.md), with every known failure.

This work was AI-assisted.
