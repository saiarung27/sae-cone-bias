[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25584315.svg)](https://doi.org/10.5281/zenodo.25584315)

# SAE cone bias

> **Status: closed, December 23, 2026.** The project set itself two final tests and failed both. The scan was not shown to find merged features in a real model, and the correction did not beat simple clustering clearly enough. What still stands is listed at the end of [Results](docs/Results.md).

Sparse autoencoders (SAEs) report feature directions with the wrong angles: similar features come out too far apart, or merged into one. This repo checks the reason with Lean proofs of a two-feature case and tests a correction that needs no GPU and no retraining. Most of the theory is known; see [Prior art](docs/Prior-art.md). No published post-hoc correction of decoder angles was found.

The correction works on *planted* features inside real activations of a small language model. On the model's own features it failed twice in our own small SAE, which is parked. In a released SAE the splits it reports are stable, but they were not shown to be merged features.

**Blind scan on planted pairs (final test, run once):** scanning all 4,096 latents without being told where to look, it found 44 of 48 planted pairs with true similarity 0.5 to 0.9, and flagged none of 100 single features. It found none at 0.95 or above. 74 more flags fall on the model's own features, where the truth is unknown; see the next paragraph.

**On the model's own features: failed twice, now parked.** The scan also raised 74 flags on features the model learned itself. A flag counts if it gives the same two directions on two separate halves of the text; the mark, fixed beforehand, was 45. The first test found 26, but it had too little text to pass. On five times more text, with planted pairs confirming that the test could work, 41 of 74 (55%) held up, against 20 to 22 of 74 matched controls. That is some signal, but not a reliable scan. Details are in [Results](docs/Results.md).

**On a released, well-trained SAE: the splits are stable, but the claim that they are two merged meanings failed.** This is a separate claim under a [protocol](docs/Released-SAE-protocol.md) frozen beforehand, and it does not reopen the 74 flags. The scan flagged 220 splits in EleutherAI's Pythia-70m SAE, among the 5,379 of 32,768 latents with enough text. Of 150 tested on new text, 116 (77%) held up, against 72 of 150 controls (48%). So the flagged directions are more stable than those of matched controls, but many latents the scan rejected also split stably. [Gate B](docs/Gate-B.md) then asked two blind AI judges whether the two sides mean different things. They said so for 40 of 60 flags (67%) and for 34 of 60 controls (57%), a gap of 10 points where 30 were needed. So the scan was not shown to pick out merged features better than it picks ordinary latents. Under the protocol this lane is parked.

**Final test, failed:** on 128 new planted pairs, against the [marks frozen beforehand](docs/Fine-tuning-protocol.md), the correction got the similarity right for 115, two-group clustering for 95 and decoder fine-tuning for 45. The lead over clustering was 15.6 points where 20 were needed. When features fire independently, clustering does just as well.

**Guided result:** with the method frozen in advance, the reported similarity was within 0.1 of the truth for 123 of 128 pairs after correction, against 37 of 128 before (true similarity 0 to 0.9). It fails for near-twins at 0.99, and at 0.95 when they often fire together. Details and open problems: [docs/Results.md](docs/Results.md).

**Paper (draft):** [paper/paper.pdf](paper/paper.pdf) reports all of this in one place, with what we would do differently. Its figures come from `python paper/make_figures.py`. The state of the release is in [paper/RELEASE.md](paper/RELEASE.md).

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

The geometry of nested cones is classical (Donoho and Stodden, 2003, on nonnegative matrix factorization). What is known and what our search did not find is set out in [Prior art](docs/Prior-art.md).

## The correction

For each learned feature, take only the tokens where it fires, and test whether they lie along one direction or several. Then pool the directions from the two features and keep the outermost pair. Code: [`ConeTightener`](experiments/conebias.py). It never sees the true directions.

## Reproduce it (CPU only)

You need Linux, Python 3.13, Git, 8 GB of free RAM (16 GB is comfortable) and about 8 GB of disk for Python and data. The Lean check needs about 8 GB more.

```sh
git clone https://github.com/saiarung27/sae-cone-bias && cd sae-cone-bias
python3 -m venv .venv && . .venv/bin/activate
pip install -r experiments/requirements.txt
python experiments/collect_activations.py      # rebuilds data/acts.npy (1.35 GB)
python experiments/run_scan.py --seed 4        # the blind-scan result
python experiments/run_tiny.py                 # the 800 two-latent autoencoders
python experiments/run_pilot.py                # the first pilot
python experiments/check_reproduction.py       # compares fresh results with the committed ones
```

Measured on 2 CPU cores, from a fresh clone, a new environment and an empty model cache, on December 22, 2026:

| Step | Time | Peak RAM |
| --- | ---: | ---: |
| `pip install` (5.8 GB on disk) | 49 s | |
| `collect_activations.py` | 2 min 12 s | 5.5 GB |
| `run_scan.py --seed 4` (trains, then scans) | 11 min 9 s | 6.3 GB |
| `run_tiny.py` | 32 s | 1.1 GB |
| `run_pilot.py` | 10 min 11 s | 7.6 GB |

**What came back**

- Activations: bit-for-bit identical.
- Blind scan, seed 4: 44 of 48 found, 0 of 100 false alarms, 123 flags. The only field that differed was the scan time.
- Two-latent runs: identical.
- Pilot: the first committed file did **not** match, because it came from an earlier version of the trainer that subtracted two terms in a different order. Rounding differences grow during training and moved single values by up to 51 degrees. Restoring the old order gives the old similarities back to 1e-16 (checked on real-activation seed 1). The file is now the one the script makes, and a second run of the script repeated it exactly. The picture is unchanged: 113 of 114 separate pairs reported too far apart, before 114 of 115.

Expect the same sensitivity on other hardware, library versions or thread counts: single values can move, so compare the totals. This was checked on one machine only.

The guided test and baselines were **not** rerun from the fresh clone:

```sh
python experiments/run_planted.py --seed 2     # also --seed 3
python experiments/run_baselines.py --seed 2   # after run_planted.py; also --seed 3
python experiments/summarize.py
```

**Proofs.** Install [elan](https://github.com/leanprover/elan), then run `lake exe cache get && lake build`. From the fresh clone this took under 2 minutes with the Lean toolchain and Mathlib's prebuilt files already downloaded; a first download takes longer and was not timed.

**License.** The code is under the [MIT license](LICENSE). It does not cover the paper in `paper/`, whose license will be set when it is published.
