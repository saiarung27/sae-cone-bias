# Results

## Seeds 2 and 3: fresh runs, method frozen beforehand

The method was committed as `4b7b3e6` before these runs. Each run has new planted directions and a newly trained SAE. Medians over 16 pairs per row; error is the worse of the two directions, in degrees. Reproduce with `python experiments/summarize.py`.

| Fire together | True similarity | Raw | Corrected | Raw error | Corrected error | Merged by the SAE | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| by chance | 0.00 | 0.00 | 0.00 | 18.1 | 5.6 | 0 | 0 |
| by chance | 0.50 | 0.45 | 0.51 | 20.3 | 5.0 | 0 | 0 |
| by chance | 0.80 | 0.12 | 0.79 | 45.5 | 5.3 | 0 | 0 |
| by chance | 0.90 | 0.27 | 0.89 | 36.2 | 5.2 | 6 | 0 |
| by chance | 0.95 | 1.00 | 0.94 | 11.6 | 5.4 | 9 | 1 |
| by chance | 0.99 | 1.00 | 1.00 | 16.3 | 5.7 | 12 | 12 |
| half the time | 0.00 | 0.02 | -0.01 | 18.4 | 6.1 | 0 | 0 |
| half the time | 0.50 | 0.14 | 0.49 | 22.5 | 5.5 | 0 | 0 |
| half the time | 0.80 | 0.12 | 0.75 | 44.2 | 6.5 | 0 | 0 |
| half the time | 0.90 | 0.36 | 0.83 | 43.5 | 10.9 | 0 | 0 |
| half the time | 0.95 | 0.59 | 1.00 | 34.7 | 8.8 | 4 | 4 |
| half the time | 0.99 | 1.00 | none | 15.5 | none | 16 | 16 |

For true similarity 0 to 0.9, the reported similarity is within 0.1 of the truth for 37 of 128 pairs before correction (merged pairs count as wrong) and 123 of 128 after. At 0.95 and 0.99 that tolerance is too loose to mean much; read the rows above.

False alarms: 13 of 89 latents that carry a single planted feature were wrongly split.

## Seed 1: used to design the method

Thresholds and rules were chosen while looking at this run, so it is **not** evidence that the method generalises. Medians over 8 planted pairs per row. Error is the worse of the two directions, in degrees.

| Fire together | True similarity | Raw | Corrected | Raw error | Corrected error | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| by chance | 0.00 | 0.00 | 0.00 | 21.2 | 6.3 | 0 |
| by chance | 0.50 | 0.44 | 0.50 | 24.3 | 4.8 | 0 |
| by chance | 0.80 | 0.06 | 0.79 | 43.4 | 4.8 | 0 |
| by chance | 0.90 | 0.28 | 0.89 | 34.7 | 4.4 | 0 |
| by chance | 0.95 | 0.70 | 0.94 | 21.4 | 4.9 | 0 |
| by chance | 0.99 | 1.00 | 1.00 | 8.3 | 5.5 | 6 of 8 |
| half the time | 0.00 | 0.03 | -0.02 | 7.7 | 5.7 | 0 |
| half the time | 0.50 | -0.03 | 0.49 | 31.4 | 5.7 | 0 |
| half the time | 0.80 | 0.16 | 0.74 | 44.7 | 7.8 | 0 |
| half the time | 0.90 | 0.34 | 0.79 | 47.0 | 14.4 | 0 |
| half the time | 0.95 | 0.60 | 1.00 | 34.9 | 8.7 | 0 |
| half the time | 0.99 | 0.90 | 1.00 | 18.1 | 5.5 | 4 of 8 |

Six of 48 latents that carry a single planted feature were wrongly split.

## Simpler methods do not match it

Same runs, same latents, same scoring (`experiments/run_baselines.py`). Pairs with true similarity 0 to 0.9, out of 128:

| Method | Similarity within 0.1 | Both directions within 10 degrees |
| --- | ---: | ---: |
| Raw SAE | 37 | 18 |
| Average of each latent's tokens | 55 | 29 |
| Same, only tokens where the partner is off | 48 | 47 |
| Cone tightening | **123** | **116** |

Leaving out the six pairs the SAE merged, where the simpler methods have no answer by design, the counts are 37, 55, 48 and 117 of 122.

The plain average makes most similar pairs look nearly identical (0.94 to 1.00), so at 0.9 it can land within 0.1 while both directions are wrong. At 0.95 with frequent co-firing, cone tightening is no better than the plain average.

## Training longer does not fix it

Seed 2, trained three times longer (4,800 steps; loss 0.148 to 0.120). One run only. Median reported similarity, 8 pairs per cell:

| Fire together | True similarity | Raw, 1,600 steps | Raw, 4,800 steps | Corrected, 4,800 steps |
| --- | ---: | ---: | ---: | ---: |
| by chance | 0.50 | 0.28 | 0.50 | 0.53 |
| by chance | 0.80 | 0.08 | 0.03 | 0.79 |
| by chance | 0.90 | 0.19 | 0.01 | 0.89 |
| half the time | 0.50 | 0.01 | 0.18 | 0.49 |
| half the time | 0.80 | 0.00 | 0.04 | 0.74 |
| half the time | 0.90 | 0.28 | 0.04 | 0.81 |

Longer training fixes moderately similar pairs that fire together by chance (3 of 8 to 8 of 8). For pairs at 0.8 and 0.9 it settles on almost exactly perpendicular atoms, which is the wrong solution `relu_orthogonal_perfect` describes: 0 of 32 are within 0.1 of the truth, against 28 of 32 after correction. Over 0 to 0.9 the counts are 27 of 64 raw and 60 of 64 corrected.

The false-alarm rate was no better: 12 of 52 single-feature latents were wrongly split.

## Known failures and open questions

- **Finding the pair uses the truth.** The score looks up which two latents match each planted pair. The correction itself never sees the truth, but on a real model it must also find the pairs. Not solved yet.
- **False alarms** (13 of 89) are too many for a scan over thousands of latents.
- At 0.99 the pair cannot be told apart. At 0.95 with frequent co-firing it is reported as one direction.
- If a feature never fires without its partner, its direction cannot be recovered from activations.
- The planted features are random directions with their own strengths, independent of the text. Real features are not like that.

## Earlier runs

- `results/pilot_pairs_800steps.csv`: first pilot, undertrained SAEs, no correction.
- `results/tiny_sae_check.csv`: 800 two-latent SAEs in the theorem's exact setting. With no sparsity penalty, 0 of 151 good fits found the true angle and none reported too similar. With a small penalty, 87 of 145 found it.
