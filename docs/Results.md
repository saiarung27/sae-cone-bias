# Results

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

## Known failures

- At 0.99 the pair cannot be told apart. At 0.95 with frequent co-firing it is reported as one direction.
- If a feature never fires without its partner, its direction cannot be recovered from activations.
- The planted features are random directions with their own strengths, independent of the text. Real features are not like that.

## Earlier runs

- `results/pilot_pairs_800steps.csv`: first pilot, undertrained SAEs, no correction.
- `results/tiny_sae_check.csv`: 800 two-latent SAEs in the theorem's exact setting. With no sparsity penalty, 0 of 151 good fits found the true angle and none reported too similar. With a small penalty, 87 of 145 found it.
