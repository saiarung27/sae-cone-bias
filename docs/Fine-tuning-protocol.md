# Cone correction against decoder fine-tuning: protocol

**DRAFT, December 23, 2026. Nothing has been run. It takes effect when Sai approves it and it is committed without the word DRAFT.**

## 1. Question

Does our correction recover the true angle between two features better than fine-tuning the decoder, the known fix that is applied to a finished SAE ([Prior art](Prior-art.md))? The test uses planted pairs, so the right answers are known and nobody has to judge anything.

This is the last test of the project. If ours does not win clearly, the project closes.

## 2. Data

Same setting as the earlier planted tests: Pythia-70m activations in `data/acts.npy` (about 659,000 tokens), a TopK SAE with 4,096 latents trained for 1,600 steps, and planted pairs of random directions.

| Per seed | Count |
| --- | ---: |
| Pairs with true similarity 0, 0.5, 0.8 or 0.9 (**scored**) | 64 |
| Pairs at 0.95 and 0.99 (reported only) | 32 |
| Single features with no partner (false splits) | 100 |

Half of the pairs fire together by chance and half fire together often.

- **Design seeds: 2 and 3.** Used to write the code and to pick settings **for fine-tuning only**.
- **Final seeds: 5 and 6.** New planted directions and newly trained SAEs, run once. That gives 128 scored pairs and 200 singles. The text is the same as before, as are the model and layer.
- Every method gets the same SAE, the same tokens (the first 90%, which trained the SAE) and the same match between latents and planted features. That match uses the truth, for every method alike.

## 3. Methods

| Method | What it does |
| --- | --- |
| **Ours** | `ConeTightener`, rules frozen since `4b7b3e6`. No change allowed. |
| **Fine-tuning, as published** | Encoder frozen. Trains a scale per latent, the decoder and the decoder bias on reconstruction loss alone, after [Wright and Sharkey 2024](https://www.lesswrong.com/posts/3JuSjTZyMzaSeTxKk/addressing-feature-suppression-in-saes), "Decoder" variant. 1,600 steps with Adam. |
| **Fine-tuning, exact** | The decoder and bias that minimise the same loss with the encoder frozen, solved directly by least squares. This is where fine-tuning would end up with unlimited steps. |
| **Raw SAE** | Decoder as trained |
| **Plain average** | Mean of the tokens where the latent fires |
| **Plain average, partner off** | The same, only on tokens where the partner is off |

**Fine-tuning gets the benefit of the doubt.** The post does not state its learning rate or step count for fine-tuning, or link code. So on the design seeds, with the truth in view, we pick whichever of three learning rates (1e-4, 3e-4, 1e-3) recovers the most pairs, and whether dropping outlier tokens, as ours does, helps it. Ours gets no new tuning. In the final, ours must beat **the better** of the two fine-tuning versions.

## 4. Scores

| Score | Definition |
| --- | --- |
| **Similarity** | Reported similarity within 0.1 of the truth |
| **Direction** | Both directions within 10 degrees of the truth |
| **False splits** | Singles whose best latent is reported as two directions. Only ours can split, so the others score 0. |
| **Reconstruction** | Unexplained variance on the 10% of tokens held out, before and after. Given twice: with the SAE's strengths kept, and with strengths refitted on the same active latents. For all tokens, and for tokens where a planted pair fires. |
| **Cost** | Wall time, CPU time and peak RAM per method |

A pair counts as wrong if a method gives no answer. That includes pairs the SAE merged into one latent, which fine-tuning and averages cannot separate. Because that favours ours, the lead is also scored without merged pairs, and it must hold both ways.

## 5. Pass marks, on seeds 5 and 6 together

All are needed.

| | Mark |
| --- | --- |
| Ours, similarity | at least 103 of 128 (80%) |
| Ours, direction | at least 103 of 128 (80%) |
| Lead over the best other method, similarity | at least 20 points |
| Lead over the best other method, direction | at least 20 points |
| Both leads without merged pairs | at least 20 points |
| Both leads on each seed alone | at least 10 points |
| False splits by ours | at most 40 of 200 (20%) |

"Best other method" is picked separately for each score, from all five others.

Reconstruction has no mark. Fine-tuning minimises exactly that error, so it should win there, and a win for ours must be reported next to that loss.

## 6. Kill rule

| Outcome | Consequence |
| --- | --- |
| Any mark missed | **The project closes.** The result goes in the README. No new seeds, no new marks, no second try. |
| All marks met | A small methods result on planted pairs, reported together with the Gate B failure. No claim about merged features in real models. Nothing is made public without a risk analysis and Sai's decision. |

## 7. What we expect, written before any run

- **Ours:** close to its earlier 123 of 128 on similarity and 116 of 128 on direction. False splits near 15% (it was 13 of 89).
- **Fine-tuning:** little change for similar pairs. When two perpendicular atoms already rebuild the data, the loss is flat there (`relu_orthogonal_perfect`), so fine-tuning has no reason to move them. It may help more where the SAE rebuilds poorly.

So a win is likely. If it comes, it confirms the theory more than it surprises.

## 8. What a win would not show

- **That fine-tuning is a poor method.** It was made to undo shrunken strengths, not to fix angles. Our SAE is TopK with no sparsity penalty, so it lacks the fault that fine-tuning was made for.
- **That ours works on real features.** Planted directions are random and independent of the text. Gate B found no support for the scan's flags as merged features.
- **That ours works blind.** Here every method is told which latents to look at.
- **That ours beats every simple method.** Dictionary-learning updates such as K-SVD, or plain two-group clustering of a latent's tokens, are not in this test. A reviewer is likely to ask for them.
- **That it holds elsewhere:** one small model, one layer, one SAE type, one text sample.

## 9. Order of work after approval

1. Write the code. Test it on seeds 2 and 3. Pick the fine-tuning settings.
2. Prove that peak RAM stays under 7.8 GB, and time each step.
3. Freeze: commit this page without DRAFT, with the code, the settings and the measured cost.
4. Run seeds 5 and 6 once. A crash may be resumed with the same settings.
5. Commit the counts, pass or fail.

## 10. Estimated cost

**Estimates, not measurements.** They come from timings of earlier runs on the same 2 CPU cores. The new code does not exist yet.

| Step | Time |
| --- | ---: |
| Rebuild activations, if missing | 2 min (measured) |
| Design seeds 2 and 3, SAEs already trained | 40 to 70 min |
| RAM proof and timing | 10 min |
| Final seeds 5 and 6: train each SAE (about 8 min), then all methods | 50 to 80 min |
| **Total** | **about 1.5 to 3 hours** |

- **RAM:** 6 to 7 GB expected; the closest earlier run peaked at 6.3 GB. The limit is 7.8 GB, and arrays are processed in pieces if the proof goes over.
- **Disk:** under 2 GB.
- **Money:** $0. No GPU, no paid service.
