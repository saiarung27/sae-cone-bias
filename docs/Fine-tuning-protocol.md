# Cone correction against decoder fine-tuning: protocol

**Outcome: failed, project closed.** See the end of [Results](Results.md). The text below is as frozen.

**FROZEN December 23, 2026.** Approved by Sai the same day, with two-group clustering added as a rival. Seeds 5 and 6 had not been planted, trained or scored when this was committed. The marks are those of the approved draft. New since then: the clustering method, the settings picked on the design seeds, the measured cost, and the updated expectation in section 7.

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

- **Design seeds: 2 and 3.** Used to write the code and to pick settings **for the rival methods only**.
- **Final seeds: 5 and 6.** New planted directions and newly trained SAEs, run once. That gives 128 scored pairs and 200 singles. The text is the same as before, as are the model and layer.
- Every method gets the same SAE, the same tokens (the first 90%, which trained the SAE) and the same match between latents and planted features. That match uses the truth, for every method alike.

## 3. Methods

| Method | What it does |
| --- | --- |
| **Ours** | `ConeTightener`, rules frozen since `4b7b3e6`. No change allowed. |
| **Fine-tuning, as published** | Encoder frozen. Trains a scale per latent, the decoder and the decoder bias on reconstruction loss alone, after [Wright and Sharkey 2024](https://www.lesswrong.com/posts/3JuSjTZyMzaSeTxKk/addressing-feature-suppression-in-saes), "Decoder" variant. 1,600 steps with Adam. |
| **Fine-tuning, exact** | The decoder and bias that minimise the same loss with the encoder frozen, solved directly by least squares. This is where fine-tuning would end up with unlimited steps. |
| **Two-group clustering** | Pools the tokens where either latent of the pair fires, whitens them with the same background estimate as ours, and splits them by direction into two groups (spherical k-means, 8 starts). The two group means are the answer. |
| **Raw SAE** | Decoder as trained |
| **Plain average** | Mean of the tokens where the latent fires |
| **Plain average, partner off** | The same, only on tokens where the partner is off |

**The rivals get the benefit of the doubt.** The post does not state its learning rate or step count for fine-tuning, or link code. So settings were picked on the design seeds with the truth in view, by the number of pairs with the right similarity. Ours got no new tuning.

| Method | Tried on seeds 2 and 3 | Frozen |
| --- | --- | --- |
| Fine-tuning, as published | learning rate 1e-4, 3e-4, 1e-3, each with and without outlier tokens dropped | 1e-3, all tokens |
| Fine-tuning, exact | with and without outlier tokens dropped (a tie) | all tokens, as published |
| Two-group clustering | two groups or three (outermost two), each with and without whitening | two groups, whitened |

Clustering is also told that it is looking at a pair. It always splits, so it cannot say that a latent holds a single feature. The settings are in `experiments/compare_settings.json`, the counts in `results/compare_design_seed2.json` and `compare_design_seed3.json`.

## 4. Scores

| Score | Definition |
| --- | --- |
| **Similarity** | Reported similarity within 0.1 of the truth |
| **Direction** | Both directions within 10 degrees of the truth |
| **False splits** | Singles whose best latent is reported as two directions. Clustering would split every one, and the other rivals never split, so only ours is scored. |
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

"Best other method" is picked separately for each score, from all six others.

Reconstruction has no mark. Fine-tuning minimises exactly that error, so it should win there, and a win for ours must be reported next to that loss.

## 6. Kill rule

| Outcome | Consequence |
| --- | --- |
| Any mark missed | **The project closes.** The result goes in the README. No new seeds, no new marks, no second try. |
| All marks met | A small methods result on planted pairs, reported together with the Gate B failure. No claim about merged features in real models. Nothing is made public without a risk analysis and Sai's decision. |

## 7. What we expect, written before the final run

Design seeds 2 and 3, 128 pairs, with the frozen settings:

| Method | Similarity | Direction |
| --- | ---: | ---: |
| Ours | 117 | 117 |
| Two-group clustering | 90 | 73 |
| Plain average | 49 | 29 |
| Plain average, partner off | 44 | 46 |
| Fine-tuning, as published | 43 | 23 |
| Fine-tuning, exact | 43 | 23 |
| Raw SAE | 40 | 23 |

- **Fine-tuning hardly moves the angles.** When two perpendicular atoms already rebuild the data, the loss is flat there (`relu_orthogonal_perfect`).
- **Clustering is the real opponent.** On similarity our lead is 21.1 points over all pairs and **19.8 points without merged pairs, just under the mark of 20**. On the design seeds this test would have failed.
- The marks were approved before these numbers were known, and they stay. The final run could go either way.
- False splits: 3 of 200 on the design seeds.

## 8. What a win would not show

- **That fine-tuning is a poor method.** It was made to undo shrunken strengths, not to fix angles. Our SAE is TopK with no sparsity penalty, so it lacks the fault that fine-tuning was made for.
- **That ours works on real features.** Planted directions are random and independent of the text. Gate B found no support for the scan's flags as merged features.
- **That ours works blind.** Here every method is told which latents to look at.
- **That ours beats every simple method.** Dictionary-learning updates such as K-SVD are not in this test, and other clustering methods may do better than this one.
- **That it holds elsewhere:** one small model, one layer, one SAE type, one text sample.

## 9. Order of work after approval

1. Write the code. Test it on seeds 2 and 3. Pick the fine-tuning settings.
2. Prove that peak RAM stays under 7.8 GB, and time each step.
3. Freeze: commit this page without DRAFT, with the code, the settings and the measured cost.
4. Run seeds 5 and 6 once. A crash may be resumed with the same settings.
5. Commit the counts, pass or fail.

## 10. Cost

Measured on 2 CPU cores, on a full dry run of the final code on design seed 2. It gave the same verdicts as the design run for all pairs and methods.

| Step | Time | Peak RAM |
| --- | ---: | ---: |
| Plant pairs, train the SAE | about 8 min (earlier runs) | 5.1 GB (20 training steps) |
| Ours | 96 s | 3.1 GB |
| Fine-tuning, as published | 64 s | 3.0 GB |
| Fine-tuning, exact | 44 s | 3.7 GB |
| Two-group clustering | 206 s | 3.2 GB |
| Whole run without training | 12 min | 5.1 GB |

- **RAM:** highest seen is 5.7 GB (design seed 3), under the limit of 7.8 GB. A first version peaked at 8.2 GB on the design seed and was changed to work in smaller pieces.
- **Expected for both final seeds:** about 40 minutes.
- **Money:** $0.
