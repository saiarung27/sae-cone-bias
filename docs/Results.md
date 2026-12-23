# Results

## Blind scan: passed on seed 4

The scan looks at every latent and finds pairs by itself. Protocol: [Scan-protocol.md](Scan-protocol.md), committed before any scan (`5ef7bba`). Rules were chosen on seeds 2 and 3, committed as `e4d16c3`, and seed 4 was then run once. Raw output: [`results/scan_seed4.json`](../results/scan_seed4.json).

| | Pass mark | Seed 2 (design) | Seed 3 (design) | **Seed 4 (final)** |
| --- | ---: | ---: | ---: | ---: |
| Pairs found, true similarity 0.5 to 0.9 | at least 80% of 48 | 43 | 41 | **44 (92%)** |
| Single features flagged, out of 100 | at most 5 | 0 | 0 | **0** |

The 95% interval for 44 of 48 is 80% to 97%, and for 0 of 100 is 0% to 3.7%, so the true find rate could sit close to the mark.

Reported outside the pass mark, seed 4:

- **True 0.95: 0 of 16 found. True 0.99: 0 of 16.** The blind scan is weaker here than the guided method.
- By cell: all 8 of 8 except co-firing pairs at 0.8 (7 of 8) and 0.9 (5 of 8).
- **Flags:** 123, touching 171 of 4,096 latents (4.2%). 3,002 latents fired often enough to be scanned (at least 300 tokens).
- **Precision against planted pairs: 37%** (45 of 123), a worst case. Of the other 78 flags, 4 touch planted features with a wrong answer and 74 are on the model's own features (about 2,737 scanned, 2.7%), where the truth is unknown.
- **Unrelated features that often fire together** (true similarity 0): 1 of 8 such pairs was wrongly flagged, 2 of 24 over the three seeds.
- **Time:** 6 minutes on 2 CPU cores, plus about 8 to train the SAE.

All seeds share the same model, layer and text. Only the planted features and the SAE training differ.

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

- **The model's own features are untested.** The 74 flags on them may be right or wrong.
- One small model, one layer, one SAE type, one planted strength and firing rate.
- The guided sections below look up the pair using the truth; the blind scan above does not. The guided rule wrongly split 13 of 89 single features, which the scan's stricter rules avoid.
- At 0.99 the pair cannot be told apart. At 0.95 with frequent co-firing it is reported as one direction.
- If a feature never fires without its partner, its direction cannot be recovered from activations.
- The planted features are random directions with their own strengths, independent of the text. Real features are not like that.

## Earlier runs

- `results/pilot_pairs_800steps.csv`: first pilot, undertrained SAEs, no correction (`experiments/run_pilot.py`). Of the planted pairs in real activations with similarity 0.5 or more that stayed separate, 113 of 114 were reported too far apart.
- `results/tiny_sae_check.csv`: 800 two-latent SAEs in the theorem's exact setting (`experiments/run_tiny.py`). With no sparsity penalty, 0 of 151 good fits found the true angle and none reported too similar. With a small penalty, 87 of 145 found it.

## Gate A: the 74 flags on the model's own features (failed)

Protocol, code and item list were frozen in `7abde16`. Run once on December 22, 2026 (33 minutes, 2 CPU cores).

**Validity check on planted features: passed.** 44 of 44 planted pairs passed the two-group test, 42 of 44 also replicated, and 0 of 100 single features passed.

| | Flags | Controls | Needed | Result |
| --- | ---: | ---: | --- | --- |
| Replicate across document halves | 26 of 74 (35%) | 4 of 74 (5%) | 45 of 74 | **fail** |
| Replicate and pass the two-group test | 26 of 74 (35%) | 4 of 74 (5%) | 45 of 74 | **fail** |
| Gap over controls | 30 points | | 20 points | pass |

**Gate A fails.** Most of the 74 flags are not stable enough to be called real splits. The flags do replicate far more often than the controls, so some of them probably are, but this run does not tell us which claims to trust beyond the 26. Every item that replicated also passed the two-group test, so that test added nothing here.

**How they failed (looked at afterwards, not a test).** Of the 48 failures, 7 had too few tokens in a half. The other 41 all had at least one direction that moved by more than 15 degrees: 16 by 15 to 25 degrees, 16 by 25 to 45, and 9 by more than 45. Flags with more tokens did better, but so did controls:

| Tokens (smaller latent) | Flags | Controls |
| --- | ---: | ---: |
| under 600 | 3 of 22 | 0 of 22 |
| 600 to 1,199 | 11 of 27 | 0 of 27 |
| 1,200 to 3,499 | 5 of 14 | 1 of 14 |
| 3,500 or more | 7 of 11 | 3 of 11 |

Planted pairs had several thousand tokens per latent, far more than most of these flags. So the 44 of 48 on planted pairs says nothing yet about the model's own, rarer features. Whether more text would make more of them stable is open. That was tested next; see the last section.

Files: `results/gate_a_validity.json`, `results/gate_a.json`. Reproduce with `python experiments/gate_items.py`, then `python experiments/gate_a.py` (needs `gcc`).

## Power check: Gate A had too little text to pass

Gate A's validity check used planted pairs with thousands of tokens each, so it missed a flaw. Cut to the flags' token counts, true planted pairs replicate only 24 times out of 74 (13 of 63 below 3,500 tokens), where Gate A asked for 45. **Gate A stays recorded as failed, but it could not have passed even if every flag were a true pair as clean as the planted ones.** It shows that the splits are unproven, not that they are wrong.

Where there was enough text (1,200 tokens or more), 12 of 25 flags replicated against 21 of 25 planted pairs, so some flags are probably wrong as well.

Files: `results/power_check.json`, from `python experiments/power_check.py`.

## The same 74 flags on five times more text (failed; last test)

Protocol and code were frozen in `5f3adb7` and the item list in `afaaea3`, before any split. Run once on December 22, 2026, on 5,196 unused documents (3,302,000 tokens).

**Validity checks: passed, narrowly.** With planted pairs cut to the flags' token counts, 61 of 74 passed (60 needed). Of 100 single features, 4 passed (at most 10 allowed).

| | Flags | Controls | Needed | Result |
| --- | ---: | ---: | --- | --- |
| Replicate across document halves | 41 of 74 (55%) | 22 of 74 (30%) | 45 of 74 | **fail** |
| Replicate and pass the two-group test | 41 of 74 (55%) | 20 of 74 (27%) | 45 of 74 | **fail** |
| Gap over controls, replication | 25.7 points | | 20 points | pass |
| Gap over controls, both tests | 28.4 points | | 20 points | pass |

Token groups, fixed before the run:

| Tokens (smaller latent) | Flags | Controls | Planted pairs |
| --- | ---: | ---: | ---: |
| under 3,000 | 9 of 26 | 3 of 26 | 16 of 26 |
| 3,000 to 5,999 | 14 of 22 | 6 of 22 | 20 of 22 |
| 6,000 to 17,499 | 8 of 15 | 3 of 15 | 15 of 15 |
| 17,500 or more | 10 of 11 | 8 of 11 | 10 of 11 |

Counts are items that pass both tests.

- **Before and after:** 23 of the 26 flags that replicated in Gate A did so again, and 18 of the other 48 now do.
- **Match to the first report:** 40 of 74 flags have directions within 15 degrees of the ones first reported.
- **Flag type:** 31 of 57 single-latent flags and 10 of 17 linked flags passed.

**Decision, as fixed beforehand.** The claim that the blind scan works on a model's own features is dropped for this SAE, and work on that question is parked. These 74 flags will not be tested again.

**What the numbers support.** The protocol's prepared wording for this outcome says that most flags are not real splits. That is stronger than the result: 41 of 74 did replicate. What holds is that the flags carry some signal, but too few are reliable, and more than a quarter of the latents the scan rejected pass the same tests. With 17,500 tokens or more, controls pass almost as often as flags, so there the test hardly separates them.

**Cost:** 11 minutes to collect the text, 4 for the item list, 90 for the run, on 2 CPU cores. Peak RAM 5.2 GB, above the 4.1 GB measured in the sample.

Files: `results/more_text_validity.json`, `results/more_text.json`, `results/more_text_items.json`, from `experiments/more_text.py`.

## A released SAE: power check and Gate A passed

SAE: `EleutherAI/sae-pythia-70m-32k`, `layers.3` (32,768 latents). A new claim under the [protocol](Released-SAE-protocol.md) frozen in `6f572fe`. The flags were committed in `e069ef6`, before any test text was collected. Each step ran once, on December 22 and 23, 2026, on text used for nothing else.

**Power check, planted features: passed.**

| | Result | Needed |
| --- | ---: | ---: |
| Pairs flagged | 63 of 72 | at least 58 |
| Pairs that replicate and pass the two-group test | 66 of 72 | at least 58 |
| Single features flagged | 0 of 48 | at most 2 |
| Single features that replicate and pass | 0 of 48 | at most 4 |

**Scan:** 5,379 latents had 3,000 tokens. It raised 220 flags, 133 on one latent and 87 on two linked latents. 150 were drawn at random for the test.

**Gate A: passed, all four marks.**

| | Flags | Controls | Needed | Result |
| --- | ---: | ---: | --- | --- |
| Replicate on new text | 116 of 150 (77.3%) | 76 of 150 (50.7%) | at least 60% | pass |
| Replicate and pass the two-group test | 116 of 150 (77.3%) | 72 of 150 (48.0%) | at least 60% | pass |
| Gap, replication | 26.7 points | | 20 points | pass |
| Gap, both tests | 29.3 points | | 20 points | pass |

Reported without a mark, both tests:

| Group | Pass |
| --- | ---: |
| Flags on one latent | 81 of 97 (84%) |
| Flags on two linked latents | 35 of 53 (66%) |
| Near misses (`lam / lam2` of 1.3 or more, not flagged) | 34 of 50 (68%) |
| Flags with reported similarity under 0.7 | 74 of 96 |
| 0.7 to 0.85 | 38 of 47 |
| over 0.85 | 4 of 7 |

Six flags, three controls and one near miss had too few tokens on the new text and count as failures.

**What this supports.** Directions reported by the blind scan hold up on new text more often than those of rejected latents. The gap has a 95% interval of 19 to 40 points.

**What it does not support.**

- **That a flag is two merged features.** Gate B, below, tested this and failed. Nearly half of the controls pass the same tests, while no planted single feature did. So passing shows a stable direction of spread inside a latent, which many latents have. Planted single features are too simple a stand-in for real ones.
- **That the flagging rule adds much beyond a dominant direction.** Flags beat near misses by 9 points, with a 95% interval of -5 to 24.
- **That the two-group test helps.** It rejected none of the 116 flags that replicated and 4 of the 76 controls.
- **That the corrected angles are right.** No true angle is known for real features.
- **Anything about the 84% of latents with too little text.**

These comparisons and intervals were worked out after the result; only the four marks were fixed beforehand.

| Step | Time | Peak RAM |
| --- | ---: | ---: |
| Power check | 28 min | 3.3 GB |
| Collect side A and scan | 61 min | 3.4 GB |
| Collect side B and Gate A | 102 min | 3.4 GB |

On 2 CPU cores, at no cost. Files: `results/released_validity.json`, `results/released_flags.json`, `results/released_gate_a.json`, from `experiments/released.py`.

## A released SAE: Gate B failed, lane parked

Scored once on December 23, 2026, with the [rules](Gate-B.md) fixed beforehand. Judges: GPT 6.2 (high) and Claude Opus 5.6 (high), each in a chat with no memory or project context. An OpenAI model replaced Muse, a change to the protocol made before scoring.

Items that **both** judges called coherent on both sides and different:

| | Result | Needed | |
| --- | ---: | ---: | --- |
| Flags | 40 of 60 (66.7%) | at least 50% | pass |
| Controls | 34 of 60 (56.7%) | | |
| Gap | 10.0 points | at least 30 points | **fail** |
| Random halves | 0 of 20 | at most 4 for either judge | not void |

**Verdict: fail.** Only "stable splits" may be claimed, not "two meanings". The lane is parked, with no second try on this SAE or another.

| Judge | Flags | Controls | Random halves |
| --- | ---: | ---: | ---: |
| GPT 6.2 | 40 of 60 | 36 of 60 | 0 of 20 |
| Claude Opus 5.6 | 51 of 60 | 48 of 60 | 0 of 20 |

The judges agreed on 113 of 140 items (Cohen's kappa 0.60).

**Sai's 20 blind items** matched each judge on 10 of 20, with kappa of -0.05 against GPT and 0.20 against Claude: about what chance gives. He called 5 of the 20 two different meanings; GPT called 9 and Claude 15. This should be read with care. Twenty items is few, and the questions did not say whether a pattern of grammar, spelling or formatting counts as a "meaning". GPT said that it counted them; a person may well not. Sai said afterwards that he may have missed context. So the low agreement cannot show who was right. It shows only that the judges' "meanings" have not been confirmed by a person.

**Worked out after the verdict, and not part of it:**

- The gap's 95% interval is -7 to 27 points, so even the top of it is below the mark, and no difference at all is possible.
- Without the 19 items where line breaks looked like slashes, it is 30 of 49 flags against 31 of 55 controls, a gap of 5 points. The display fault did not cause the failure.
- Items that passed Gate A were called two meanings more often than items that failed it, for flags (33 of 47 against 7 of 13) and controls (22 of 31 against 12 of 29).

**What this means.** The two directions found in a latent do sort its tokens: judges saw a difference in more than half of the flags and controls, and never in random halves. But that holds for ordinary latents nearly as often as for flagged ones. Many of the differences are in grammar, punctuation or code formatting. So the scan's flag is not evidence that a latent merges two features.

## Final test: cone correction against fine-tuning and clustering (failed, project closed)

[Protocol](Fine-tuning-protocol.md) and code frozen in `082f889`. Seeds 5 and 6 were run once on December 23, 2026. 128 scored pairs with true similarity 0 to 0.9, and 200 single features.

| Method | Similarity within 0.1 | Both directions within 10 degrees |
| --- | ---: | ---: |
| **Ours** | **115 of 128** | **110 of 128** |
| Two-group clustering | 95 | 67 |
| Plain average | 48 | 28 |
| Plain average, partner off | 46 | 42 |
| Fine-tuning, as published | 45 | 23 |
| Fine-tuning, exact | 45 | 23 |
| Raw SAE | 44 | 23 |

| Mark | Needed | Similarity | Direction |
| --- | --- | ---: | ---: |
| Ours | 103 of 128 | 115, pass | 110, pass |
| Lead over the best other method | 20 points | **15.6, fail** | 33.6, pass |
| The same without merged pairs (115 pairs) | 20 points | **16.5, fail** | 36.5, pass |
| Lead on each seed | 10 points | 18.8 and 12.5, pass | 34.4 and 32.8, pass |
| False splits | at most 40 of 200 | 5, pass | |

**Verdict: fail, 2 of 9 marks missed.** The best other method was two-group clustering on both scores. Under the kill rule the project closes, with no new seeds, marks or second try.

**Against fine-tuning alone** ours led by 54.7 points on similarity and 68.0 on direction. Fine-tuning gained one pair over the raw SAE. That comparison is not the verdict: clustering was added to the test, with Sai's approval, before the freeze.

### Where the difference comes from

Worked out after the verdict. Pairs right on similarity / on both directions, 16 per row:

| Fire together | True similarity | Ours | Two-group clustering |
| --- | ---: | ---: | ---: |
| by chance | 0 | 16 / 16 | 16 / 16 |
| by chance | 0.5 | 16 / 16 | 16 / 16 |
| by chance | 0.8 | 16 / 16 | 16 / 16 |
| by chance | 0.9 | 16 / 16 | 16 / 16 |
| by chance | 0.95 (not scored) | 7 / 4 | 16 / 16 |
| half the time | 0 | 16 / 16 | 0 / 0 |
| half the time | 0.5 | 16 / 16 | 0 / 0 |
| half the time | 0.8 | 11 / 12 | 15 / 2 |
| half the time | 0.9 | 8 / 2 | 16 / 1 |
| half the time | 0.95 (not scored) | 14 / 13 | 0 / 0 |

At 0.99 both methods fail.

- **When two features fire independently, simple clustering does the whole job.** It matches ours on every scored pair and is better at 0.95.
- **Ours helps when features often fire together and are not very similar.** There, tokens with both features on form a third group that breaks a two-way split.
- **Co-firing pairs at 0.8 and 0.9 are unsolved by both.** Clustering often gets the similarity right there with the wrong directions (3 of 32 right on both directions); ours is right on 14 of 32.
- The 15.6-point lead has a 95% interval of 6 to 26 points, so ours is probably better overall, but not by the clear margin that was required.

### Reconstruction and cost

Unexplained variance on held-out tokens, seeds 5 and 6:

| Method | Strengths kept | Strengths refitted |
| --- | ---: | ---: |
| Raw SAE | 6.55%, 6.61% | 6.02%, 6.08% |
| Fine-tuning, exact | 6.46%, 6.52% | 5.86%, 5.92% |
| Fine-tuning, as published | 6.49%, 6.55% | 5.91%, 5.96% |
| Ours | 7.18%, 7.26% | 6.06%, 6.14% |
| Two-group clustering | 7.40%, 7.54% | 6.10%, 6.16% |

As expected, fine-tuning rebuilds best and ours makes reconstruction slightly worse, even though its angles are closer to the truth. Better reconstruction and better angles are different goals.

Per seed, ours took 73 and 83 seconds, clustering 157 and 166, fine-tuning 50 and 53. The highest peak RAM was 5.4 GB. Each seed took about 19 minutes including training, on 2 CPU cores, at no cost.

## What stands at the end

- **Shown on planted pairs:** an SAE can report a wrong angle, fine-tuning its decoder does not repair it, and the angle can be recovered from the tokens without retraining. A standard whitened clustering does that too, unless the features often fire together.
- **Shown on a released SAE:** the scan's splits are stable on new text more often than controls.
- **Not shown:** that the scan finds merged features in a real model (Gate B failed), or that the cone correction is clearly better than simple clustering (this test failed).
- **Not tested:** other models, layers, SAE types, planted strengths and rates; K-SVD and other dictionary-learning updates.

