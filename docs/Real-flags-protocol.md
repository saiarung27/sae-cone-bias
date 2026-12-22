# Checking the 74 flags on the model's own features: protocol

**Frozen on December 22, 2026, before any of the 74 flags was tested.** Changes from the approved draft are listed at the end.

**Question.** The blind scan of seed 4 raised 74 flags on features that belong to the model, not planted by us. Are these real splits into two meanings, or artifacts?

**Items.** Exactly those 74 flags, from rules frozen in `e4d16c3`. No scan rule is changed because of anything found here.

**Already checked, without looking at any outcome.** None of the 74 tracks a planted feature (largest correlation 0.012) and no reported direction is within 60 degrees of a planted one. Each fires in at least 59 documents. Tokens per flag: median 1,114, smallest 309; 17 flags have under 600.

## Gate A: is the split stable, and is it two groups?

Text is split into two halves **by document**, not by token, because neighbouring tokens are not independent. The assignment uses a fixed seed.

**A1, replication.** The correction is run from scratch on each half, background included. A flag replicates if both directions match across halves within 15 degrees *and* the two similarities agree within 0.1. The second condition is needed because at similarity 0.9 the two directions are only 26 degrees apart, so 15 degrees alone is easy to meet. An item fails if any of its latents has fewer than 150 tokens in either half. All 74 stay in the denominator.

**A2, two groups or one smear.** Replication alone is weak evidence: on design seed 2, simulated clouds with a single stretched group replicated 122 times out of 138. So A2 compares two explanations of the same tokens: two groups (plus a wider middle group for tokens with both features), or one group. Either may spread with strength, so extra spread alone earns nothing. The evidence is the log-likelihood gain per token, and it must beat at least 190 of 200 simulated one-group clouds that have the item's mean direction, strengths and covariance, and background noise drawn from real tokens. For a flag that links two latents, the gains are averaged by token count.

**Combined.** An item counts as a real split only if it passes A1 **and** A2. A2 alone is not enough: a latent with one planted feature is a real mixture too, because it also fires on tokens without the feature (28% of them on a typical one).

**Controls.** For each flag, one latent the scan rejected (`lam / lam2` below 1.3), picked at random from the five closest in token count, and force-split by the same code. A rejected latent is not known to have one group; it is only one the scan did not flag.

**Validity, checked first.** On planted features of seed 4:

- A2 must pass at least 80% of the 44 planted pairs the scan found (36).
- At most 10% of the 100 single features may pass the combined test (10).

If either fails, the test is void, the script stops, and the 74 flags stay unopened.

**Pass mark for Gate A (all four needed)**

| | Mark |
| --- | --- |
| Flags that replicate | at least 60% (45 of 74) |
| Flags that pass the combined test | at least 60% (45 of 74) |
| Replication, flags above controls | at least 20 points |
| Combined test, flags above controls | at least 20 points |

**Early stop.** An item stops only when its result is already certain: at 190 clouds beaten, at 11 not beaten, or when it has failed A1. Each item has its own random seed. The verdicts are therefore those of a full run.

## Gate B: do the two sides mean two things?

Run only after Gate A is scored and committed.

**Items.** 74 flags and 74 decoys, shuffled, with the order of the sides randomised. The decoys are the control latents above, force-split. They are harder than random halves of one latent, which would look identical on both sides and make the 30-point margin nearly free. Another 20 random-half splits are mixed in as a check on the judge.

**Examples.** Ten snippets per side, 12 tokens before and 6 after, with the firing token marked. Directions come from one half of the documents and the snippets from the **other** half, at most one per document, taking the tokens closest to each direction among those with above-median strength. Real items and decoys go through the same code.

**Judges.** Two, working separately: Muse, and a fresh Claude session. Neither sees the key, this repo or the other's answers. The session that built the method does not judge. Muse judges in a fresh session with no access to the repo or the key, on the same terms as Claude. Sai rates 20 random items by hand as a check on both, also blind: the same shuffled items, no key. The judge prompts are committed to this repo before Gate B starts.

For each item a judge first writes a description of each side in at most eight words, then answers yes or no: is side 1 one coherent meaning? Is side 2? Are they distinct? Are they related? An item is *coherent and distinct* only if **both** judges say yes to the first three.

**Pass mark for Gate B (both needed)**

- Flags: at least 50% coherent and distinct (37 of 74).
- At least 30 points above the decoys.

The judging is void, and reported as void, if more than 20% of the random-half items are called coherent and distinct. "Related" and judge agreement (Cohen's kappa) are reported without a mark.

## Rules

1. Code and the item list are committed before either gate runs. Snippets are not opened before Gate A is committed.
2. Each gate runs once. No scan rule, threshold or item changes afterwards.
3. The gates are reported separately. If Gate A fails, Gate B cannot rescue it.
4. A failure is reported as a failure, in the README too.

## What a pass would and would not show

It would show that most flags are stable, really are two groups, and carry two readable meanings the SAE put into one latent or placed at the wrong angle. It would **not** show that the corrected angle is numerically right, because no true angle is known for these features. That needs a separate test. It would also cover one small model, one layer and one SAE only.

## Changes from the approved draft, all made before the 74 were tested

1. **Muse's amendments.** Beating the controls by 20 points became a pass mark, and Sai's ratings are blind with judge prompts frozen first.
2. **A2 was replaced.** The draft's version measured extra spread, not two groups. On design seed 2 it passed only 20 of 46 true pairs, so Gate A could not have passed whatever the truth. The new one passed 88 of 88 on seeds 2 and 3.
3. **Real background noise in the simulated clouds.** With Gaussian noise, single features passed A2 too often even on tokens where the feature was really on: 30 of 60, against 12 of 60 with real noise.
4. **Stricter pass marks.** The 20-point gap also applies to the combined test, and the validity check on single features was added. On the design seeds no single feature replicated (0 of 60), and 60 of 176 rejected controls passed the combined test (34%). Of the 67 controls that replicated, 60 also passed A2, so A2 rules out smears but not much else. The gap over the controls has to carry the rest.

The design seeds use the same model and text as seed 4. Only planted features, and own latents the scan did not flag, were used there; the model's own flags were not tested on any seed.
