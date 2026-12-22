# Checking the 74 flags on the model's own features: protocol

**DRAFT. Nothing below has been run.** It takes effect when approved and committed without the word DRAFT.

**Question.** The blind scan of seed 4 raised 74 flags on features that belong to the model, not planted by us. Are these real splits into two meanings, or artifacts?

**Items.** Exactly those 74 flags, from rules frozen in `e4d16c3`. No scan rule is changed because of anything found here.

**Already checked, without looking at any outcome.** None of the 74 tracks a planted feature (largest correlation 0.012) and no reported direction is within 60 degrees of a planted one. Each fires in at least 59 documents. Tokens per flag: median 1,114, smallest 309; 17 flags have under 600.

## Gate A: is the split stable, and is it two groups?

Text is split into two halves **by document**, not by token, because neighbouring tokens are not independent. The assignment uses a fixed seed.

**A1, replication.** The correction is run from scratch on each half. A flag replicates if both directions match across halves within 15 degrees *and* the two similarities agree within 0.1. The second condition is needed because at similarity 0.9 the two directions are only 26 degrees apart, so 15 degrees alone is easy to meet. A flag with fewer than 150 tokens in either half counts as **not** replicated. All 74 stay in the denominator.

**A2, two groups or one smear.** Replication alone cannot rule out an artifact that is itself stable. One feature with a stretched but single cloud of tokens would give the same two "directions" in both halves. For each flag we build 200 simulated clouds with the same average direction, strengths and covariance but only one group, and refit. The flag passes if its two-ray evidence beats 95% of them.

- *Before using A2 on the 74*, it is tested on the planted pairs the scan found in seed 4, where two groups are known to exist. It must pass at least 80% of them. If it does not, A2 is reported as too weak to use, and Gate A cannot pass.

**Pass mark for Gate A (both needed)**

| | Mark |
| --- | --- |
| A1: flags that replicate | at least 60% (45 of 74) |
| A2: flags that replicate **and** beat the smear test | at least 60% (45 of 74) |

Reported without a mark: the replication rate of 74 **control** latents, chosen at random among the model's own latents that the scan clearly rejects (`lam / lam2` below 1.3), matched on token count and force-split by the same code. If controls replicate as often as the flags, replication is not evidence of a real split, and the report will say so.

## Gate B: do the two sides mean two things?

Run only after Gate A is scored and committed.

**Items.** 74 flags and 74 decoys, shuffled, with the order of the sides randomised. The decoys are the control latents above, force-split. They are harder than random halves of one latent, which would look identical on both sides and make the 30-point margin nearly free. Another 20 random-half splits are mixed in as a check on the judge.

**Examples.** Ten snippets per side, 12 tokens before and 6 after, with the firing token marked. Directions come from one half of the documents and the snippets from the **other** half, at most one per document, taking the tokens closest to each direction among those with above-median strength. Real items and decoys go through the same code.

**Judges.** Two, working separately: Muse, and a fresh Claude session. Neither sees the key, this repo or the other's answers. The session that built the method does not judge. Sai rates 20 random items by hand as a check on both.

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
