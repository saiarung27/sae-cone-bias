# Blind scan: protocol

Written before any scan was run.

**Question.** Can the method find biased pairs by itself, scanning every latent, without being told where to look?

**Data.** As before (48 planted pairs with true similarity 0.5, 0.8 or 0.9; 16 each at 0, 0.95 and 0.99), plus 100 planted single features with no partner.

**Design runs:** seeds 2 and 3. **Final test:** seed 4, run once, with all rules and thresholds committed beforehand. No tuning after seed 4. A failure is reported as a failure.

**Found.** A pair counts as found if some flag reports two directions, each within 15 degrees of its true direction, and a similarity within 0.1 of the truth.

**False alarm.** A single feature counts as a false alarm if the latent that best tracks it is flagged. Truth is known only for planted features, so the limit applies to these 100.

**Pass mark.** Found at least 80% of the 48 pairs from 0.5 to 0.9, and at most 5 of the 100 single features flagged.

**Also reported, not in the pass mark.** Flags out of all 4,096 latents; precision (the share of flags that match a planted pair, which is a worst case because a flag on one of the model's own features may be right); pairs at 0, 0.95 and 0.99; CPU time.
