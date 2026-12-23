# The same 74 flags on five times more text: protocol

**Approved and frozen on December 22, 2026, before the new text was collected.** Run with `experiments/more_text.py`: `collect`, `items` (its list is committed before the next step), `run`. **Result: failed**, see [Results](Results.md).

**Question.** Gate A failed: 26 of 74 flags gave the same two directions on two halves of the text, and 45 were needed. Were most flags wrong, or were the features too rare in 660,400 tokens to measure?

**What stays the same.** The 74 flags, the seed 4 SAE, the correction, the scan rules, the replication test (A1), the two-group test (A2) and the pass marks. Only the text and the controls change.

**What a pass cannot do.** Gate A stays failed and is reported as failed. This is the second and last test of these 74 flags. If it fails, work on the model's own features is parked.

## Text

| | Gate A | This test |
| --- | ---: | ---: |
| Documents | 1,117 | 5,196 |
| Tokens kept | 660,400 | 3,302,000 |

- **Source:** the unused part of the same corpus, `NeelNanda/pile-10k` at the pinned revision, documents 1,118 onward, in order, cut to 6,000 characters as before. Counted on December 22, 2026: 8,883 documents (5.7 million tokens) are unused, none is an exact copy of a used one, and the mix of sources is nearly the same.
- **License:** the dataset card says `bigscience-bloom-rail-1.0`, but the text comes from the Pile, parts of which are under copyright dispute (Books3 among them). The repo stores no text, only document numbers and statistics.
- Centering and planting strength use the values from the old text, because the SAE was trained with them. The SAE has never seen the new text.

## Order of work

1. Commit this protocol and the code.
2. Collect the new activations. Add the same planted directions as seed 4, firing on new random tokens.
3. Count tokens per latent. No split is computed.
4. Choose the controls and commit the full item list.
5. Run the validity checks. If any fails, stop: the flags stay unopened.
6. Run the controls and flags once.

**Controls.** One per flag, drawn afresh. Each is a latent the scan rejected (`lam / lam2` below 1.3, tracking no planted feature), picked at random with a fixed seed from the five closest **in the new token counts**. For a linked flag the smaller latent sets the count.

## Validity checks on planted features, in the new text

In Gate A the planted pairs had thousands of tokens per latent, far more than most flags, so they never showed that the test works for rare features. Here every planted item is cut down at random to a flag's token count.

| Check | Mark |
| --- | --- |
| Power: 74 draws from the 44 planted pairs, one at each flag's token count, pass A1 and A2 | at least 80% (60 of 74) |
| False alarms: 100 single features at flag token counts, pass A1 and A2 | at most 10% (10 of 100) |

If power fails, five times more text is still too little, and the result is "cannot tell", not "flags are wrong". Planted features are strong and spread evenly over documents, so this power is a best case for real ones.

## Pass marks (all four needed, as in Gate A)

| | Mark |
| --- | --- |
| Flags that replicate | at least 60% (45 of 74) |
| Flags that replicate and pass the two-group test | at least 60% (45 of 74) |
| Replication, flags above controls | at least 20 points |
| Both tests, flags above controls | at least 20 points |

Halves are split by document with a fixed seed. Directions must match within 15 degrees and similarities within 0.1. Items with fewer than 150 tokens in a half fail and stay in the denominator. The early stop is the exact one from Gate A.

The gap is harder to pass than before: controls with more tokens replicate more often (3 of 11 in Gate A's largest group, 67 of 176 on the design seeds, where they were matched to planted pairs).

## Reported without a mark, fixed now

- **Token groups,** by the smaller latent's new count: under 3,000; 3,000 to 5,999; 6,000 to 17,499; 17,500 or more. These are Gate A's groups times five. Flags, controls and the power check are given for each. No conclusion rests on one group.
- **Same flags, before and after:** a two-by-two count of old against new replication for all 74.
- **Match to the original claim:** how many flags have directions in the full new text within 15 degrees of the ones first reported. A flag can be a real split and still have been reported at the wrong angle.
- Single-latent and linked flags separately.

## How the result will be read

| Validity | Flags | Conclusion |
| --- | --- | --- |
| fails | not opened | Still too little text; cannot tell. |
| passes | pass | Gate A failed mostly for lack of text. The blind scan needs a minimum token count, to be set and tested on new flags. |
| passes | fail | Lack of text does not explain it. Most flags are not real splits, and the claim that the blind scan works on a model's own features is dropped for this SAE. |

## Cost (2 CPU cores, no GPU)

Measured on December 22, 2026 at full size, on the old text repeated five times, with planted pairs only.

| Step | Time | Peak RAM |
| --- | ---: | ---: |
| Collect activations, add planted features | about 15 min (estimate, five times the old run) | not measured |
| Encode, backgrounds, noise pool | 4 min | 3.2 GB |
| Validity checks | 30 to 40 min | 4.1 GB |
| Controls and flags | 20 to 65 min, most if everything replicates | 4.1 GB |
| **Total** | **about 1.2 to 2.1 hours** | |

- **Disk:** 6.8 GB for the activations.
- **Code:** `experiments/gate_stream.py` reads activations from disk. On the old text it gave the same verdict as the Gate A code on all 88 planted draws tried, with angles equal to 0.0002 degrees. The collection code (`experiments/more_text.py`) rebuilt the old seed 4 data to within 0.00003 on activations of typical size 14.5, with identical planted directions and firings. A rehearsal on old text with planted stand-ins gave Gate A's verdicts, and a stopped and resumed run gave identical rows.

## First step, done: could Gate A have passed?

Run once on December 22, 2026, on the old text, with the rule fixed beforehand (`20a9c2d`). Planted pairs were cut down to the flags' token counts. No flag was tested.

| Tokens | Planted pairs that replicate | Flags in Gate A |
| --- | ---: | ---: |
| under 600 | 0 of 22 | 3 of 22 |
| 600 to 1,199 | 3 of 27 | 11 of 27 |
| 1,200 to 3,499 | 10 of 14 | 5 of 14 |
| 3,500 or more | 11 of 11 | 7 of 11 |
| **300 to 3,499** | **13 of 63 (21%)** | 19 of 63 |
| **All** | **24 of 74** | 26 of 74 |

The rule asked for 80% at 300 to 3,499 tokens. Planted pairs reached 21%, so too little text is enough to explain a failure, and this test stands.

With all 44 pairs cut to one size, 0 replicate at 600 tokens, 7 at 1,200, 35 at 2,200 and 42 at 3,500. With five times more text, 45 flags should have 3,500 tokens or more, 17 should have 2,200 to 3,499, and 12 fewer than that. The power check should therefore pass, but not by much.

**A warning about the likely result.** Where Gate A could see (1,200 tokens or more), 12 of 25 flags replicated against 21 of 25 planted pairs. If that rate holds, this test will fail too. The numbers are small and were looked at afterwards, so they change no mark.

## Alternative: a released SAE on a larger corpus

The closest match is EleutherAI's TopK SAE for the same model and layer (`sae-pythia-70m-deduped-32k`, layer 3: 32,768 latents, 16 active per token).

| | Same SAE, more text | Released SAE |
| --- | --- | --- |
| Question answered | Were these 74 flags wrong, or too rare? | Does the scan work on an SAE people use? |
| What changes | only the text | SAE, width, sparsity, text and flags |
| Known truth to check against | planted features | none: planted features are not in its dictionary |
| Scan rules | already frozen | chosen on our SAE; must be re-tested |
| Average tokens per latent in 3.3 million | about 25,800 | about 1,600 |
| Training | small: 1,600 steps of 2,048 tokens (3.3 million) | not stated; its sister release for `pythia-70m` reports 8.2 billion tokens ([arXiv:2611.00606](https://arxiv.org/abs/2611.00606)) |
| License | ours | none stated for this one; the `sae-pythia-70m-32k` version is MIT but uses a different model |

**More text is the cleaner test of why Gate A failed,** because one thing changes and there is truth to check against. **The released SAE is the better test of whether the method matters in practice,** because our SAE is small and its own features may be poorly formed. It cannot come first: without known truth, a failure there could not be explained. It would also need about 10 million tokens to match Gate A's average per latent, and about 50 million to match this test's.

**Recommended order:** this test, then a separate protocol for the released SAE with fresh flags. If this test fails, the released SAE is still worth one try, but as a new claim and not a rescue.
