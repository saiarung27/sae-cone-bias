# The blind scan on a released SAE: protocol

**FROZEN December 22, 2026, approved by Sai the same day.** The run code is `experiments/released.py`, committed with this file. No real latent of this SAE had been scanned or split at that point. Marks, rules, text and counts are unchanged from the approved draft; only section 10 (measured cost) and the last line of section 11 are new.

**New claim, not a rescue.** The 74 flags from our own small SAE failed twice and stay parked. Nothing here reopens them.

**Claim under test.** In a widely available, well-trained SAE, the frozen blind scan finds latents that mix two features. The two directions it reports hold up on text it has not seen, and they stand for two readable meanings.

## 1. Which SAE

| | **EleutherAI Pythia-70m** | EleutherAI, deduped | Lawson Pythia-70m-deduped | OpenAI GPT-2 small v5 | GPT-2 small res-jb | Gemma Scope 2, 270M |
| --- | --- | --- | --- | --- | --- | --- |
| Layer (counted from 0) | 3, residual | 3 | 3 | 7, `resid_post` | 8, `resid_pre` | 4 depths, residual |
| Latents, type | 32,768 TopK 16 | 32,768 TopK 16 | 32,768 TopK 32 | 32,768 TopK 32 | 24,576 ReLU + L1 | 16k to 1M, JumpReLU |
| Training tokens | 8.2 billion | not stated | over 1 billion | not found | 300 million | not checked |
| License, SAE / model | **MIT / Apache-2.0** | none / Apache-2.0 | MIT / Apache-2.0 | MIT / MIT | MIT / MIT | CC BY 4.0 / Gemma terms, **gated** |
| Unexplained variance, measured | **5.9%** | not measured | 17.6% | 14.7% | not measured | not measured |
| Never fired in 304,800 tokens | 2,068 | not measured | **22,322** | 684 | not measured | not measured |
| Model speed, 2 cores | 5,500 tokens/s | same model size | 5,600 | **1,250** | same model as OpenAI's | not measured |

Unexplained variance is measured in each SAE's own input scale, so it compares SAEs only roughly.

**Recommended: `EleutherAI/sae-pythia-70m-32k`, `layers.3`** (weights sha256 `1e536efc...f1d596`).

- It has the best fit, few dead latents, a clear license and the most training text. It is about 2,500 times our SAE's 3.3 million tokens.
- It is TopK, the type our theorems cover. With an L1 penalty (res-jb) the theorems do not predict the same bias.
- Lawson's SAE matches our exact model, but two thirds of its latents never fired.
- OpenAI's is good and better known. It costs over four times the compute per token, so it is the natural second SAE after a pass.
- Gemma 3 needs an account and acceptance of Google's terms.

**Two things to know.** The model is Pythia-70m, not the deduped version we used before. The card describes the SAEs as trained on MLP outputs, but the release has separate residual, MLP and attention folders, and `layers.3` rebuilds the layer 3 residual stream (5.9% unexplained, against 18.7% for layer 2).

## 2. What was tested before writing this

`experiments/released_pilot.py`, planted features only, on 1.27 million tokens that will not be used again. Planted directions were added to rare live latents ("hosts"), chosen because they fire for those directions. The script gave identical results when rerun. A first attempt used dead latents, which fired for only 5 to 11% of planted tokens, so it was dropped.

With 3,000 tokens per side and the scan rules exactly as frozen in `e4d16c3`:

| | Flagged | Replicate on the other side | Replicate and pass A2 |
| --- | ---: | ---: | ---: |
| Planted pairs, similarity 0.5, 0.8, 0.9 | 68 of 70 | 68 of 70 | 65 of 70 |
| Single features | 0 of 24 | 3 of 24 | 1 of 24 |

So the rules carry over without change, and 3,000 tokens per side is enough. Storing activations in half precision changed no verdict (94 of 94).

## 3. Text

- **Source:** the test split of `monology/pile-uncopyrighted` (revision `3be90335b66f`), the Pile without Books3, BookCorpus2, OpenSubtitles, YouTube subtitles and OpenWebText2. License "other". The SAE was trained on the Pile's training split. No text goes in the repo.
- Documents are cut to 6,000 characters and read in order; the first position of each 128-token block is dropped.

| Part | Documents | Tokens | Use |
| --- | --- | ---: | --- |
| Pilot | 0 to 1,948 | 1.27 million | used, never again |
| Validity | next, about 1,950 | 1.27 million | planted features only |
| Side A | next, about 9,700 | 6.35 million | the scan |
| Side B | next, about 9,700 | 6.35 million | the test |

**Side B is not collected until the flags and controls from side A are committed.**

## 4. Which latents

Only latents with at least 3,000 tokens on side A are scanned, about 5,500 of 32,768 (17%). **The method abstains on the rest, and any claim covers only these.** Each is cut at random to exactly 3,000 tokens per side, so flags and controls have equal counts by construction. A chosen latent with under 3,000 tokens on side B fails and stays in the denominator.

## 5. Order of work, each step committed before the next

1. Protocol, code and judge prompts.
2. **Validity on planted features.** If it fails, stop: nothing real is opened.
3. Scan side A with the frozen rules. Commit the flags and controls.
4. Collect side B. Run Gate A once.
5. Only if Gate A passes: Gate B once.

## 6. Validity check (fresh hosts, fresh text)

| Check, at 3,000 tokens per side | Mark |
| --- | --- |
| 72 planted pairs: flagged by the scan | at least 80% (58) |
| 72 planted pairs: replicate and pass A2 | at least 80% (58) |
| 48 single features: flagged | at most 5% (2) |
| 48 single features: replicate and pass A2 | at most 10% (4) |

Planted features stay out of sides A and B, so they cannot create false flags.

## 7. Gate A: do the reported directions hold up on new text?

- **Tested flags:** all of them, or 150 picked at random with a fixed seed if there are more. **Fewer than 40 flags is a fail**: the scan then finds too little to be useful.
- **Controls:** one per flag, picked at random from scanned latents with `lam / lam2` below 1.3 on side A, force-split by the same code.
- **Replication:** the correction is run from scratch on side B. Both directions must be within 15 degrees of those from side A, and the similarities within 0.1. This is a stricter question than before: it tests the directions first reported, not just agreement between two later halves.
- **A2:** on side B, the two-group evidence must beat at least 190 of 200 one-group clouds with real background noise, with the exact early stop.

| Pass mark (all four needed) | |
| --- | --- |
| Flags that replicate | at least 60% |
| Flags that replicate and pass A2 | at least 60% |
| Replication, flags above controls | at least 20 points |
| Both tests, flags above controls | at least 20 points |

Reported without a mark: 50 near misses (`lam / lam2` of 1.3 or more, not flagged), to show whether the flags add anything beyond a dominant direction; single and linked flags separately; results by reported similarity (under 0.7, 0.7 to 0.85, over 0.85).

## 8. Gate B: do the two sides mean two things?

- **Items:** 60 of the tested flags and 60 of their controls, picked at random whether or not they passed Gate A, plus 20 latents split into random halves. Shuffled, sides in random order.
- **Snippets:** ten per side from side B, at most one per document, 12 tokens before and 6 after, firing token marked. They are the tokens closest to each direction from side A, among those of above-median strength.
- **Judges:** Muse and Claude, each in a fresh session with no repo, no key and no sight of the other's answers. Sai rates 20 random items blind. The session that built the method does not judge.

**Prompt, frozen with this protocol:**

> Each item has two lists of text snippets, side 1 and side 2. In each snippet one token is marked with [[ ]]. For each side, write in at most eight words what the marked tokens have in common, or "nothing clear". Then answer yes or no: (1) Is side 1 one coherent meaning? (2) Is side 2 one coherent meaning? (3) Are the two meanings different? (4) Are they related? Judge only from the snippets. Many items may have no clear pattern; say so when that is the case. Do not guess how the items were made.

| Pass mark (both needed) | |
| --- | --- |
| Flags coherent on both sides and different, by both judges | at least 50% (30 of 60) |
| Above the controls | at least 30 points |

Void if more than 20% of the random-half items are called coherent and different. Agreement between judges (Cohen's kappa) is reported.

## 9. Kill criterion

| Outcome | Consequence |
| --- | --- |
| Validity fails | Stop. Real latents stay unopened. Lane parked as "cannot tell". |
| Fewer than 40 flags, or Gate A fails | **The real-feature claim is closed.** No third SAE, no second try. |
| Gate A passes, Gate B fails or is void | Only "stable splits" may be claimed, not "two meanings". Lane parked. |
| Both pass | Sai decides on the next step. Nothing is published. |

Each step runs once. A crash may be resumed, since every item has its own seed; nothing may be re-run with changed settings. No rule, mark or item list changes after side A is scanned. Every result goes in the README, failures included.

**Not a gate: steering.** The plan suggested checking that steering with a corrected direction changes the output "the expected way". There is no agreed expected effect to score, so it would add a loose way to pass. It gets its own protocol after a pass.

## 10. Cost ($0, CPU only)

Measured on 2 cores, at the full size of the largest steps, on repeated pilot text and made-up groups, so no real latent was split:

| Step | Time | Peak RAM |
| --- | ---: | ---: |
| Tokenizing one side (50,000 blocks) | 17 s | 0.6 GB |
| Activations and encoding, one side | about 49 min (2,159 tokens/s) | **3.3 GB** |
| Background on 6.35 million tokens | 3 min | 2.3 GB |
| Token lists for all latents | 16 s | 1.6 GB |
| Scan evidence for 5,511 groups | 7 min | 1.5 GB |
| Validity, whole step (rehearsal) | 28 min | 3.3 GB |

- **RAM:** the highest peak is 3.3 GB, under the 7.8 GB limit. Peaks count private memory; pages of files read from disk are left out, since the system can drop them.
- **Expected total:** about 28 min for validity, 1 hour for side A, and 1 to 2 hours for side B and Gate A.
- **Disk:** about 7 GB per side. Side A's activations are deleted before side B is collected.
- **Rehearsal:** the whole pipeline was run once on pilot text with planted hosts only. Validity step: 66 of 72 pairs flagged, 66 passed both tests, 0 of 48 singles flagged or passed both. Gate step: 64 of 66 flags and 0 of 32 controls passed both. A run stopped partway and resumed gave identical rows (114 of 114). These numbers check the code; they are not evidence, because that text had already been used.

## 11. What a pass would not show

- That the corrected angles are numerically right: no true angle is known for real features.
- Anything about the 83% of latents with too few tokens, other layers, or other SAEs.
- That planted features are as hard as real ones. They are cleaner, so the validity check is a best case.
- That this beats other post-training fixes. Fine-tuning the decoder of a finished SAE is a known one ([Prior art](Prior-art.md)), and it has not been compared here.
