# The 2026 references, claim by claim

Checked on December 23, 2026 by an AI tool: title, authors and year against the arXiv record, and each claim against the paper's extracted full text. **No person has checked them yet.** Tick a row only after opening the paper yourself.

| Checked by a person | Reference | What our paper says it says | Where to look |
| --- | --- | --- | --- |
| [ ] | [Choi and Breiding, 2612.35140](https://arxiv.org/abs/2612.35140) | With known synthetic features, several methods merge or split features in nearly degenerate arrangements and report better-conditioned ones. How often this happens in trained networks is left open. | Abstract; section 6, first paragraph |
| [ ] | [Dorrell, 2606.02385](https://arxiv.org/abs/2606.02385) | A condition ties the angles of an optimal nonnegative L1 dictionary to how features fire together. Independent sparse features are stable at any angle. | Eq. (6) and "Intuition" under it |
| [ ] | [Plascencia, 2609.10299](https://arxiv.org/abs/2609.10299) | Good reconstruction with directions far from the true ones, on synthetic data. | Abstract |
| [ ] | [Korznikov et al., 2602.14111](https://arxiv.org/abs/2602.14111) | The same: 71% explained variance, but three of four SAE types recover 7 to 9% of true features. | Abstract; section 3.2 |
| [ ] | [Bal, 2607.12166](https://arxiv.org/abs/2607.12166) | Some latents match a feature's direction but never fire for it. | Abstract; section 6.3 |
| [ ] | [Vafaii et al., 2610.07389](https://arxiv.org/abs/2610.07389) | No learned encoder, recurrent inference, better dictionary recovery on synthetic data, with a growing advantage as features overlap more. | Abstract; section 4.1 |
| [ ] | [Bykov et al., 2612.12690](https://arxiv.org/abs/2612.12690) | PFAD fits several affine models to one unit. A high score does not establish several unrelated concepts. | Abstract; appendix F, "Affine expert class" |
| [ ] | [Zhang and Wang, 2610.30474](https://arxiv.org/abs/2610.30474) | Latents with the largest share of activation tend to be less interpretable and more redundant. | Abstract; section 5 |
| [ ] | [Jin et al., 2606.30609](https://arxiv.org/abs/2606.30609) | C2R penalizes similar latents for firing together and reports less absorption. | Abstract |
| [ ] | [Nelson et al., 2605.31245](https://arxiv.org/abs/2605.31245) | Changes to the architecture and training of TopK SAEs make dictionary and codes near-identifiable. | Abstract |

Li, 2611.00606, was removed. It does state the 8.2 billion training tokens of the released SAE, but it is a secondary source. The paper now cites the [model card](https://huggingface.co/EleutherAI/sae-pythia-70m-32k).
