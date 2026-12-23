# Prior art

Private draft, December 22, 2026. Claim wording is limited to the sentence in the next paragraph. No claim to be first is made.

**No published post-hoc correction of decoder *angles* was found.** The shorter wording, "no published post-hoc correction", would be false: decoders of finished SAEs have been fine-tuned since 2024, for a different fault. Most of the theory in this repo is also known mathematics that we checked by machine in a special case.

## What is already known

### A wider cone always fits

This is not our result. [Donoho and Stodden 2003](https://proceedings.neurips.cc/paper_files/paper/2003/hash/1843e35d41ccf6e63273495ba42df3c1-Abstract.html) state it for nonnegative matrix factorization (NMF): a cone that holds the data can always be enlarged, and the larger cone gives another valid factorization, so nonnegative strengths alone do not fix the directions. They prove uniqueness under conditions that include separability, meaning that each part shows up alone somewhere. They give no method to tighten a cone. Our theorem `relu_orthogonal_perfect` is a two-feature SAE version of their point, and `tight_cone_recovers` is a two-ray version of recovery from extreme rays.

### Shrinking a cone onto the data

The closest method is from NMF. [Nguyen and Pimentel-Alarcón 2025](https://doi.org/10.48550/arXiv.2512.07879), a preprint, propose Cone Collapse. It starts from the whole nonnegative orthant, tilts rays toward the data mean, prunes redundant ones, and is proved to return the minimal cone for clean data. Minimum-volume NMF follows the same idea with a volume penalty, and [Barbarino, Gillis and Saha 2025](https://doi.org/10.48550/arXiv.2511.04291) prove that it recovers the true factors despite noise if the data are scattered widely enough. **Our "cone tightening" belongs to this family and should be presented that way.** Neither paper treats SAEs, overcomplete dictionaries with thousands of directions, or language-model activations.

### SAEs report the wrong geometry

[Choi and Breiding 2026](https://doi.org/10.48550/arXiv.2612.35140) ask our starting question. With known synthetic features, several discovery methods merge or split features that are nearly dependent and report better-conditioned arrangements than the true ones, even when training starts from the truth. They link this to a term in the reconstruction loss, for a simplified linear encoder. They leave the frequency of these errors in trained networks open and offer no correction. [Dorrell 2026](https://doi.org/10.48550/arXiv.2606.02385) derives conditions that any optimal nonnegative dictionary with an L1 penalty must meet, which tie the angles between directions to how the features fire together. He uses them to explain splitting and absorption and to diagnose SAEs, not to repair them. Our `l1_true_le` and `l1_strict` are small cases in the same territory.

### Merged and composite latents

Merging is well documented, with several causes. [Chanin et al. 2024](https://doi.org/10.48550/arXiv.2409.14507) show that sparsity rewards folding a parent feature into its child's direction, with a proof; our `composite_cheaper` restates that pressure. [Chanin, Dulka and Garriga-Alonso 2025](https://doi.org/10.48550/arXiv.2505.11756) show that an SAE that is too narrow mixes correlated features because of the reconstruction loss, and [Chanin and Garriga-Alonso 2025](https://doi.org/10.48550/arXiv.2508.16560) show the same when too few latents may fire. In a grid of synthetic runs, [Plascencia 2026](https://doi.org/10.48550/arXiv.2609.10299) finds near-perfect reconstruction with directions far from the truth, and no merges at all, a warning that theory about optimal dictionaries may not describe trained ones.

### Taking latents apart after training

[Leask et al. 2025](https://doi.org/10.48550/arXiv.2502.04878) are the closest on this point. Their meta-SAEs, trained on the decoder directions of a finished SAE, break latents into more basic ones. They use the decoder alone, not the tokens on which a latent fires, and they have no known truth to compare with. Our scan uses the tokens and is tested on planted pairs.

## Fixes that change training

[OrtSAE](https://doi.org/10.48550/arXiv.2509.22033) (Korznikov et al. 2025) penalizes similar decoder directions. [C2R](https://doi.org/10.48550/arXiv.2606.30609) (Jin et al. 2026) penalizes similar latents for sharing a feature across samples, and [Matryoshka SAEs](https://doi.org/10.48550/arXiv.2503.17547) (Bussmann et al. 2025) train nested dictionaries. All three report less absorption, and all three need a new SAE.

The first two treat similarity between directions mainly as a fault. OrtSAE brings nearest-neighbour similarity close to that of random directions. If two real features *are* similar, that pushes the reported angle further from the truth. This is our inference; we have not tested it, and none of the three papers measures angles against known ones.

Other work seeks stable dictionaries. [Nelson, Karaletsos and Locatello 2026](https://doi.org/10.48550/arXiv.2605.31245) prove when codes are nearly identifiable and change training to get there. [Fel et al. 2025](https://doi.org/10.48550/arXiv.2502.12892) (not read in full) keep directions inside the convex hull of the data, a constraint related to a tight cone.

## Fixes after training

[Wright and Sharkey 2024](https://www.lesswrong.com/posts/3JuSjTZyMzaSeTxKk/addressing-feature-suppression-in-saes) fine-tune a finished SAE without the sparsity penalty, to undo the shrinking of feature strengths. One variant freezes the encoder and lets decoder directions rotate; they stay close to where they were (mean cosine 0.983). The post does not discuss angles between features or whether the rotated directions are more correct. [Ge et al. 2024](https://doi.org/10.48550/arXiv.2405.13868) (not read in full) use a similar step, and options for it exist in public SAE training code.

**This baseline has since been run.** On planted pairs, decoder fine-tuning hardly changed the angles (45 of 128 pairs right, 44 before), against 115 for ours. Two-group clustering of the whitened tokens reached 95, too close for ours to pass its final test. See the end of [Results](Results.md).

## Code search

GitHub code and repository search, December 22, 2026:

| Query | Result |
| --- | --- |
| "cone tightening" | 26 files; the 8 seen are not about SAEs |
| "decoder angle correction" | none |
| "simplicial cone", "minimum volume" or "two rays", each with "sparse autoencoder" (Python) | none |
| "angle bias" with "sparse autoencoder" | 3 files, all paper listings |
| post-hoc with SAE decoder terms | thousands of loose matches; the 8 seen are not such a method |
| decoder fine-tuning options | present in SAELens forks and `dictionary_learning` |

The closest repositories opened were `soar-eleuther-i6-hierarchy/metrics`, which measures absorption and splitting, and `SauersML/Manifold-SAE`, which trains a new kind of SAE. Neither corrects a finished one. Search shows only indexed public code, and only the first hits of large result sets were looked at.

## What seems to be left for us

Each item means "not found in this search", not "new":

1. Estimating the two directions behind a latent of a **finished** SAE from the tokens on which it fires, with no retraining.
2. Measuring the angle error against **known** pairs planted in real language-model activations.
3. A blind scan with rules frozen in advance, reported with its failures on real features.
4. Machine-checked proofs of the two-feature statements. The statements themselves are largely known.

## Coverage

The papers cited here were read from their extracted full text: abstract, method and main results, plus a search of the whole text for post-training fixes and angle claims. Proofs and appendices were not checked line by line. Donoho and Stodden and the Wright and Sharkey post came through an automatic account of the full text, so check exact wording there before quoting. Not covered: non-English work, patents, a systematic search of OpenReview or LessWrong, and classical dictionary learning such as K-SVD, which re-estimates one direction at a time from the samples that use it and should be read before any paper.

**Update, December 23, 2026.** For the paper, a second search was made and Fel et al., Ge et al. and the K-SVD update step were read through extracted text or an automatic account. The fuller comparison, with newer work, is in section 6 of the [paper](../paper/paper.pdf). No post-hoc correction of decoder angles was found in this search either.
