# Release record

Second draft, December 23, 2026. The repository was made public the same day. The paper has no DOI and is not on Zenodo.

| Item | State |
| --- | --- |
| Primary claim | Neither goal was met: no clear lead over whitened two-group clustering on planted pairs (15.6 points, 20 needed), and no evidence that flagged latents of a released SAE merge two features (gap over controls 10 points, 30 needed). |
| Excluded claims | That the wide-cone problem is new; that real SAE latents never merge features; that no better correction exists; anything beyond Pythia-70m, layer 3 and TopK SAEs. |
| Numbers | Main tables recounted from `results/` on December 23. Three wordings in older notes were found too loose and are put right in the paper: the median token count of the flags (874, counting the smaller latent of a linked flag), the good-looking counts at 0.95 with frequent co-firing (the method falls back to the plain average), and the two-group test (useful on planted singles, not on real latents). |
| Lean | `lake build` passes; eight theorems, three standard axioms. **Not reviewed line by line by a person.** |
| References | 33 cited. The arXiv entries and the K-SVD paper match their records by title, authors and year, checked by machine; the three LessWrong posts and the NeurIPS 2003 paper were checked on their pages. **Checked by a person: 0 of 33.** The ten from 2026 were also checked claim by claim against their full text; see [REFERENCES-2026.md](REFERENCES-2026.md). |
| Prior art | Searched December 22 and 23. Closest: Choi and Breiding, arXiv:2612.35140, posted December 21. Not covered: OpenReview, LessWrong (systematically), patents, other languages. |
| Reproduction | Seed 4 scan and pilot repeated from a fresh clone on the same machine. Seeds 5 and 6 and all tests on real latents were run once. |
| AI use | The paper states the extent of AI use. The Zenodo description names the tools, their purpose and the parts affected, as [Zenodo asks](https://support.zenodo.org/help/en-gb/13/227). |
| Changes after review | Proposition 1 no longer carries a claim about gradients; the released SAE is cited to its model card, whose statement on MLP outputs is now addressed with a measurement; the description of Ge et al. is more exact; five sentences on 2026 papers reworded. No result changed. |
| Talk test | **Open.** The author explains the result to someone without AI help. |
| Repository | Public, so the commits in Table 1 can be checked. No secrets or personal e-mail addresses found in tracked files; all commits use the GitHub no-reply address. |
| License | Proposed: CC BY 4.0 for the paper, MIT for the code. Not decided. |
| Destination | Proposed: Zenodo, preprint, version 1.0.0. |
| Approval | **Open.** Needs the author's yes to this PDF. |

## Zenodo description (proposed)

This preprint reports a negative result. We tried to correct the angles between the decoder directions of trained sparse autoencoders (SAEs), using only the tokens on which each latent fires, and to use the same idea to find latents that merge two features. On 128 pairs of known directions planted in Pythia-70m activations, the trained SAE gets the similarity right for 44, decoder fine-tuning for 45, standard whitened clustering for 95 and our correction for 115. The lead over clustering missed the margin fixed beforehand. On a released SAE, the splits we flagged were stable on new text more often than controls (116 of 150 against 72 of 150), but two AI judges saw two meanings nearly as often in the controls (34 of 60) as in the flagged latents (40 of 60). The paper lists every test, the changes to the protocols, and advice for others who want to try this. It has not been peer reviewed.

AI use: Claude (Anthropic) proposed much of the method, wrote the code and Lean proofs, ran the experiments, searched the literature and drafted the text. The assistant Muse commented on protocols. GPT 6.2 (OpenAI) and Claude Opus 5.6 served as judges in one test. The author chose the question, set the constraints, approved or amended the main protocols, rated 20 items by hand and takes responsibility for the content.

Keywords: sparse autoencoders, mechanistic interpretability, negative results, dictionary learning, Lean 4
