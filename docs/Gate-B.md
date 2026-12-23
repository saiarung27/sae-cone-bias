# Gate B: how the items are made and scored

Fixed December 23, 2026, after Gate A passed and before any snippet was read. Marks, counts, prompt and judges are those of the [protocol](Released-SAE-protocol.md), section 8. This page only settles what that section left open.

| Left open | Fixed here |
| --- | --- |
| Which controls | The 60 controls drawn with the 60 chosen flags |
| Which latents are split into random halves | 20 of the 50 near misses |
| Token strength | The latent's activation; the larger one if both latents of a flag fire |
| Which side a token can go to | The side whose direction it is closer to, so no token is on both |
| "Closest to each direction" | Highest cosine with the direction from side A, after subtracting side B's mean |
| One per document | Counted per side |
| Snippet edges | Cut at the document's edge or the 128-token block's edge |
| A flag "coherent and different" | Yes to questions 1, 2 and 3 |
| When the test is void | If **either** judge says so for more than 4 of the 20 random-half items |

**Rules for the judges.** Muse and Claude each work in a fresh session with only the item files. No repo, no key, and no sight of the other's answers. The order can be worked out from this repo, so a session that can read the repo does not count. Each judge answers once.

The item files hold text from the Pile and stay out of the repo. Their SHA-256 sums are in `results/released_gate_b_manifest.json`.

```sh
python experiments/gate_b.py build
python experiments/gate_b.py score --muse muse.csv --claude claude.csv --sai sai.csv
```
