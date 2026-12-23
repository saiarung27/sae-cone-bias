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

**Rules for the judges.** The two judges, an OpenAI model and Claude (see the notes for the change from Muse), each work in a fresh session with only the item files. No repo, no key, and no sight of the other's answers. The order can be worked out from this repo, so a session that can read the repo does not count. Each judge answers once.

The item files hold text from the Pile and stay out of the repo. Their SHA-256 sums are in `results/released_gate_b_manifest.json`.

```sh
python experiments/gate_b.py build
python experiments/gate_b.py score --openai openai-*.csv --claude claude-*.csv --sai sai.csv
```

## Notes made before scoring

Written December 23, 2026, after Muse's answers arrived and before they were matched to the key.

- **Line breaks look like slashes.** The item files print a line break as ` / ` and do not say so. In 32 of 280 sides, spread over 19 of 140 items, at least half of the marked tokens are line breaks. Muse called 26 of those sides "slash". This is a fault in the item files. They stay as they are, because the files were fixed before judging, and the result will also be shown without these 19 items. The verdict uses all 140, as fixed.
- **Memory counts as sight of the project.** The Claude judge needs a chat without memory of this project, such as an incognito chat.
- **Muse's first run is discarded, unscored.** Muse reported that its session opened only the item files, but that its runtime had loaded standing notes that mention this project and Gate A. They held no key and no item answers. The protocol asks for a fresh session without project context, so the run does not count. It was never matched to the key and will not be. The answers are kept in `results/released_gate_b_muse_discarded.csv` for the record.
- **Change to the protocol: an OpenAI model replaces Muse.** Sai decided this on December 23, 2026, because Muse's runtime loads project notes. No answers had been matched to the key. The files, prompt, marks and counts stay the same. The exact model name goes in the result. Any write-up must state this change.
- **Both judges get one part per message,** in one chat, with the same added request: read every snippet, do not use code, search or memory, and answer before seeing the next part. This avoids a judge skimming long files or sorting items with a script.
- **OpenAI judge: GPT 6.2, high, in an unpersonalized temporary chat.** Asked what it could see besides the message and the file, it named only an estimated location and the local time, and said no other project context was visible. It added that it counts clear grammatical and formatting functions as coherent patterns and allows occasional outliers.
- **Claude judge: Claude Opus 5.6, high, in an incognito chat.** Asked what it could see besides the message and the file, it answered "nothing", as reported by Sai. It is the same model that built the method, in a separate session with no memory of this project.
- **Sai's 20 items.** Rated blind: Sai said he had read neither judge's answers nor the items beforehand. He used a tap-through page with the same snippets and the same four questions. It told him that a lone ` / ` is often a line break, which the judges were not told. He gave no labels.
