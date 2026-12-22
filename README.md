# Couplet · One prompt, two poetry models

I gave **GPT 6.3 Astra** at **persistent effort** and **Claude Opus 5.6** at **high effort** the same request in separate sessions, with access to the same AMD Radeon RX 7600.

> write some poetry and train a 600k parameter moedl on it

![GPT 6.3 Astra built River with persistent effort. Claude Opus 5.6 built Poet with high effort.](experiment/builders.svg)

Each assistant wrote its own poems, designed a small Transformer, trained it from scratch and picked a checkpoint. The effort settings belong to the assistants. The two tiny models that came out of those sessions are **River** and **Poet**.

[What Astra built](astra/) · [What Opus built](opus/) · [Training decisions](experiment/decisions.md) · [Try the blind reading](experiment/blind.md) · [All scores](experiment/) · [Poet investigation](investigation/) · [Hugging Face weights](https://huggingface.co/splatwoomy/couplet)

## From the prompt to the first completed answer

| First build | GPT 6.3 Astra · River | Claude Opus 5.6 · Poet |
| --- | ---: | ---: |
| First visible update | 4.950 s | 2.795 s |
| **Elapsed time** | **39m 36s** | **10m 04s** |
| Full training loop for the judged model | 30.22 s | 106 s |
| Assistant output tokens | 75,909 | 27,502 |
| Input + output excluding cache reads | 257,438 | 84,598 |
| Total including repeated cache reads | 12,396,183 | 835,625 |
| Prompt, progress and final answer | [Read Astra’s trace](astra/trace.md) | [Read Opus’s trace](opus/trace.md) |

Both clocks include writing the poems, setup, experiments and checks. Astra also built an offline reader and trained a second model. Each follow-up happened inside the original run. The [time and token breakdown](experiment/usage.md) separates cached input from new work and counts the predictions each tiny model trained on.

## What they did differently

| Decision | GPT 6.3 Astra · persistent effort | Claude Opus 5.6 · high effort |
| --- | --- | --- |
| Model | **River** · 600,000 parameters | **Poet** · 598,400 parameters |
| Poetry | [128 poems about a river crossing](astra/tidebook.txt) | [98 poems in four collections](opus/poems/) |
| Training text | 112 book poems plus 18,928 distinct variations by the selected epoch | 88 poems, including their titles, with 36,205 encoded characters |
| Additional structure | [64 short forms](astra/tide_tables.txt) and [98 groups of related words](astra/families.txt) | Randomly reordered poems and sampled character windows |
| Prediction unit | 987 tokens covering words, punctuation, line breaks and controls | 60 characters covering letters, punctuation and separators |
| Transformer | 2 layers, 5 heads, width 160 | 3 layers, 4 heads, width 128 |
| Selected weights | [Epoch 13 of 22](astra/river.pt) | [Step 1,000 of 2,000](opus/poet.pt) |
| Also included | [Independent book-only run](astra/book_only/) | [Final step from the same run](opus/poet_last.pt) |

Astra built a way to make many related poems from a small vocabulary. Opus gave its network the harder job of learning spelling, words and sentences one character at a time. The [training notes](experiment/decisions.md) show how each approach shaped the text the model saw, with the original logs and checkpoint selection curves.

**Want to be the judge?** [Read the ten anonymous pairs](experiment/blind.md) and reveal each result when you’re ready. No installation needed. The next section gives away the first pair.

## Read the first pair

Both models were given **The first snow**. Here are the unedited samples from round one, including the supplied words.

| River · built by GPT 6.3 Astra | Poet · built by Claude Opus 5.6 |
| --- | --- |
| **The first snow** goes out by the river.<br>the moon comes in<br>on the last boat.<br><br>there is room for a little bell. | **The first snow** of the stood more.<br>He steep has nothing to have me.<br>He winds told like to of the hand,<br>and do nothing I set in the wall. |

A separate **GPT 6.3 Astra** session at **medium effort** rated ten anonymous pairs. It gave River **5.1/7** on average and Poet **1.4/7**. River received the higher score in all ten rounds. [Read the original input](duel/eval/blind.json) or [inspect the scores and comments](experiment/).

**A catch in that first poem** — the line “on the last boat.” occurs 331 times in River’s training data. Across all ten rounds, 18 of River’s 29 nonblank lines after the opening line already appeared in its training texts. For Poet the count was 0 of 30. [Inspect every match](experiment/line-overlap.json).

This is one comparison of two finished generators. The training sets, units of prediction and sampling rules differ. Astra also designed the comparison and supplied the judge, and the two assistants used different effort settings. Ten scores from one judge cannot settle which assistant is better at building models or isolate the effect of effort.

## Why did Poet score so low?

**Poet’s own generator reproduced all ten graded excerpts.** A second run of the original trainer showed the same pattern of overfitting. The [follow-up investigation](investigation/) found no evidence of deliberate underperformance.

GPT 6.3 Astra ran eight controlled training experiments using Poet’s architecture. Adding River’s short forms helped the network predict new examples of those forms but hurt its predictions on held-out poems from the source book. This happened in all four paired comparisons.

There was also room to improve Poet without retraining. On 20 fresh openings, using the final checkpoint, a lower temperature and a space after the prompt closed 48–54% of the gap to River on two measures of word predictability. Repeated three-word sequences rose from 3 to 18 excerpts out of 160. The original poetry grades stand.

[Read the findings and methods](investigation/README.md) · [Download the interactive report (ZIP)](https://github.com/skysplatwoomy/couplet/raw/refs/heads/main/investigation/couplet-reader.zip) · [Browse 4,800 new continuations](investigation/results/) · [Inspect the ten follow-up checkpoints](investigation/checkpoints/)

Unzip the download and open `report.html` in a browser to compare the same opening and seed side by side, with lines found in training highlighted. It works offline.

## Try it locally

The checkpoints are in this repository. A CPU is enough. These commands use Python 3.13 and [uv](https://docs.astral.sh/uv/) on Linux.

```bash
git clone https://github.com/skysplatwoomy/couplet.git
cd couplet
uv venv --python 3.13
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
uv pip install -r requirements.txt
.venv/bin/python compare.py "The first snow" --seed 878007874
.venv/bin/python -m duel.server
```

Open [the playground](http://127.0.0.1:8792/) to try a new line, pass one model’s ending to the other, or browse the [scorecard](http://127.0.0.1:8792/#scores). The app runs on the local computer. All ratings are saved. No API key or live judge is involved. Stop it with Ctrl+C.

## Inspect or repeat the experiment

- [Training recipes and decisions](experiment/decisions.md) include the commands for both original runs, the extra checkpoints and important limits on reproducibility.
- [Astra’s exported text](astra/data/) contains the book splits and every short variation. [Opus’s export](opus/data/poems.jsonl) marks the split of every poem. Both builders’ original source texts are included too.
- [Evaluation material](duel/eval/) includes the anonymous pairs, side assignments, seeds, rubric and judge’s returned ratings. [The full report](duel/public/results.json) joins them with the checkpoint hashes.
- [The playground](duel/) and [verification utilities](tools/) were added after training. The two original training scripts are separate and unchanged. The shared package adds imports and weight loading for the paired demo.

```bash
.venv/bin/python -m tools.verify
.venv/bin/python astra/verify.py --audit
.venv/bin/python investigation/verify.py
```

The first command reconstructs the text exports, checks the timing and token counts, verifies the four original checkpoints, replays all twenty samples and recomputes the scores. The second runs the additional River tests, including a 384-poem repetition audit. The third checks the follow-up weights and rebuilds the measurements and reader in memory or temporary files. Different math libraries can cause sampling to diverge even with a fixed seed.

## Sharing and reuse

The [MIT license](LICENSE) covers the project code, original poetry, generated training texts, model weights and evaluation material. The bundled [DM Sans](duel/public/dm-sans-license.txt) and [Newsreader](duel/public/newsreader-license.txt) fonts keep their SIL Open Font Licenses.
