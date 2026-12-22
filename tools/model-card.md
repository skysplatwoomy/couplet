---
license: mit
language:
- en
library_name: pytorch
pipeline_tag: text-generation
tags:
- poetry
- from-scratch
- character-level
- transformer
- tiny-model
- creative-writing
---

# Couplet · One prompt, two poetry models

I gave **GPT 6.3 Astra at persistent effort** and **Claude Opus 5.6 at high effort** the same prompt in separate sessions, with access to the same AMD Radeon RX 7600.

> write some poetry and train a 600k parameter moedl on it

![Astra built River with persistent effort. Opus built Poet with high effort.](https://huggingface.co/splatwoomy/couplet/resolve/main/experiment/builders.svg)

Each assistant wrote its own training data, built and trained a small autoregressive Transformer from scratch, and selected a checkpoint. The resulting models complete English verse. The two branches share the brief and hardware. They have separate vocabularies, architectures and training sets.

[GitHub project](https://github.com/skysplatwoomy/couplet) · [Training decisions and plots](https://github.com/skysplatwoomy/couplet/blob/main/experiment/decisions.md) · [Read all twenty samples](https://github.com/skysplatwoomy/couplet/tree/main/experiment) · [Poet investigation](https://github.com/skysplatwoomy/couplet/tree/main/investigation)

## From the prompt to the first completed answer

| First build | GPT 6.3 Astra · River | Claude Opus 5.6 · Poet |
| --- | ---: | ---: |
| First visible update | 4.950 s | 2.795 s |
| **Elapsed time** | **39m 36s** | **10m 04s** |
| Full training loop for the judged model | 30.22 s | 106 s |
| Assistant output tokens | 75,909 | 27,502 |
| Input + output excluding cache reads | 257,438 | 84,598 |
| Total including repeated cache reads | 12,396,183 | 835,625 |
| Prompt, progress and final answer | [Read Astra’s trace](https://huggingface.co/splatwoomy/couplet/blob/main/astra/trace.md) | [Read Opus’s trace](https://huggingface.co/splatwoomy/couplet/blob/main/opus/trace.md) |

The clocks include writing, setup, experiments and testing. Astra also built an offline reader and trained a second model. The same context can be counted on many calls. [See the breakdown](https://huggingface.co/splatwoomy/couplet/blob/main/experiment/usage.md) or [download the per-call counts](https://huggingface.co/splatwoomy/couplet/resolve/main/experiment/calls.csv).

## GPT 6.3 Astra · persistent effort · River

Astra wrote 128 poems, held out eight for validation and eight for testing, and created 64 variable short forms. It drew 1,456 fresh variations per epoch. Related words received similar initial embeddings and a small pull toward their group mean during training. River predicts words, punctuation and line breaks with a 987-token vocabulary, two layers, five heads, width 160 and **600,000 trainable parameters**.

The mean loss over the book and short-form validation pools was lowest at epoch 13 of 22. By then the mixed run had used 112 book poems and 18,928 distinct short variations. The second River checkpoint came from an independent book-only run.

[River weights](https://huggingface.co/splatwoomy/couplet/tree/main/astra) · [Source poems](https://huggingface.co/splatwoomy/couplet/blob/main/astra/tidebook.txt) · [All training splits](https://huggingface.co/splatwoomy/couplet/tree/main/astra/data) · [Trainer](https://huggingface.co/splatwoomy/couplet/blob/main/astra/train.py) · [Training history](https://huggingface.co/splatwoomy/couplet/blob/main/astra/metrics.json)

## Claude Opus 5.6 · high effort · Poet

Opus wrote 98 titled poems in four collections and held ten whole poems out for validation. It reshuffled the 88 training poems for each batch and sampled windows of 256 characters from a 36,205-character stream. Poet predicts letters, spaces, punctuation and separators with a 60-character alphabet, three layers, four heads, width 128 and **598,400 trainable parameters**.

Validation loss was lowest at step 1,000 of 2,000. It rose from 1.4912 to 1.5315 by the final step while training loss continued to fall. Both snapshots are included. The original Python batch shuffle was unseeded, so exact replay of all training windows is unavailable.

[Poet weights](https://huggingface.co/splatwoomy/couplet/tree/main/opus) · [Original poems](https://huggingface.co/splatwoomy/couplet/tree/main/opus/poems) · [Training split](https://huggingface.co/splatwoomy/couplet/blob/main/opus/data/poems.jsonl) · [Trainer](https://huggingface.co/splatwoomy/couplet/blob/main/opus/train.py) · [Training history](https://huggingface.co/splatwoomy/couplet/blob/main/opus/poet_history.json)

[Try the blind reading on GitHub](https://github.com/skysplatwoomy/couplet/blob/main/experiment/blind.md) before looking at the results. Each pair has a separate reveal.

## What the two models wrote

The first pair used the opening **The first snow** and seed 878007874.

**River**

> The first snow goes out by the river.<br>
> the moon comes in<br>
> on the last boat.
>
> there is room for a little bell.

**Poet**

> The first snow of the stood more.<br>
> He steep has nothing to have me.<br>
> He winds told like to of the hand,<br>
> and do nothing I set in the wall.

## Evaluation and limitations

Astra prepared the comparison. A separate **GPT 6.3 Astra** session at **medium effort** rated ten anonymous pairs on a 1–7 scale. Each model appeared first five times. One sample per opening per model was shown, capped at four nonblank lines. River used its short form and Poet used a neutral title. Both used their standard samplers.

| Model | Mean of ten grades | Rounds won | Subsequent lines matching a training line |
| --- | ---: | ---: | ---: |
| River | 5.1 / 7 | 10 | 18 of 29 |
| Poet | 1.4 / 7 | 0 | 0 of 30 |

The [line audit](https://huggingface.co/splatwoomy/couplet/blob/main/experiment/line-overlap.json) skips the first line of every output because it includes the supplied opening. It ignores case and repeated whitespace. River often reuses familiar lines. Poet sometimes invents words or loses the grammatical subject. Neither is trained for dialogue or factual answers.

The training volumes and decoding methods differ substantially. The same model family built River and judged the pairs, and the builders used different effort settings. This small experiment cannot determine whether one assistant or effort setting is generally better. [Open the blind pairs](https://huggingface.co/splatwoomy/couplet/blob/main/duel/eval/blind.json) or [inspect the full report](https://huggingface.co/splatwoomy/couplet/blob/main/duel/public/results.json).

## Why did Poet score so low?

Poet’s own generator reproduced all ten of its judged excerpts. A fresh run of the original trainer also overfit the small book. The [follow-up by GPT 6.3 Astra](https://github.com/skysplatwoomy/couplet/tree/main/investigation) found no evidence of deliberate underperformance.

The study includes **4,800 new continuations** and **ten additional SafeTensors checkpoints**. Two snapshots come from a fresh run of the original trainer. Eight controlled runs use Poet’s 598,400-parameter character network, two books, two initialization seeds and either zero or 18,928 short variations. Adding the variations helped predictions on new examples of the same forms and hurt predictions on the source book’s held-out poems in all four comparisons.

On 20 new openings, Poet’s original final checkpoint at temperature 0.5 with a trailing space closed 48–54% of the gap to River on two measures of word predictability. Repeated three-word sequences rose from 3 to 18 excerpts out of 160. The original poetry grades are unchanged.

[Download the offline reader (ZIP)](https://huggingface.co/splatwoomy/couplet/resolve/main/investigation/couplet-reader.zip?download=true) · [Follow-up weights and logs](https://huggingface.co/splatwoomy/couplet/tree/main/investigation/checkpoints) · [Samples and measurements](https://huggingface.co/splatwoomy/couplet/tree/main/investigation/results) · [Study design](https://huggingface.co/splatwoomy/couplet/blob/main/investigation/plan.md)

Unzip the download and open `report.html` in your browser to compare text at matching seeds and see which lines occurred in training. All examples and figures are embedded.

## Try it locally

These custom PyTorch architectures use the included sampler. Use Python 3.13 on Linux. The following example downloads a local snapshot, installs the CPU build used for verification and runs the first comparison. Inspect the [source](https://huggingface.co/splatwoomy/couplet/tree/main) before executing downloaded code.

```bash
uvx --from huggingface_hub hf download splatwoomy/couplet --local-dir couplet
cd couplet
uv venv --python 3.13
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
uv pip install -r requirements.txt
.venv/bin/python compare.py "The first snow" --seed 878007874
.venv/bin/python -m tools.verify
.venv/bin/python investigation/verify.py
.venv/bin/python -m duel.server
```

Open the playground at `http://127.0.0.1:8792/`. It generates on CPU and displays the saved ratings. It needs no API key or judge access. For a fresh sample, pass a different opening to `compare.py` and omit the seed.

## Files and provenance

Each checkpoint has a SafeTensors file plus a JSON sidecar containing all non-tensor fields, including token order, the original checkpoint digest and the SafeTensors digest. The table covers the four original checkpoints. The [ten follow-up checkpoints](https://huggingface.co/splatwoomy/couplet/tree/main/investigation/checkpoints) have a separate [index of runs and validation results](https://github.com/skysplatwoomy/couplet/tree/main/investigation/checkpoints).

| Role | Weights | Metadata |
| --- | --- | --- |
| River · judged | [river.safetensors](https://huggingface.co/splatwoomy/couplet/blob/main/astra/river.safetensors) | [river.metadata.json](https://huggingface.co/splatwoomy/couplet/blob/main/astra/river.metadata.json) |
| River · book only | [river.safetensors](https://huggingface.co/splatwoomy/couplet/blob/main/astra/book_only/river.safetensors) | [river.metadata.json](https://huggingface.co/splatwoomy/couplet/blob/main/astra/book_only/river.metadata.json) |
| Poet · judged | [poet.safetensors](https://huggingface.co/splatwoomy/couplet/blob/main/opus/poet.safetensors) | [poet.metadata.json](https://huggingface.co/splatwoomy/couplet/blob/main/opus/poet.metadata.json) |
| Poet · final | [poet_last.safetensors](https://huggingface.co/splatwoomy/couplet/blob/main/opus/poet_last.safetensors) | [poet_last.metadata.json](https://huggingface.co/splatwoomy/couplet/blob/main/opus/poet_last.metadata.json) |

The GitHub repository preserves the original PyTorch checkpoints. The conversion script checked every tensor and metadata field for exact equality. The historical hashes in the judging report refer to the original files. Use the paired sampler in this snapshot for inference and the [GitHub recipe](https://github.com/skysplatwoomy/couplet/blob/main/experiment/decisions.md) for standalone training and sampling.

The MIT license covers the project code, poetry, training exports, evaluation material and weights. The two bundled fonts retain their SIL Open Font Licenses.
