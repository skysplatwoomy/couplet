# How each assistant trained its model

[Couplet](../) · [Time and tokens](usage.md) · [All ten rounds](README.md) · [Astra’s trace](../astra/trace.md) · [Opus’s trace](../opus/trace.md)

The same short prompt left the corpus size, language units, architecture, compute budget and model selection up to each builder. Both had access to an AMD Radeon RX 7600. The evidence below comes from the source texts, trainers, saved settings and checkpoints. The effort labels describe the sessions that produced the code.

## GPT 6.3 Astra · persistent effort · River

### Write a book, then turn 64 forms into a second corpus

Astra wrote [The Weight of a River](../astra/tidebook.txt), a sequence of 128 poems in eight sections. One poem per section went into validation and another into the test set. That left 112 poems with 5,349 whitespace-delimited words. Titles stayed out of the token stream. A section token and a form token tell the model what sort of poem to start.

Astra also wrote [Tide Tables](../astra/tide_tables.txt). Each short form has slots such as `{sky}` and `{where}`. Repeated slot names reuse the same choice. [The generator](../astra/tides.py) draws distinct readings with seed 600. It reserves 192 for validation and adds 1,456 fresh readings each epoch. By the selected epoch, River had seen **18,928 variations** in addition to the book poems. This makes some entire lines frequent in the training data.

There was a third source of structure. Astra grouped related words in [families.txt](../astra/families.txt). Embeddings for words in a group start close to each other. After every optimizer update, the trainer moves them 0.5% of the way toward the group mean. These groups provide information about which words play similar roles.

### Predict whole words

[River](../astra/river.py) has two decoder blocks, five heads, width 160, a 368-unit feed-forward layer, rotary positions and tied input and output embeddings. Its vocabulary comes from the 112 original training poems. A word it knows is spelled correctly in a single prediction. An unfamiliar word in a prompt maps to a shared unknown token. The app preserves the supplied spelling for display.

[The trainer](../astra/train.py) uses AdamW with a peak learning rate of 0.0015, batches of 16 poems, 28% dropout, 4% word dropout, gradient clipping at 1 and an exponential moving average with decay 0.98. It shuffles the training rows each epoch and masks padding and out-of-vocabulary targets.

![River selected epoch 13, with a combined validation loss of 2.2311.](river-validation.svg)

The selection statistic averaged book and short-form validation losses with equal weight. [Epoch 13](../astra/metrics.json) had the lowest mean after 1,274 optimizer updates. The full run lasted 22 epochs. The final nine epochs contributed 13,104 additional variations that the selected checkpoint never saw. On the separate book test set, its perplexity was 46.61 over 454 scored targets, with 28 unknown targets excluded.

Astra also trained [a book-only model](../astra/book_only/metrics.json). It reached 46.10 perplexity on those same test targets. It used different regularization and batch settings as well as a smaller corpus, so this is an informative extra run with several changed variables. The blind reading used the mixed model.

## Claude Opus 5.6 · high effort · Poet

### Keep whole poems for validation and learn spelling from characters

Opus wrote [four collections](../opus/poems/) totaling 98 poems. The text includes `#` title lines and a `~` separator. A fixed shuffle using seed 0 set aside ten complete poems for validation. The other 88 made a 36,205-character stream including control characters. The 60-character alphabet is drawn from all 98 poems, so the held-out poems contribute to the alphabet but their sequences are excluded from updates.

Each batch begins with a fresh permutation of the 88 poems. The trainer draws 64 windows, each predicting 256 next characters. A title, a space, a partial word and a line break are all character sequences. The model can produce a new word or continue the final word of the prompt. In round ten it turned “The wind” into “The window”.

### Use a deeper, narrower network

[Poet](../opus/model.py) has three decoder blocks, four heads, width 128, feed-forward width 512, rotary positions, RMS normalization and tied embeddings. [The trainer](../opus/train.py) uses AdamW, weight decay 0.1 on matrices, 30% dropout, gradient clipping at 1 and bfloat16 autocast on the GPU. Its schedule warms up for 100 steps and decays with a cosine curve from a nominal learning rate of 0.001.

![Poet selected step 1,000 with a validation loss of 1.4912 per character.](poet-validation.svg)

Opus checked loss on the ten held-out poems every 100 steps. [Training loss](../opus/poet_history.json) kept dropping from 1.2881 at step 1,000 to 1.1401 at step 2,000. Validation loss rose from 1.4912 to 1.5315 over the same interval. The judged model is the **best validation checkpoint at step 1,000**. The final checkpoint lets readers investigate the overfitting. There is no separate Poet test split.

## Reproduce the training

Start from [the GitHub checkout and environment](../README.md#try-it-locally). Commands below use a fresh output directory and assume a POSIX shell. On a machine with a suitable GPU build of PyTorch, the trainers select the GPU automatically. For a CPU run, add `--device cpu`. The original runs used the RX 7600 as device zero under ROCm. Device numbering varies by machine.

### Astra’s two runs

```bash
mkdir -p runs
.venv/bin/python astra/train.py --out runs/river --test
.venv/bin/python astra/train.py --out runs/river-book --test \
  --readings 0 --epochs 26 --batch 8 --lr 0.002 --shrink 0.04 \
  --dropout 0.35 --word-dropout 0.08 --ema 0.95
.venv/bin/python astra/generate.py --model runs/river/river.pt --seed 37 --section 6
```

### Opus’s run

```bash
mkdir -p runs
(
  cd opus
  ../.venv/bin/python train.py --steps 2000 --out ../runs/poet.pt
  ../.venv/bin/python sample.py --ckpt ../runs/poet.pt --title "The Lamp" --temp 0.7
)
```

Use the explicit 2,000 steps to match the run. The untouched Opus script defaults to 3,000 and writes into its current directory unless given an output path. Its split and PyTorch operations use seed 0. Its per-batch Python `random.sample` calls use an unseeded global generator. The poem membership and saved models are recoverable exactly, while the original order of all training windows is unavailable.

### What can be reproduced exactly?

The published samples were generated on CPU with PyTorch 2.10.0. The original Astra training environment used Python 3.13 and PyTorch 2.10.0 with ROCm 7.13. Opus used Python 3.14 and PyTorch 2.14.1 with ROCm 7.2. The recorded training loops took about 30 seconds for mixed River and 106 seconds for Poet. These times exclude writing the corpora, environment setup and other runs. Different training schedules, library versions and workloads make this a poor speed benchmark.

The packaged [verification code](../tools/verify.py) checks the released weights, dataset membership, validation evidence and all ten published pairs. It reuses the saved judge responses. It never requests new ratings. The validation plots above have different units, per token and per character. Compare checkpoints within each run using those curves.

The [evaluation](README.md) was assembled after the two runs. Astra chose the shared openings, adapted the two samplers and built the playground. A separate GPT 6.3 Astra session with medium reasoning effort read the anonymized outputs. The judge never received either training folder or the identity key.
