# The Weight of a River

A little ferry goes back and forth between two towns with the same name. The book follows the crossing through eight sections, from a child measuring the depth of the river to a parent handing the string to the next generation.

**Open [river.html](river.html)** in a browser to read all 128 poems and generate more. The file contains the full trained model and works offline. Use the section menu to change the setting, the poem title to jump through the book, and **Write another** to draw a new sample. Open the seed control to repeat a draw or change the temperature.

The original collection is in [tidebook.txt](tidebook.txt). It has 6,117 words across 977 lines of verse. [samples.txt](samples.txt) contains eight selected, unedited model outputs with the seeds that produced them.

## The two checkpoints

Each model is a 600,000-parameter causal Transformer trained from scratch on an AMD Radeon RX 7600. The words, verse forms and training poems were written for this project. The training code uses no external corpus or pretrained weights.

- [river.pt](river.pt) is the reader's model. It saw 112 complete book poems and 18,928 distinct short variations by the selected checkpoint. Try short verse for more consistent poems.
- [book_only/river.pt](book_only/river.pt) is an independent run on just the 112 original poems. It produces free verse. Expect more unusual syntax and incomplete thoughts.

The remaining 16 book poems were held out whole. One per section was used for validation and one for testing. The models learn the verse, including punctuation, line breaks and stanza breaks. Titles and headings stay out of the training text. Both checkpoints include the vocabulary, weights, section labels and a list of short fingerprints for filtering exact repeats.

[Tide Tables](tide_tables.txt) is a companion work of 64 two-stanza forms. Each brace names a list of possible readings. A repeated name reuses its first choice. A name ending in 2 requests another choice. [tides.py](tides.py) draws distinct readings in a seeded order. The mixed run reserved the first 192 for validation, then used 1,456 fresh readings per epoch. Validation measures new combinations of familiar forms. The sampler uses only the trained network at generation time.

## Run locally

The existing project environment uses Python 3.13 and PyTorch 2.10.0 with ROCm. From the project directory, try these commands.

```bash
.venv/bin/python generate.py --section 6 --seed 37
.venv/bin/python generate.py --sections
.venv/bin/python generate.py --section 8 --count 3
.venv/bin/python generate.py --form free --prompt "the river" --seed 22
.venv/bin/python generate.py --model book_only/river.pt --seed 6
```

With a fresh copy on Linux, this recreates the environment used for training on the RX 7600.

```bash
uv venv --python 3.13
uv pip install --index https://repo.amd.com/rocm/whl/gfx110X-all/ 'torch==2.10.0+rocm7.13.0' numpy==2.4.6
```

For a CPU-only environment on Linux, use the CPU build in a fresh virtual environment.

```bash
uv venv --python 3.13
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu' numpy==2.4.6
```

The Python sampler runs on CPU. It defaults to a temperature of 0.88 and top-p of 0.94. It blocks immediate token repeats apart from double line breaks and retries exact training poems. Use `--raw` for direct sampling at temperature 1 with those filters off. Prompts are lowercased. Unknown prompt words are retained on the page and mapped to an unknown token for the network.

## Reproduce the training

These commands write to fresh output directories, preserving the shipped checkpoints. PyTorch uses the device name `cuda` for ROCm in this build. Add `--device cpu` to train on CPU. The seed fixes the data order and random draws, but floating point differences can change the selected epoch and the samples.

```bash
ROCR_VISIBLE_DEVICES=0 .venv/bin/python train.py --out retrained --test
ROCR_VISIBLE_DEVICES=0 .venv/bin/python train.py --out retrained_book --test \
  --readings 0 --epochs 26 --batch 8 --lr 0.002 --shrink 0.04 \
  --dropout 0.35 --word-dropout 0.08 --ema 0.95
```

The model has two pre-normalized Transformer blocks, five attention heads, a width of 160, a feed-forward width of 368 and rotary positions. The 987-entry vocabulary includes control tokens. Input and output share the word embedding. The embedding uses 157,920 trainable values, the two blocks use 441,600, and the input and final normalizations use 480. That totals exactly 600,000.

The 98 word groups in [families.txt](families.txt) give words used in similar ways related initial embeddings and gently pull each group toward its mean after each update. Each row remains individually trainable. Both runs use AdamW, input word dropout, gradient clipping and an exponential moving average of the model weights.

[metrics.json](metrics.json) and [book_only/metrics.json](book_only/metrics.json) record the data split, file hashes, settings, per-epoch validation losses and test scores. The mixed run selected epoch 13 of 22 by the mean of the two validation losses. The book-only run selected epoch 11 of 26 by book validation loss. Test scores exclude 28 out-of-vocabulary targets and include punctuation, line breaks and poem endings. On the other 454 positions, the mixed model achieved 46.61 perplexity and 29.5% next-token accuracy. The test set is small.

## Checks and limitations

```bash
.venv/bin/python verify.py --audit
.venv/bin/python export.py
```

The verifier reloads both models on CPU, checks the parameter counts, gradients and causal masking, reconstructs the training sets, and checks the recorded scores. With Node 22 available it also compares 32 draws between the JavaScript and Python implementations. The exporter rebuilds the reader and the sample file from the main checkpoint.

The optional audit draws seeds 1 through 48 in each section, in short mode with the default repeat filters. All 384 poems were distinct, with no full training poem returned. Of 1,463 nonblank generated lines, 920 matched a training line exactly. Only one matched a line in the original book training set. The rest of the matches reflect the repeated language of the companion forms. New combinations can be striking, but neither model reliably maintains grammar or a story over many lines.
