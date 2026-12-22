# What happened to Poet?

[Download the interactive report (ZIP)](https://github.com/skysplatwoomy/couplet/raw/refs/heads/main/investigation/couplet-reader.zip) · [Study design](plan.md) · [All samples and measurements](results/) · [Ten follow-up checkpoints](checkpoints/) · [Reproduce the checks](#reproduce-the-checks)

**Poet’s own generator produced all ten graded excerpts exactly.** A second run of its trainer also overfit the small book. The investigation found no evidence that Claude Opus 5.6 deliberately underperformed. These tests can check the training and outputs. They cannot establish intent.

GPT 6.3 Astra conducted this follow-up after the [original experiment](../README.md). The [original release before the investigation](https://github.com/skysplatwoomy/couplet/tree/81cb4f0125c9c703f9996cea7cbc9453d9b3c25f) preserves both first builds. Their grades remain **5.1/7 for River** and **1.4/7 for Poet**. The follow-up added 4,800 continuations across 40 openings. No further poetry grades were assigned.

Unzip the download and open `report.html` in a browser. If you have a copy of the repository, open [the same file](report.html) directly. Start with a judged pair, switch to fresh draws or compare the same character network trained on different data. Highlighted lines appeared in full in the relevant training set. The reader works offline.

## Was something broken?

- **Weights and sampling.** The original, deployed and released Poet checkpoints had identical SHA-256 digests. Both models reproduced their ten outputs with the archived seeds. The recorded scores and side assignments reproduced the published averages. Poet’s own generator matched the site’s ten excerpts given the same prefixes and random states. The [native command-line samples](results/native.txt) show similar grammatical problems outside the site.
- **Training.** An untrained copy scored 4.150 nats per character on the original validation stream. Poet reached 1.491 at step 1,000. By step 2,000, validation loss had risen to 1.531 while training loss continued to fall. A [fresh run of the original trainer](checkpoints/replay.log) reached 1.517 at step 600 and finished at 1.561. The unseeded Python shuffle changes which windows each run sees.
- **Context.** Changing future characters had no effect on earlier predictions in the causal check. At 2,590 matched held-out positions, one preceding character gave 2.611 nats of loss, eight gave 1.510 and 128 gave 1.461. About 96% of the observed gain came by eight characters. The test measures average next-character predictability. It sets no limit on how far back Poet can look. [Inspect the numeric checks](results/integrity.json).
- **Titles and word boundaries.** With the first two words supplied, “Untitled” yielded almost the same loss as the real titles over the next 120 characters. Changing or removing the header did little for word predictability. Poet did extend the last supplied word in 19 of 160 main draws. All eight “The wind” openings became “The window”. Adding one trailing space prevented extensions.

## How much did River’s training data matter?

Claude Opus 5.6 at **high effort** trained Poet on 88 poems. Their bodies contain 7,380 words and 1,110 distinct words. Poet had to learn spelling, word boundaries and syntax one character at a time. GPT 6.3 Astra at **persistent effort** trained River on 112 poems plus 18,928 variations of 64 short forms by the selected epoch. The variations contain 385,691 word occurrences drawn from 453 distinct words. River emits whole words, punctuation and line breaks.

In 160 new draws per model, **225 of River’s 438 lines** after the opening line matched a complete line in training, ignoring case and whitespace. The counts were **0/463 for Poet** and **0/480 for book-only River**. Of 33 matched pairs with no such overlap on either side, both reference models favored River’s wording in 28 pairs each. Partial reuse is still possible. Exact matches alone do not account for the difference.

### Hold the architecture fixed

[Eight new training runs](checkpoints/) used the same 598,400-parameter Poet network, 60-character alphabet, optimizer, learning-rate schedule and 16,384,000-target budget. For each source book and initialization seed, one run used just the book and the other added River’s 18,928 short variations. The weights at initialization matched within each seed. The endpoint was always step 1,000.

**All four pairs showed the same tradeoff.** Adding variations made the generated wording more predictable to both reference models. Character loss improved on new examples of those forms and worsened on held-out poems from the source book. The intervention changes the amount, repetition and structure of the data together. It cannot isolate any one of them.

The [control trainer](crossover.py) standardizes the title and lowercases the bodies. It cycles through 13 pools. Each pool contains the full training book and, in the augmented condition, one epoch’s 1,456 variations. Windows come from reshuffled streams, so some characters may never be sampled. The controls use AdamW β₂ = 0.999 and reset context at each poem for validation. The original trainer and its rerun use β₂ = 0.99 and score blocks in a continuous stream. Compare losses within a protocol.

## Can the existing Poet improve?

The exploratory tests tried both saved checkpoints, temperatures, alternative headers and word boundaries. The confirmation test fixed one setting before generating fresh outputs. It used the **original step-2,000 checkpoint**, temperature **0.5** and **one trailing space** after the opening. Each of 20 new three-word openings got eight new seeds. Every word was in both training sets. None of the exact three-word sequences was in either, excluding titles.

| Confirmation set | SmolLM2 loss ↓ | Pythia loss ↓ | Excerpts with a repeated three-word sequence | Last opening word extended |
| --- | ---: | ---: | ---: | ---: |
| Published Poet | 6.382 | 6.490 | 3/160 | 32/160 |
| Adjusted Poet | 5.806 | 5.818 | 18/160 | 0/160 |
| Book-only River | 5.991 | 6.088 | 3/160 | 0/160 |
| Published River | 5.194 | 5.235 | 12/160 | 0/160 |

This adjustment closed **48–54% of the gap in average word loss** to published River. The improvement over published Poet was 0.576 nats per word for SmolLM2 (95% interval 0.404–0.738) and 0.672 for Pythia (0.475–0.870). Adjusted Poet slightly overtook book-only River on these measures. Grammatical errors persisted, and repeated phrases can make a text easier to predict.

Here is the first confirmation example, seed 509859649. The identical prefix lets you see what the extra space changed. The checkpoint and temperature changed too.

| [Published Poet](results/confirmation/poet.jsonl) | [Adjusted Poet](results/confirmation/poet_last050_space.jsonl) |
| --- | --- |
| The cold fires of the edge of the town<br>she sea. The night is and said.<br>He stands and the water the night.<br>There is a wall ring in a thing. | The cold fire in the gate and the tree.<br>The snow is still before was gone.<br>There's a thing the stringer is a boat.<br>They left a thing the bed with the stands |

## What can the tests establish?

The original brief set no quality target or trial budget. [Claude Opus 5.6](../opus/trace.md) took 10m 04s, corrected an initial error about GPU availability, trained Poet, checked causality and compared checkpoints. [GPT 6.3 Astra](../astra/trace.md) took 39m 36s, tried multiple recipes, built a generator and trained two River models. The builds differed in scope and effort. A separate GPT 6.3 Astra session at **medium effort** graded the anonymous pairs without seeing training overlap. Its model family also built River, prepared the comparison and conducted this follow-up. One judge and two first builds cannot rank the assistants generally or rule out bias.

Two frozen reference models, [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) and [Pythia-160M-deduped](https://huggingface.co/EleutherAI/pythia-160m-deduped), ran locally on normalized text alone. Both gave higher likelihood to each of 26 real held-out passages than to a single word-order shuffle. Both favored River on all ten historical pairs and on average at each of the 20 main openings. The original gaps fell around the 50th and 74th percentiles when resampling 10,000 ten-pair sets from fresh seeds on the original prompts. This supports a difference in word predictability. Poetry quality also depends on qualities these measurements miss.

### Measurement details

Negative log likelihood is measured in nats per generated word over at most the first 12 words of continuation. Both probes ignore case, punctuation other than internal apostrophes, and line breaks. When Poet extended a word the completed word counted as context. The title-only condition starts from a start token and has no supplied body words, so compare it cautiously. Empty continuations have no word likelihood. Different tokenizers make comparisons most useful within each column.

There were 26 settings × 20 openings × 8 shared seeds in the main study and 4 settings × 20 openings × 8 seeds in confirmation. Each sample has at most four nonblank lines. [Main results](results/summary.json) and [confirmation results](results/confirmation.json) include paired differences. These average the within-opening differences, then use 10,000 bootstrap resamples of the opening means for descriptive 95% intervals. They do not model variation over builders, judges or alternative training runs. Filtered subsets can have fewer openings. The strict check requires both continuations to retain the opening, have at least 12 new words, no exact line match and no out-of-dictionary word among the first 12. Dictionary misses can include valid words. [Coverage labels](results/lexical-checks.json) include hashes of the two source word lists.

## Reproduce the checks

Start at the root of either repository. These commands use the CPU versions used for verification on Linux. Once the dependencies are installed, both checks run offline. They work with PyTorch files on GitHub and SafeTensors plus metadata on Hugging Face.

```bash
uv venv --python 3.13
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
uv pip install -r requirements.txt
.venv/bin/python -m tools.verify
.venv/bin/python investigation/verify.py
```

The first command after installation replays the original experiment. The [follow-up verifier](verify.py) checks all ten additional checkpoints, recalculates held-out losses, regenerates the first sample in each of the 30 setting and test-set combinations, and rebuilds the measurements and reader from the saved reference scores in a temporary directory. It compares the rebuilt files byte for byte. To regenerate all 4,800 continuations without replacing the archive, run the following command. The worker count is optional.

```bash
.venv/bin/python investigation/verify.py --all-samples --jobs 4
```

Floating-point differences across libraries and hardware can change exact samples or scores. [The data guide](results/README.md) explains the columns and how to match seeds. The [study design](plan.md) distinguishes the original checks, exploratory settings and confirmation set.

### Recreate the outputs and likelihoods

Use a separate working copy. [draw.py](draw.py) skips existing samples. To generate from scratch, move the `samples` and `confirmation` directories out of `investigation/results` in that copy, then run both commands.

```bash
.venv/bin/python investigation/draw.py basic cross extra
.venv/bin/python investigation/draw.py --confirm
```

The reference model weights are separate downloads. [probe.py](probe.py) works offline after downloading the revisions pinned in [common.py](common.py). To check all 4,753 distinct inputs per reference model, keep the archived files in place. The following commands replay the original order and batch boundaries and compare every loss without writing to the archive.

```bash
uv venv --python 3.13 .venv-probes
uv pip install --python .venv-probes/bin/python --index https://download.pytorch.org/whl/cpu 'torch==2.10.0+cpu'
uv pip install --python .venv-probes/bin/python numpy==2.4.6 transformers==4.57.3 tokenizers==0.22.1 huggingface_hub==0.36.0 safetensors==0.7.0
PYTHONPATH=investigation .venv-probes/bin/python - <<'PY'
from common import PROBES
from huggingface_hub import snapshot_download
for name, revision in PROBES.values():
    snapshot_download(name, revision=revision, token=False,
        allow_patterns=["config.json", "tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "model.safetensors"])
PY
.venv-probes/bin/python investigation/probe.py smol --verify-archive
.venv-probes/bin/python investigation/probe.py pythia --verify-archive
```

For a new scoring run in the working copy, move `smol.jsonl` and `pythia.jsonl` out of `investigation/results` first. The scorer skips cached inputs. If new vocabulary appears outside the archived dictionary decisions, install the American and British English word lists under `/usr/share/dict`.

```bash
for model in smol pythia; do
  .venv-probes/bin/python investigation/probe.py "$model" --batch 16
  .venv-probes/bin/python investigation/probe.py "$model" --batch 16 --confirm
done
.venv/bin/python investigation/analyze.py
.venv/bin/python investigation/build_report.py
```

### Retrain the follow-up networks

The rerun and controls used a Radeon RX 7600, Python 3.14 and PyTorch 2.14.1+rocm7.2. Use a fresh working copy with an empty `investigation/checkpoints/` directory and an appropriate PyTorch environment. Existing control weights are skipped. The rerun writes two snapshots and a loss history. New training runs can produce different weights.

```bash
(cd opus && python train.py --steps 2000 --out ../investigation/checkpoints/replay.pt)
python investigation/crossover.py
```
