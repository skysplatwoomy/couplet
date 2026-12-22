# Reading the results

[Investigation](../README.md) · [Download the interactive report (ZIP)](https://github.com/skysplatwoomy/couplet/raw/refs/heads/main/investigation/couplet-reader.zip) · [Training runs](../checkpoints/)

The offline reader presents **4,820 excerpts**. It combines the [20 original judged samples](../../duel/public/results.json) with 4,800 new continuations. Only the original 20 received poetry grades.

| Set | Text | Measurements | Summary |
| --- | --- | --- | --- |
| Main experiment, 26 settings × 20 openings × 8 seeds | [4,160 excerpts](samples/) | [CSV](measurements.csv) | [Paired results](summary.json) |
| Confirmation, 4 settings × 20 new openings × 8 new seeds | [640 excerpts](confirmation/) | [CSV](confirm_measurements.csv) | [Paired results](confirmation.json) |

The main CSV also includes the 20 judged excerpts and 52 calibration rows, giving 4,232 rows in total. The calibration rows pair 26 passages from held-out poems with shuffled versions of the same words. The reader excludes the calibration rows.

## Compare the same seed

Each JSONL line contains one record. Match `opening`, `repeat` and `seed` **within the same set**. The first two indices start at zero. The same indices refer to different openings and seeds in confirmation. Each file’s stem identifies the setting in `arm`. For example, compare the first record in [original Poet](confirmation/poet.jsonl) with the first in [adjusted Poet](confirmation/poet_last050_space.jsonl). Both start from “The cold fire” with seed 509859649.

The [settings and samplers](../draw.py) define each condition. The [opening and seed lists](../common.py) fix their order. The `_41` and `_97` names refer to training seeds. Each trained model sees the same list of generation seeds.

## What the columns measure

- `n_words` counts generated words. `n_first` caps that count at 12 for the reference models, vocabulary checks and three-word training overlap. `opening_changed` records a change in the supplied words during generation.
- `lines` counts nonblank lines after the opening line. The title-only setting counts all body lines. `matches` counts those found as full training lines after case and whitespace normalization. A match does not establish how it was produced.
- `repeat_trigrams` counts occurrences of three-word sequences beyond their first occurrence across the entire generated continuation. The report counts excerpts where this is positive. `repeat_bigrams` counts adjacent identical words. `word_types` counts distinct generated words.
- `unseen` counts words absent from the model’s training pool. `dict_misses` counts words missing from both dictionary lists. `novel` counts words absent from both the training pool and the lists. [Stored dictionary decisions](lexical-checks.json) make these checks portable.
- `known_tri` counts generated three-word sequences found in the training pool out of `trigrams` tested. `smol` and `pythia` give negative log likelihood in nats per generated word. Empty continuations have no likelihood. Lower values mean more predictable words. Repetition can lower the loss.

The [SmolLM2](smol.jsonl) and [Pythia](pythia.jsonl) files store losses indexed by a SHA-256 digest of normalized context and continuation. Identical inputs share a cache entry. [Scoring code](../probe.py) defines the normalization and digest. [Analysis code](../analyze.py) computes the paired comparisons and resampling intervals.

## Numerical reproducibility

Each reference model scored **4,753 distinct nonempty inputs**. The first scoring runs processed samples as they became available, in batches of 16. The order of each JSONL file and the job sizes in [probe.py](../probe.py) preserve those batch boundaries. The [archive replay](../README.md#recreate-the-outputs-and-likelihoods) uses the hashes to restore that order before scoring. Replaying the original batches on the verification CPU reproduced all 9,506 scores exactly.

A second pass grouped the entire main set together and scored the confirmation set separately. Changing the batches shifted a few predictions slightly. The largest absolute change in any main condition’s average was 0.0000031 nats per word. All ranks and three-decimal averages were unchanged. The confirmation averages were identical.

[Original model checks](integrity.json) · [Original experiment replay](reproduction.txt) · [Native Poet samples](native.txt)
