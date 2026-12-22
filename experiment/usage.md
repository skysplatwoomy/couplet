# Time and tokens for the first two builds

[Couplet](../) · [Astra’s trace](../astra/trace.md) · [Opus’s trace](../opus/trace.md) · [Per-call CSV](calls.csv) · [Summary JSON](usage.json)

Each clock starts with the same prompt and stops when the assistant finishes its first answer. The traces show the intervening messages in order, including follow-ups from the user. Both assistants used the same RX 7600, and their sessions overlapped. They chose how much work to do.

| What the clock measured | GPT 6.3 Astra · persistent effort | Claude Opus 5.6 · high effort |
| --- | ---: | ---: |
| First visible reply recorded | 4.950 s | 2.795 s |
| RX 7600 follow-up arrived | 31.263 s | 2m 58.567s |
| First completed answer recorded | 39m 35.824s | 10m 03.649s |
| **Run complete** | **39m 35.852s** | **10m 03.680s** |
| Main training loop within that time | 30.22 s | 106 s |

**Why two timers can look like twice the time.** Astra received the GPU message 31.263 seconds after the prompt. From that message to the end was 39m 04.589s. The interface rounds the full run to **39m 36s** and the remaining time to **39m 05s**. Both clocks stopped together.

The timestamps for replies are the last update of each visible message. They include any streaming up to that update. The run closed 28 milliseconds after Astra’s final message and 31 milliseconds after Opus’s. Times in the summaries are rounded to the nearest second.

## What the assistants used

![Cumulative output by time since the prompt. Astra finished with 75,909 output tokens in 39m 36s. Opus finished with 27,502 in 10m 04s.](output.svg)

The chart adds the output of each call when its usage was recorded. A large step can represent a long response that streamed over several minutes. Opus’s second call alone accounts for 15,490 output tokens.

| Assistant usage | GPT 6.3 Astra | Claude Opus 5.6 |
| --- | ---: | ---: |
| Model calls | 131 | 13 |
| Input including cache reads | 12,320,274 | 808,123 |
| ↳ Read from cache | 12,138,745 | 751,027 |
| ↳ Other input, including cache writes | 181,529 | 57,096 |
| Output | 75,909 | 27,502 |
| **Input + output excluding cache reads** | **257,438** | **84,598** |
| **All input + output** | **12,396,183** | **835,625** |

Reusing earlier context counts again at each call. Cache reads made up 98.5% of Astra’s input and 92.9% of Opus’s. The two providers tokenize text differently. These totals describe the assistants’ workloads, including tool interactions. They do not measure unique text, cost or the amount of poetry in a dataset.

### How the counts were checked

The [CSV](calls.csv) contains one row per main assistant response, with elapsed milliseconds and token counts. The [summary](usage.json) records the first run for each builder. There are no later calls in either export.

- **Astra** reported input inclusive of cached tokens. Summing each distinct response once reproduced the final cumulative usage.
- **Opus** reported separate ordinary input, cache creation and cache reads. Adding 26 ordinary input tokens, 57,070 cache creation tokens and 751,027 cache reads gives 808,123 input tokens. Multiple streamed blocks shared each response’s usage, so each response counted once.
- Both sums matched the independent first-run totals recorded by the session manager. The two cache columns in the CSV are subsets of input. Add only `input_tokens` and `output_tokens` for the overall total. Subtract `cached_input_tokens` once for the total without cache reads.

## What the poetry models learned from

These are **training targets**. Each is one next-token prediction that contributed to training loss. Repeated examples count each time. Validation and test predictions are excluded.

| Run | Prediction unit | Through selected checkpoint | Through end of run | Training time |
| --- | --- | ---: | ---: | ---: |
| [River](../astra/metrics.json) | Word, punctuation, line break or end marker | 615,692 at epoch 13 | 1,043,840 at epoch 22 | 30.22 s |
| [River, book only](../astra/book_only/metrics.json) | Same vocabulary | 77,429 at epoch 11 | 183,014 at epoch 26 | 1.87 s |
| [Poet](../opus/train.log) | One character | 16,384,000 at step 1,000 | 32,768,000 at step 2,000 | 106 s |

River’s 112 book poems contribute 7,039 targets per pass. The mixed run adds 524,185 targets from variations through epoch 13 and 364,797 more afterward. Section and form are given to the model. Padding is ignored. Poet makes 64 × 256 predictions per step, repeatedly sampling a stream of 36,205 characters.

These times come from each training loop’s own clock, including validation. Setup, trial runs, writing, sampling and packaging also took time. Astra tested several training recipes, built an offline reader and checked a second model. Opus tested the GPU setup, enabled mixed precision and compared checkpoints from one run. The two elapsed times describe different deliverables.

Run `python -m tools.verify` in the [project environment](../README.md#try-it-locally) to check the visible message times, add up the calls, reconstruct the training counts and verify the figure. The public exports omit local paths, private reasoning, tool payloads and session identifiers.
