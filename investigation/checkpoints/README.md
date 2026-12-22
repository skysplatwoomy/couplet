# Ten checkpoints from the follow-up

[Investigation](../README.md) · [Study design](../plan.md) · [Original training decisions](../../experiment/decisions.md) · [Follow-up weights on Hugging Face](https://huggingface.co/splatwoomy/couplet/tree/main/investigation/checkpoints)

GPT 6.3 Astra ran these tests after the original comparison. All ten snapshots use Claude Opus 5.6’s **598,400-parameter Poet network** and its 60-character alphabet. The book name in a filename identifies the source of the poems. For example, `astra_41` is a character model trained on Astra’s book. River has a different architecture.

GitHub stores the PyTorch files. Hugging Face pairs each SafeTensors file with a `.metadata.json` file. The short JSON links in the tables contain training measurements. All runs used the Radeon RX 7600. The raw logs retain the runtime’s startup messages.

## Original trainer, new run

The [unchanged trainer](../../opus/train.py) shuffled 88 poems and evaluated ten held-out poems every 100 steps. It used the original layout, titles and optimization settings. An unseeded Python shuffle makes this a fresh draw of the training windows. Both snapshots come from a single 2,000-step run lasting about 105 seconds.

| Checkpoint | Step | Validation loss in nats per character |
| --- | ---: | ---: |
| [Best validation loss](replay.pt) | 600 | 1.5166 |
| [Final weights](replay_last.pt) | 2,000 | 1.5605 |

[Training log](replay.log) · [Loss history](replay_history.json) · [Recomputed losses for both runs](../results/integrity.json)

## Eight controlled runs

Compare adjacent rows within one book and seed. Each pair starts from identical weights and uses the same optimizer and budget. **Lower loss means better prediction** on that column’s held-out text. All four pairs show the same tradeoff. Adding short forms reduces loss on new variations of those forms and raises loss on reserved poems from the training book.

| Book | Seed | Added variations | Own book loss | Short form loss | Training time | Artifacts |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Opus | 41 | 0 | 1.4599 | 1.5867 | 58.5 s | [Weights](opus_41.pt) · [Log](opus_41.json) · [Samples](../results/samples/opus_41.jsonl) |
| Opus | 41 | 18,928 | 1.6359 | 0.5425 | 52.4 s | [Weights](opus_forms_41.pt) · [Log](opus_forms_41.json) · [Samples](../results/samples/opus_forms_41.jsonl) |
| Opus | 97 | 0 | 1.4832 | 1.5739 | 52.0 s | [Weights](opus_97.pt) · [Log](opus_97.json) · [Samples](../results/samples/opus_97.jsonl) |
| Opus | 97 | 18,928 | 1.6297 | 0.5599 | 59.4 s | [Weights](opus_forms_97.pt) · [Log](opus_forms_97.json) · [Samples](../results/samples/opus_forms_97.jsonl) |
| Astra | 41 | 0 | 1.4956 | 1.2301 | 50.0 s | [Weights](astra_41.pt) · [Log](astra_41.json) · [Samples](../results/samples/astra_41.jsonl) |
| Astra | 41 | 18,928 | 1.7126 | 0.5335 | 56.6 s | [Weights](astra_forms_41.pt) · [Log](astra_forms_41.json) · [Samples](../results/samples/astra_forms_41.jsonl) |
| Astra | 97 | 0 | 1.4930 | 1.2164 | 58.8 s | [Weights](astra_97.pt) · [Log](astra_97.json) · [Samples](../results/samples/astra_97.jsonl) |
| Astra | 97 | 18,928 | 1.7266 | 0.5415 | 58.5 s | [Weights](astra_forms_97.pt) · [Log](astra_forms_97.json) · [Samples](../results/samples/astra_forms_97.jsonl) |

Each loss is in nats per character. The [control trainer](../crossover.py) resets the context at each poem, uses a common title and scores only the lowercase body. The original trainer scores consecutive blocks including titles and delimiters. The two tables therefore measure different tasks. Training times in the second table exclude validation.

The controls train for 1,000 updates on a 2,000-step cosine schedule with 100 warmup steps and a peak learning rate of 0.001. Each update uses 64 windows of 256 characters for a total of 16,384,000 prediction targets per run. AdamW uses β₁ = 0.9 and β₂ = 0.999 in every control. The original trainer and its rerun use β₂ = 0.99. The control script explicitly records the default used at training time. PyTorch’s `cuda` device name in these logs refers to the ROCm backend.

[Combined training log](crossover.log) · [How to reproduce these checks](../README.md#reproduce-the-checks)
