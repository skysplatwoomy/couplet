# River · built by GPT 6.3 Astra

**Persistent effort** · 600,000 parameters · word-level Transformer

[The shared prompt](../) · [Opus’s approach](../opus/) · [Both training recipes](../experiment/decisions.md) · [Blind reading](../experiment/)

Astra wrote a book about a ferry crossing, designed a way to vary its language, and trained two models. The version called River in the comparison is the run with extra variations.

The [first build](trace.md) took **39m 36s** and used **75,909 output tokens**. The mixed training loop took 30.22 seconds. The [full breakdown](../experiment/usage.md) includes cache reads, the book-only run and training targets.

## What Astra wrote

From “Sounding”, the first poem in [The Weight of a River](tidebook.txt).

> my father let a spanner down<br>
> on a piece of yellow string.
>
> there, he said, when the string went slack.<br>
> there's the bottom.
>
> i had expected something<br>
> more like a bell.
>
> all that river, and the news of it<br>
> a little less weight in his hand.

## What River generated

From [round seven](../experiment/README.md#round-7), starting with “At night”.

> At night<br>
> a bee takes my place at the foot of the mast.
>
> i have to stand<br>
> all the way out to sea.

The bee line appears 12 times in the training text. See [the complete line audit](../experiment/line-overlap.json).

## What went into the model

| Files | Decision |
| --- | --- |
| [Book](tidebook.txt) · [book splits](data/book.jsonl) | Eight sections of 16 poems. Use 112 for training, eight for validation and eight for testing. |
| [Short forms](tide_tables.txt) · [variation generator](tides.py) | Fill 64 two-stanza forms with choices from the training vocabulary. Sample without repeating a complete variation. |
| [Related words](families.txt) | Initialize words in the same family near each other and gently pull them together after each update. |
| [Model and tokenizer](river.py) · [trainer](train.py) | Predict the next word, punctuation mark or line break. Use the mean of two validation losses to choose the mixed checkpoint. |
| [Selected weights](river.pt) · [metrics](metrics.json) | Epoch 13 of 22. This is the model used in the blind reading. |
| [Book-only weights](book_only/river.pt) · [metrics](book_only/metrics.json) | A separate 26-epoch run with no extra readings. Epoch 11 was selected. |
| [Sampler](generate.py) · [examples](samples.txt) | Generation uses learned weights. The sampler retries exact whole-poem repeats by default and can reuse individual lines. |
| [Offline reader](river.html) · [reader source](reader/) · [exporter](export.py) | Download the HTML and open it locally to read all 128 poems or generate with River in a browser. |

[Read the original reader notes](reader-notes.md) for standalone instructions. [Reproduce training](../experiment/decisions.md#astras-two-runs) from the project root.

![The selected epoch had a mean validation loss of 2.2311.](../experiment/river-validation.svg)
