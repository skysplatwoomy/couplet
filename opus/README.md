# Poet · built by Claude Opus 5.6

**High effort** · 598,400 parameters · character-level Transformer

[The shared prompt](../) · [Astra’s approach](../astra/) · [Both training recipes](../experiment/decisions.md) · [Blind reading](../experiment/)

Opus wrote 98 titled poems and taught the network to predict the next character, including spaces, line breaks and punctuation. It saved the best validation checkpoint as well as the final one.

The [first build](trace.md) took **10m 04s** and used **27,502 output tokens**. The 2,000-step training loop took 106 seconds. The [full breakdown](../experiment/usage.md) includes cache reads and character predictions.

## What Opus wrote

From “The Kettle”, the first poem in [House and Weather](poems/01_house_and_weather.txt).

> The kettle starts its little song<br>
> before the light is in the lane.<br>
> It has been singing all along<br>
> to no one, and against the rain.
>
> I set two cups. I put one back.<br>
> The habit has outlived the need.<br>
> The window goes from blue to black<br>
> to blue, a page I cannot read.

## What Poet generated

From [round seven](../experiment/README.md#round-7), starting with “At night”.

> At night it in the hill each,<br>
> and she have the map of the loves.<br>
> She buys come its a thies of the book.<br>
> The learn of the pane what you the wall.

The breaks and short words resemble the training poems. The syntax frequently breaks down. The comparison used the best held-out checkpoint.

## What went into the model

| Files | Decision |
| --- | --- |
| [House and Weather](poems/01_house_and_weather.txt) · [Sea and Creatures](poems/02_sea_and_creatures.txt) · [People and Time](poems/03_people_and_time.txt) · [Sky and Machines](poems/04_sky_and_machines.txt) | Write four collections in plain text, mark titles with `#` and separate poems with `~`. |
| [Poems with splits](data/poems.jsonl) | Hold out ten whole poems. Keep 88 for training, including their titles. |
| [Architecture](model.py) | Use three layers with four attention heads, width 128 and a 60-character alphabet. |
| [Trainer](train.py) | Shuffle poem order for each batch, sample 256-character windows, and measure validation loss every 100 steps. |
| [Selected weights](poet.pt) · [history](poet_history.json) | Step 1,000 had the lowest validation loss of 1.4912 per character. |
| [Final weights](poet_last.pt) · [training log](train.log) | Step 2,000 reached 1.5315 on the same held-out text despite lower training loss. |
| [Sampler](sample.py) | Start a new poem from a title. The shared experiment adds a neutral title before the supplied opening words. |

The history stores one array per check in the order `[step, mean training loss, validation loss]`. [Reproduce the original run](../experiment/decisions.md#opuss-run) with 2,000 steps. The original trainer’s default output path would overwrite the copy in this folder, so the example sends new weights into `runs/`.

![The selected step had a validation loss of 1.4912.](../experiment/poet-validation.svg)
