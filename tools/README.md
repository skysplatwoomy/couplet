# Rebuilding the public artifacts

Run these commands from the project root using the [project environment](../README.md#try-it-locally). All inference and verification run on CPU.

| Command | What it does |
| --- | --- |
| `python -m tools.verify` | Reconstructs data exports, checks usage records and four checkpoints, replays the ten pairs and recomputes the grades from the stored judge response. |
| `python investigation/verify.py` | Checks the ten [follow-up checkpoints](../investigation/checkpoints/), replays a sample from every setting and rebuilds the measurements and reader using the archived reference scores. Add `--all-samples --jobs 4` to regenerate all 4,800 new continuations. |
| `python -m tools.usage` | Checks both traces against the [summary](../experiment/usage.json), sums the [per-call counts](../experiment/calls.csv) and recalculates training targets from the texts, settings and logs. |
| `python -m tools.corpus` | Checks the split files, all short-form draws and the [line audit](../experiment/line-overlap.json). Add `--write` to recreate them. |
| `python -m tools.rounds` | Renders the [blind reading](../experiment/blind.md) and [round-by-round results](../experiment/README.md) from the saved poems and ratings. |
| `python -m tools.figures` | Rebuilds the illustrations, cumulative output chart and training curves from the playground artwork, call counts and logs. |
| `python -m tools.build_hub build/hub` | From a GitHub checkout, writes a local Hub snapshot with all 14 checkpoints into an empty directory. It only packages tracked filenames and does no uploading. |

The Hub export stores numeric tensors in SafeTensors and the other original fields in JSON. The exporter checks tensor names, types, values and all non-tensor metadata against the original checkpoints. The paired sampler reads either format. Use the GitHub version for standalone scripts that expect PyTorch files.
