# Rebuilding the public artifacts

Run these commands from the project root using the [project environment](../README.md#try-it-locally). All inference and verification run on CPU.

| Command | What it does |
| --- | --- |
| `python -m tools.verify` | Reconstructs all data exports, checks four checkpoints, replays the ten pairs, and recomputes the published grades from the stored judge response. |
| `python -m tools.corpus` | Checks the split files, all short-form draws and the [line audit](../experiment/line-overlap.json). Add `--write` to recreate them. |
| `python -m tools.rounds` | Renders the [blind reading](../experiment/blind.md) and [round-by-round results](../experiment/README.md) from the saved poems and ratings. |
| `python -m tools.figures` | Rebuilds the illustrations and training curves from the playground artwork and logs. |
| `python -m tools.build_hub build/hub` | From a GitHub checkout, writes a local Hub snapshot into an empty directory. It only packages tracked filenames and does no uploading. |

The Hub export stores numeric tensors in SafeTensors and the other original fields in JSON. The exporter checks tensor names, types, values and all non-tensor metadata against the original checkpoints. The paired sampler reads either format. Use the GitHub version for standalone scripts that expect PyTorch files.
