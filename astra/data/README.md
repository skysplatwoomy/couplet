# River’s text in training order

The [source book](../tidebook.txt), [short forms](../tide_tables.txt), [word groups](../families.txt) and [sampling code](../tides.py) are the original inputs. These UTF-8 JSON Lines files were exported after the experiment. Each record has a `text` field with preserved line and stanza breaks.

| File | Records | How it was used |
| --- | ---: | --- |
| [book.jsonl](book.jsonl) | 128 | The source order, with the exact train, validation and test assignments. Each epoch reused the 112 training bodies. Section and form IDs were prefixed during encoding. Titles are metadata. |
| [variations.validation.jsonl](variations.validation.jsonl) | 192 | The first draws from the generator with seed 600. Epoch zero marks the validation set. |
| [variations.train.jsonl](variations.train.jsonl) | 18,928 | All short readings from epochs 1–13 that contributed to the selected checkpoint. |
| [variations.later.jsonl](variations.later.jsonl) | 13,104 | All additional training readings from epochs 14–22, after the selected checkpoint. |

Each short row identifies the epoch, section and draw number within that epoch. These files preserve the order of the draws. The trainer subsequently shuffled examples into batches. The book-only run used the same original book split and none of the variations. Verify these exports from the project root with `python -m tools.corpus`.
