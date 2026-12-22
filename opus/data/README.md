# Poet’s training split

[poems.jsonl](poems.jsonl) contains the 98 original poems in the order of the fixed seed-zero split. The first ten records are validation poems. The remaining 88 are training poems. Each record includes its original source filename, position in that file, title, split and complete text with the original title line.

The [trainer](../train.py) assembled a stream using a tilde and newlines between poems, then sampled character windows from a new permutation per batch. These rows capture the exact pool of poems available to the sampler. The original per-batch permutations were not logged. Rebuild both builders’ exports from the project root with `python -m tools.corpus --write`.
