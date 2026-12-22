"""Files, held-out splits and preselected inputs for the follow-up study."""

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
RESULTS = HERE / "results"
RUNS = HERE / "checkpoints"
for folder in (RESULTS, RUNS):
    folder.mkdir(exist_ok=True)
sys.path.insert(0, str(PROJECT))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def book(name, split="train"):
    path = "opus/data/poems.jsonl" if name == "opus" else "astra/data/book.jsonl"
    assert name in ("opus", "astra")
    return [
        r["text"].split("\n", 1)[1] if name == "opus" else r["text"]
        for r in rows(PROJECT / path)
        if r["split"] == split
    ]


def forms():
    return [r["text"] for r in rows(PROJECT / "astra/data/variations.train.jsonl")]


PUBLISHED = read(PROJECT / "duel/public/results.json")["rounds"]
ORIGINAL = [r["prompt"] for r in PUBLISHED]
ADDED = [
    "Under the",
    "By the window",
    "The old house",
    "I thought",
    "She left",
    "My hands",
    "After the rain",
    "He came",
    "We were",
    "One day",
]
PROMPTS = ORIGINAL + ADDED
rng = random.Random(20261222)
SEEDS = rng.sample(range(1, 2**31), len(PROMPTS) * 8)
assert not set(SEEDS) & {r["seed"] for r in PUBLISHED}
INPUTS = [(i, s, p, SEEDS[8 * i + s]) for i, p in enumerate(PROMPTS) for s in range(8)]
CHECK_PROMPTS = [
    "The cold fire",
    "My little room",
    "She saw the",
    "You have no",
    "A white wall",
    "One small hand",
    "No one knew",
    "They put the",
    "The moon was",
    "When I came",
    "Your old coat",
    "I walk home",
    "Down the road",
    "After the wind",
    "The sun came",
    "One more time",
    "The blue hill",
    "My small house",
    "You see the",
    "The white road",
]
CHECK_SEEDS = random.Random(86735).sample(range(1, 2**31), 160)
assert not set(CHECK_SEEDS) & (set(SEEDS) | {r["seed"] for r in PUBLISHED})
CHECK_INPUTS = [
    (i, s, p, CHECK_SEEDS[8 * i + s]) for i, p in enumerate(CHECK_PROMPTS) for s in range(8)
]
CHECK_ARMS = ("poet", "poet_last050_space", "river", "river_book")
INIT = (41, 97)
ARMS = ("opus", "opus_forms", "astra", "astra_forms")
PROBES = {
    "smol": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "pythia": ("EleutherAI/pythia-160m-deduped", "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"),
}
