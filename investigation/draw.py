"""Generate paired continuations without changing any archived sampler or checkpoint."""

import argparse
import json
import time

import torch
from common import (
    ARMS,
    CHECK_ARMS,
    CHECK_INPUTS,
    INIT,
    INPUTS,
    PROJECT,
    PUBLISHED,
    RESULTS,
    RUNS,
)

from astra.generate import Sampler
from astra.river import detokenize, tokenize
from duel.pair import Pair, excerpt
from tools.checkpoints import load

BASIC = [
    "poet",
    "river",
    "river_book",
    "river_free",
    "river_raw",
    "river_book_raw",
    "poet_final",
    "poet_replay",
    "poet_lamp",
    "poet_noheader",
    "poet_boundary",
    "poet_050",
    "poet_060",
    "poet_090",
    "poet_title",
]
CROSS = [f"{arm}_{seed}" for seed in INIT for arm in ARMS]
EXTRA = ["poet_last050_space", "poet_last060_space", "poet_raw"]


def poet(pair, name):
    ckpt = {"poet_final": PROJECT / "opus/poet_last.pt", "poet_replay": RUNS / "replay.pt"}.get(
        name
    )
    if name in CROSS:
        ckpt = RUNS / f"{name}.pt"
    if name.startswith("poet_last"):
        ckpt = PROJECT / "opus/poet_last.pt"
    if ckpt:
        ck = load(ckpt)
        assert pair.chars == ck["chars"] and ck["cfg"] == pair.poet.cfg
        pair.poet.load_state_dict(ck["state"])
        pair.poet.eval()
    if name == "poet_lamp":
        pair.char_prefix = lambda p: "~\n# The Lamp\n" + p
    if name == "poet_noheader":
        pair.char_prefix = lambda p: p
    if name in CROSS:
        pair.char_prefix = lambda p: "~\n# Untitled\n" + p.lower()
    temp = {
        "poet_050": 0.5,
        "poet_060": 0.6,
        "poet_090": 0.9,
        "poet_last050_space": 0.5,
        "poet_last060_space": 0.6,
    }.get(name, 0.7)

    def draw(p, seed):
        if name == "poet_raw":
            # With all 60 characters allowed, stop after four visible lines.
            ids = [pair.indices[c] for c in pair.char_prefix(p)]
            rand = torch.Generator().manual_seed(seed)
            body = p
            with torch.inference_mode():
                for _ in range(384):
                    logits = pair.poet(torch.tensor([ids[-pair.poet.ctx :]]))[0, -1]
                    idx = torch.multinomial(logits.softmax(-1), 1, generator=rand).item()
                    c = pair.chars[idx]
                    if c == "~" or (
                        c == "\n" and sum(bool(s.strip()) for s in body.splitlines()) >= 4
                    ):
                        break
                    body += c
                    ids.append(idx)
            return excerpt(body, 4)
        if name == "poet_title":
            # Use only the title as in sample.py, consuming the same RNG stream
            # as the other conditions after loading the checkpoint.
            header = "~\n# " + p + "\n"
            idx = torch.tensor([[pair.indices[c] for c in header]])
            torch.manual_seed(seed)
            with torch.inference_mode():
                out = pair.poet.generate(idx, 384, temp, stop=pair.indices["~"])
            body = "".join(pair.chars[c] for c in out[0, len(header) :].tolist())
            return excerpt(body.strip(), 4)
        space = name == "poet_boundary" or name.endswith("_space")
        return pair.poet_reply(p + (" " if space else ""), seed, temp)

    return draw


def river(pair, name):
    if name == "river":
        return pair.river_reply
    if "book" in name:
        pair.river = Sampler(checkpoint=load(PROJECT / "astra/book_only/river.pt"))

    def draw(p, seed):
        canonical = detokenize(tokenize(p))
        out = pair.river.poem(
            seed,
            prompt=p,
            raw=name.endswith("_raw"),
            form="free" if "book" in name or name == "river_free" else "short",
        )
        assert out.startswith(canonical)
        return excerpt(p + out[len(canonical) :])

    return draw


def generate(name, confirm=False):
    folder = RESULTS / ("confirmation" if confirm else "samples")
    inputs = CHECK_INPUTS if confirm else INPUTS
    folder.mkdir(exist_ok=True)
    file = folder / (name + ".jsonl")
    if file.exists():
        loaded = file.read_text().splitlines()
        assert len(loaded) == len(inputs)
        return
    pair = Pair()
    start = time.monotonic()
    draw = river(pair, name) if name.startswith("river") else poet(pair, name)
    assert all(
        set(tokenize(p)) <= set(pair.river.ids) and set(p) <= set(pair.indices)
        for _, _, p, _ in inputs
    )
    if name in ("river", "poet"):
        for r in PUBLISHED:
            assert draw(r["prompt"], r["seed"]) == r[name]["text"]
    with file.with_suffix(".tmp").open("w") as f:
        for i, j, p, seed in inputs:
            out = draw(p, seed)
            if name != "poet_title":
                assert out.startswith(p)
            f.write(
                json.dumps(
                    {
                        "arm": name,
                        "opening": i,
                        "repeat": j,
                        "prompt": p,
                        "seed": seed,
                        "text": out,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    file.with_suffix(".tmp").replace(file)
    print(name, len(inputs), "draws", round(time.monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", default=["basic"])
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    choices = {"basic": CHECK_ARMS if args.confirm else BASIC, "cross": CROSS, "extra": EXTRA}
    for key in args.names:
        for name in choices.get(key, [key]):
            assert name in BASIC + CROSS + EXTRA
            assert not args.confirm or name in CHECK_ARMS
            generate(name, args.confirm)
