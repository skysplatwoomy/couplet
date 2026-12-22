"""Generate verse locally. The checkpoint contains everything required for sampling."""
import argparse
import math
from pathlib import Path
import secrets
import sys

import torch

if __package__:
    from .river import (EOS, FREE, MODEL, SHORT, SPECIAL, UNK, detokenize, fingerprint,
                   load_model, tokenize)
else:
    from river import (EOS, FREE, MODEL, SHORT, SPECIAL, UNK, detokenize, fingerprint,
                   load_model, tokenize)


def uniform(seed):
    """A small reproducible random stream shared with the offline reader."""
    mask = 0xFFFFFFFF
    state = seed & mask
    while True:
        state = (state + 0x6D2B79F5) & mask
        x = ((state ^ (state >> 15)) * (state | 1)) & mask
        x ^= (x + (x ^ (x >> 7)) * (x | 61)) & mask
        yield (x ^ (x >> 14)) / 4294967296


def choose(logits, blocked, temperature, top_p, random_value):
    ranked = sorted((i for i in range(len(logits)) if i not in blocked),
                    key=logits.__getitem__, reverse=True)
    high = logits[ranked[0]]
    weights = [math.exp((logits[i] - high) / temperature) for i in ranked]
    limit = sum(weights) * top_p
    mass = 0.0
    for weight in weights:
        mass += weight
        if mass >= limit:
            break
    target = random_value * mass
    for idx, weight in zip(ranked, weights):
        target -= weight
        if target <= 0:
            return idx
    return ranked[-1]


class Sampler:
    def __init__(self, path=MODEL, *, checkpoint=None):
        self.model, data = load_model(path, checkpoint=checkpoint)
        self.vocab = data["vocab"]
        self.ids = {word: i for i, word in enumerate(self.vocab)}
        self.sections = data["sections"]
        self.seen = set(data["seen"])
        self.has_short = data["has_short"]

    @torch.inference_mode()
    def poem(self, seed, section=None, form="short", temperature=0.88, top_p=0.94,
             prompt="", raw=False):
        if not (math.isfinite(temperature) and temperature > 0 and 0 < top_p <= 1):
            raise ValueError("Temperature must be positive and top-p must lie in (0, 1].")
        if form not in ("short", "free") or section not in (None, *range(1, 9)):
            raise ValueError("Choose short or free and a section from 1 to 8.")
        stream = uniform(seed)
        part = section if section else 1 + int(next(stream) * 8)
        style = SHORT if form == "short" and self.has_short else FREE
        words = tokenize(prompt.strip())
        if len(words) > 32:
            raise ValueError("Use at most 32 prompt tokens, including punctuation.")
        prefix = [part + 2, style] + [self.ids.get(w, UNK) for w in words]
        blocked = set(range(len(SPECIAL))) - {EOS}
        nl = self.ids["\n"]
        for _ in range(16):
            tokens = prefix.copy()
            for _ in range(96 - len(words)):
                logits = self.model(torch.tensor([tokens]), last_only=True)[0].tolist()
                skip = blocked.copy()
                if not raw:
                    # Do not let generation get stuck in a run of one token.
                    if len(tokens) > 2 and (tokens[-1] != nl or tokens[-2] == nl):
                        skip.add(tokens[-1])
                    if len(tokens) == 2:
                        skip.update((EOS, nl))
                idx = choose(logits, skip, 1.0 if raw else temperature,
                             1.0 if raw else top_p, next(stream))
                if idx == EOS:
                    break
                tokens.append(idx)
            body = detokenize(words + [self.vocab[i] for i in tokens[len(prefix):]]).strip()
            if raw or (len(tokens) > len(prefix) and fingerprint(body) not in self.seen):
                return body
        raise RuntimeError("Only exact repeats were sampled. Try another seed or higher temperature.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, type=Path)
    parser.add_argument("--section", type=int, choices=range(1, 9), help="omit for a random section")
    parser.add_argument("--form", choices=("short", "free"), default="short")
    parser.add_argument("--prompt", default="", help="opening words, normalized to lowercase")
    parser.add_argument("--seed", type=int, help="repeat a particular draw")
    parser.add_argument("--temperature", type=float, default=0.88)
    parser.add_argument("--top-p", type=float, default=0.94)
    parser.add_argument("--count", type=int, default=1, help="successive seeds")
    parser.add_argument("--raw", action="store_true", help="full distribution with no repeat filters")
    parser.add_argument("--sections", action="store_true", help="list section numbers and exit")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sampler = Sampler(args.model)
    if args.sections:
        for i, name in enumerate(sampler.sections, 1):
            print(i, name)
        return
    if args.count < 1:
        parser.error("count must be positive")
    unknown = sorted(set(tokenize(args.prompt)) - sampler.ids.keys())
    if unknown:
        print("Unfamiliar prompt tokens are treated as unknown:", *unknown, file=sys.stderr)
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    try:
        for i in range(args.count):
            text = sampler.poem(seed + i, args.section, args.form, args.temperature,
                                args.top_p, args.prompt, args.raw)
            if i:
                print("\n—\n")
            print(text)
    except (ValueError, RuntimeError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
