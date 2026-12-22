"""Definitions shared by the independent English-likelihood controls and overlap audit."""

import itertools
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from common import (
    CHECK_ARMS,
    CHECK_INPUTS,
    INPUTS,
    PROMPTS,
    PUBLISHED,
    RESULTS,
    book,
    forms,
    read,
    rows,
)

SAMPLES = RESULTS / "samples"
PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)*")
LIMIT = 12


def words(txt):
    return PATTERN.findall(txt.lower().replace("’", "'"))


def line(s):
    return " ".join(s.lower().split())


def parts(rec):
    tokens = words(rec["text"])
    n = 0 if rec["arm"] == "poet_title" else len(words(rec["prompt"]))
    return tokens[:n], tokens[n:]


def cases():
    for k in ("river", "poet"):
        for i, r in enumerate(PUBLISHED):
            yield {
                "arm": k + "_published",
                "opening": i,
                "repeat": 0,
                "prompt": r["prompt"],
                "seed": r["seed"],
                "text": r[k]["text"],
            }
    # Independent reference checks. Short baselines and shuffled pairs are balanced.
    rng = random.Random(8227)
    for k in ("astra", "opus"):
        texts = book(k, "validation") + (book(k, "test") if k == "astra" else [])
        for i, body in enumerate(texts):
            w = words(body)
            assert len(w) >= LIMIT + 2
            prefix = w[:2]
            tail = w[2 : 2 + LIMIT]
            shuf = tail.copy()
            rng.shuffle(shuf)
            for tag, cont in (("heldout", tail), ("shuffled", shuf)):
                yield {
                    "arm": k + "_" + tag,
                    "opening": i,
                    "repeat": 0,
                    "prompt": " ".join(prefix),
                    "seed": 0,
                    "text": " ".join(prefix + cont),
                }
    for file in sorted(SAMPLES.glob("*.jsonl")):
        rr = list(rows(file))
        assert len(rr) == len(INPUTS)
        for rec, (i, j, p, s) in zip(rr, INPUTS, strict=True):
            assert (rec["opening"], rec["repeat"], rec["prompt"], rec["seed"]) == (i, j, p, s)
            assert rec["arm"] == file.stem
            yield rec


def source(arm):
    if arm.startswith("river"):
        return "astra" if "book" in arm else "astra_forms"
    if arm.startswith("poet"):
        return "opus"
    return arm.rsplit("_", 1)[0]


def confirmation():
    for arm in CHECK_ARMS:
        path = RESULTS / "confirmation" / (arm + ".jsonl")
        for r, (i, j, p, s) in zip(rows(path), CHECK_INPUTS, strict=True):
            assert (r["arm"], r["opening"], r["repeat"], r["prompt"], r["seed"]) == (
                arm,
                i,
                j,
                p,
                s,
            )
            assert len(words(p)) == 3 and not any(p.startswith(pr) for pr in PROMPTS)
            for name in ("astra_forms", "opus"):
                _, v, t = pool(name)
                assert set(words(p)) <= v and tuple(words(p)) not in t
            yield r


@lru_cache(maxsize=6)
def pool(name):
    books = book(name.split("_")[0])
    texts = books + (forms() if name.endswith("_forms") else [])
    ls = Counter(
        line(text_line) for text in texts for text_line in text.splitlines() if text_line.strip()
    )
    known = set()
    trigrams = set()
    for t in texts:
        w = words(t)
        known.update(w)
        trigrams.update(zip(w, w[1:], w[2:]))
    return ls, known, trigrams


@lru_cache(maxsize=1)
def english():
    d = set()
    for name in ("american-english", "british-english"):
        path = Path("/usr/share/dict") / name
        d.update(path.read_text().lower().splitlines())
    return d


@lru_cache(maxsize=1)
def recorded_words():
    file = RESULTS / "lexical-checks.json"
    if not file.exists():
        return {}
    record = read(file)
    return {
        **dict.fromkeys(record["observed_in_dictionary"], True),
        **dict.fromkeys(record["observed_outside_dictionary"], False),
    }


def recognized(word):
    seen = recorded_words()
    if word in seen:
        return seen[word]
    return word in english()


def metrics(r):
    a, b = parts(r)
    first = b[:LIMIT]
    out = {
        "n_words": len(b),
        "n_first": len(first),
        "opening_changed": bool(a and a != words(r["prompt"])),
        "repeat_bigrams": sum(x == y for x, y in itertools.pairwise(b)),
        "repeat_trigrams": max(0, len(b) - 2) - len(set(zip(b, b[1:], b[2:]))),
        "word_types": len(set(b)),
        "dict_misses": sum(not recognized(w) for w in first),
    }
    if r["arm"].endswith(("_heldout", "_shuffled")):
        return out
    d, v, t = pool(source(r["arm"]))
    lines = [line(text_line) for text_line in r["text"].splitlines() if text_line.strip()]
    if r["arm"] != "poet_title":
        lines = lines[1:]
    out.update(
        lines=len(lines),
        matches=sum(text_line in d for text_line in lines),
        unseen=sum(w not in v for w in first),
        novel=sum(w not in v and not recognized(w) for w in first),
        trigrams=max(0, len(first) - 2),
        known_tri=sum(g in t for g in zip(first, first[1:], first[2:])),
    )
    return out
