"""Directly test the artifact, sampler, rubric arithmetic, split and character context."""

import math
import random
import re
import statistics
from collections import Counter

import torch
import torch.nn.functional as F
from common import PROJECT, PUBLISHED, RESULTS, RUNS, book, dump, forms, read, rows

from duel.pair import Pair, excerpt
from opus.model import PoemLM
from tools.checkpoints import load, original_digest

torch.set_num_threads(1)
D = PROJECT / "opus"
M = Pair()
abc = M.chars
ids = M.indices


def code(text):
    return torch.tensor([ids[c] for c in text])


def strings(name):
    return [r["text"] for r in rows(D / "data/poems.jsonl") if r["split"] == name]


train = strings("train")
val = strings("validation")
assert not set(train) & set(val) and len(set(train + val)) == 98
assert len(train) == 88 and len(val) == 10
train_text = "~\n" + "\n~\n".join(train) + "\n~\n"
valid_text = "~\n" + "\n~\n".join(val) + "\n~\n"
assert len(train_text) == 36205
poems = []
for p in sorted((D / "poems").glob("*.txt")):
    poems.extend(s.strip().removesuffix("\n~") for s in p.read_text().split("\n~\n") if s.strip())
random.Random(0).shuffle(poems)
assert train == poems[10:] and val == poems[:10]
hashes = {
    n: original_digest(D / n)
    for n in [
        "train.py",
        "model.py",
        "sample.py",
        "poet.pt",
        "poet_last.pt",
        "poet_history.json",
        "train.log",
    ]
}
assert hashes["poet.pt"] == read(PROJECT / "duel/public/results.json")["files"]["poet.pt"]


def text_counts(data):
    words = re.findall(r"[a-z]+(?:'[a-z]+)*", " ".join(data).lower())
    lines = [
        " ".join(line.lower().split())
        for body in data
        for line in body.splitlines()
        if line.strip()
    ]
    return {
        "poems": len(data),
        "words": len(words),
        "word_types": len(set(words)),
        "lines": len(lines),
        "exact_distinct_lines": len(set(lines)),
        "characters": sum(map(len, data)),
    }


@torch.inference_mode()
def validation(net):
    # Rebuild targets independently, never using a shifted view beyond a block.
    codeval = code(valid_text)
    total = 0.0
    for i in range(0, len(codeval) - 1, net.ctx):
        x = codeval[i : i + net.ctx + 1]
        logits = net(x[None, :-1])[0]
        total += F.cross_entropy(logits, x[1:], reduction="sum").item()
    return total / (len(codeval) - 1)


@torch.inference_mode()
def native():
    result = []
    for r in PUBLISHED:
        p = r["prompt"]
        prefix = "~\n# Untitled\n" + p
        assert M.char_prefix(p) == prefix
        torch.manual_seed(r["seed"])
        full = M.poet.generate(code(prefix)[None], 384, temp=0.7, top_k=20, stop=ids["~"])[0]
        txt = "".join(abc[j] for j in full.tolist())
        txt = excerpt(txt[len("~\n# Untitled\n") :], 4)
        assert txt == r["poet"]["text"] and txt == M.poet_reply(p, r["seed"])
        result.append({"prompt": p, "seed": r["seed"], "matches": True})
    return result


@torch.inference_mode()
def sensitivity():
    # Identical target positions for all context lengths. The model never sees
    # future characters. Exclude positions lacking the full 128-character prefix.
    w = torch.cat([code(x).unfold(0, 129, 1) for x in val], dim=0)
    out = {}
    for n in [1, 2, 4, 8, 16, 32, 64, 128]:
        loss = 0.0
        for batch in w.split(64):
            logits = M.poet(batch[:, -n - 1 : -1])[:, -1]
            loss += F.cross_entropy(logits, batch[:, -1], reduction="sum").item()
        out[n] = loss / len(w)
    return {"n": len(w), "nats": out}


@torch.inference_mode()
def prefix_test():
    out = {}
    for tag in ["own_title", "untitled", "lamp", "headerless"]:
        metrics = []
        for poem in val:
            title, body = poem.split("\n", 1)
            header = {
                "own_title": "~\n" + title + "\n",
                "untitled": "~\n# Untitled\n",
                "lamp": "~\n# The Lamp\n",
                "headerless": "",
            }[tag]
            # Score the same first 120 characters after two supplied words.
            p = re.match(r"\S+\s+\S+", body).end()
            start = p + len(header)
            seq = code(header + body)[: start + 120]
            prev = seq[:-1][None]
            logits = M.poet(prev)[0, start - 1 :]
            labels = seq[start:]
            loss = F.cross_entropy(logits, labels, reduction="none")
            metrics.append([loss.mean().item(), loss[:24].mean().item()])
        out[tag] = {
            "n_heldout": len(metrics),
            "first_120": statistics.mean(values[0] for values in metrics),
            "first_24": statistics.mean(values[1] for values in metrics),
            "per_poem": metrics,
        }
    return out


@torch.inference_mode()
def checks():
    x = code(valid_text[:256])[None]
    y = x.clone()
    y[:, 128:] = (x[:, 128:] + 7) % len(abc)
    before = M.poet(x)
    assert torch.isfinite(before).all()
    diff = (before[:, :128] - M.poet(y)[:, :128]).abs().max().item()
    assert diff < 1e-5
    status = {}
    for label, ckfile in [
        ("selected", D / "poet.pt"),
        ("last", D / "poet_last.pt"),
        ("replay_best", RUNS / "replay.pt"),
        ("replay_last", RUNS / "replay_last.pt"),
    ]:
        ck = load(ckfile)
        assert ck["chars"] == abc and all(torch.isfinite(t).all() for t in ck["state"].values())
        m = PoemLM(**ck["cfg"]).eval()
        m.load_state_dict(ck["state"])
        assert sum(p.numel() for p in m.parameters()) == 598400
        v = validation(m)
        assert abs(v - ck["val"]) < 1e-5
        status[label] = {"step": ck["step"], "recorded_nll": ck["val"], "recomputed_nll": v}
    torch.manual_seed(0)
    baseline = validation(PoemLM(**M.poet.cfg).eval())
    freq = Counter(train_text)
    ordinary = -sum(
        math.log((freq[c] + 1) / (len(train_text) + len(abc))) for c in valid_text[1:]
    ) / (len(valid_text) - 1)
    return {
        "max_causal_difference": diff,
        "checkpoints": status,
        "random_network": baseline,
        "unigram": ordinary,
    }


def score_check():
    data = read(PROJECT / "duel/eval/judgement.json")
    key = read(PROJECT / "duel/eval/key.json")
    blind = read(PROJECT / "duel/eval/blind.json")
    result = {}
    for name in ("river", "poet"):
        all_scores = []
        for side in "AB":
            scores = []
            for row, raw, order, public in zip(data, blind, key, PUBLISHED, strict=True):
                if order[side] == name:
                    assert (
                        raw[side] == public[name]["text"]
                        and row[side]["score"] == public[name]["score"]
                    )
                    scores.append(row[side]["score"])
            assert len(scores) == 5
            result[name + "_" + side] = sum(scores) / len(scores)
            all_scores += scores
        result[name] = statistics.mean(all_scores)
    return result


def main(output=RESULTS):
    source = {t: text_counts(book(t)) for t in ("astra", "opus")}
    source["forms"] = text_counts(forms())
    result = {
        "files": hashes,
        "data": source,
        "stream_chars": len(train_text),
        "attention_and_loss": checks(),
        "sampler": native(),
        "prefix": prefix_test(),
        "scores": score_check(),
        "context": sensitivity(),
        "unseen_chars": sorted(set(valid_text) - set(train_text)),
    }
    dump(output / "integrity.json", result)
    for k in ("data", "attention_and_loss", "scores", "context", "unseen_chars"):
        print(k, result[k])
    print("Native checks passed", len(result["sampler"]))
    print("Headers", [(k, v["first_120"], v["first_24"]) for k, v in result["prefix"].items()])


if __name__ == "__main__":
    main()
