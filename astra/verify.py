"""Verify the shipped files on CPU. Add --audit for a 384-poem repetition check."""
import argparse
import hashlib
from itertools import islice
import json
import math
import re
import shutil
import subprocess

import torch

from export import START_SEEDS, payload
from generate import Sampler
from river import (PARAMETERS, ROOT, TEST, VALID, detokenize, fingerprint,
                   load_model, read_book, tokenize, vocabulary)
from tides import variations
from train import VALID_SHORT, batch, cross_entropy, evaluate, test_metrics


def check_run(folder, poems):
    metrics = json.loads((folder / "metrics.json").read_text())
    model, ck = load_model(folder / "river.pt")
    params = [param for param in model.parameters() if param.requires_grad]
    assert sum(t.numel() for t in params) == metrics["parameters"] == PARAMETERS
    assert all(t.isfinite().all() for t in params)
    assert metrics["sources"] == ck["sources"]
    for filename, digest in ck["sources"].items():
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest
    best = min(metrics["history"], key=lambda row: row["score"])
    assert ck["epoch"] == metrics["best_epoch"] == best["epoch"]
    train = [p for p in poems if p.number not in VALID + TEST]
    assert metrics["training_poems"] == [p.number for p in train]
    assert metrics["validation_poems"] == list(VALID) and metrics["test_poems"] == list(TEST)
    assert len(set(VALID + TEST)) == 16 and len(train) == 112
    assert ck["vocab"] == vocabulary(train)
    ids = {w: i for i, w in enumerate(ck["vocab"])}
    train_data = batch(train, ids, "cpu")
    valid_data = batch([p for p in poems if p.number in VALID], ids, "cpu")
    assert math.isclose(evaluate(model, valid_data)["loss"], metrics["validation"]["loss"],
                        rel_tol=1e-5)
    score = test_metrics(model, poems, ids, "cpu", train_data)
    for k, v in score["test"].items():
        assert math.isclose(v, metrics["test"][k], rel_tol=1e-5), k
    assert math.isclose(score["test_unigram_perplexity"], metrics["test_unigram_perplexity"],
                        rel_tol=1e-5)
    val_readings = []
    if ck["has_short"]:
        stream = variations(metrics["settings"]["seed"])
        val_readings = list(islice(stream, VALID_SHORT))
        assert math.isclose(evaluate(model, batch(val_readings, ids, "cpu"))["loss"],
                            metrics["validation_short"]["loss"], rel_tol=1e-5)
        train += list(islice(stream, metrics["readings_at_best"]))
    assert len(train) == len(set(ck["seen"]))
    assert {fingerprint(p.body) for p in train} == set(ck["seen"])
    held_out = [p for p in poems if p.number in VALID + TEST] + val_readings
    assert not {fingerprint(p.body) for p in held_out}.intersection(ck["seen"])

    # Check that later words cannot affect earlier predictions. No updates are made.
    x, y = (t[:4] for t in train_data)
    with torch.no_grad():
        torch.testing.assert_close(model(x[:, :10]), model(x)[:, :10], atol=1e-5, rtol=1e-5)
    gradients = torch.autograd.grad(cross_entropy(model(x), y), params)
    assert all(t.isfinite().all() and t.abs().sum() > 0 for t in gradients)
    print(f"{'mixed' if ck['has_short'] else 'book only'} | {PARAMETERS:,} trainable | {len(train):,} distinct texts | "
          f"test perplexity {score['test']['perplexity']:.3f}")
    return train


def check_export(sampler):
    page = (ROOT / "river.html").read_text(encoding="utf-8")
    engine = (ROOT / "reader" / "engine.js").read_text(encoding="utf-8")
    assert engine in page
    packed = re.search(r'<script id="data" type="application/json">(.*?)</script>', page)[1]
    assert json.loads(packed) == payload()
    samples = (ROOT / "samples.txt").read_text(encoding="utf-8")
    expected = []
    for part, seed in enumerate(START_SEEDS, 1):
        output = sampler.poem(seed, part)
        assert output in samples and fingerprint(output) not in sampler.seen
        expected.extend(sampler.poem(s, part) for s in (seed, 1, 2, 3))
    if shutil.which("node"):
        js = """
        const data = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
        const net = riverEngine(data);
        (async function() {
          const samples = [];
          for (let part=1;part<=8;part++) {
            for (const seed of [data.seeds[part-1],1,2,3])
              samples.push(await net.write({part,seed}));
          }
          console.log(JSON.stringify(samples));
        })();
        """
        run = subprocess.run(["node", "-e", engine + js], input=packed, text=True,
                             check=True, capture_output=True)
        assert json.loads(run.stdout) == expected
        print("Offline JavaScript matched all 32 Python samples.")
    else:
        print("Offline weights and sample text checked. Install Node 22 to compare JavaScript.")


def audit(sampler, train):
    samples = [sampler.poem(seed, part) for part in range(1, 9) for seed in range(1, 49)]
    lines = [line for text in samples for line in text.splitlines() if line]
    source = {line for p in train for line in p.body.splitlines() if line}
    original = {line for p in train if p.number for line in p.body.splitlines() if line}
    assert not any(fingerprint(s) in sampler.seen for s in samples)
    print(f"{len(set(samples))}/{len(samples)} distinct short samples, no complete copies.")
    print(f"{sum(line in source for line in lines)}/{len(lines)} lines occur in training. "
          f"Matches in the book training poems = {sum(line in original for line in lines)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    _, poems = read_book()
    assert len({p.body for p in poems}) == 128
    assert all(detokenize(tokenize(p.body)) == p.body for p in poems)
    train = check_run(ROOT, poems)
    check_run(ROOT / "book_only", poems)
    sampler = Sampler()
    check_export(sampler)
    if args.audit:
        audit(sampler, train)


if __name__ == "__main__":
    main()
