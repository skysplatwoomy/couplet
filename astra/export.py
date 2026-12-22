"""Package the poems and the full-precision network in a self-contained offline reader."""
import base64
import hashlib
import json

import torch

from generate import Sampler
from river import BOOK, ROOT, HEADS, INNER, LAYERS, SPECIAL, WIDTH, load_model, read_book

READER = ROOT / "reader"
# Opening draws were selected by ear. New draws use fresh seeds.
START_SEEDS = [40, 48, 22, 4, 13, 37, 7, 44]


def payload():
    model, ck = load_model()
    sections, poems = read_book()
    assert hashlib.sha256(BOOK.read_bytes()).hexdigest() == ck["sources"][BOOK.name]
    weights = {name: base64.b64encode(t.numpy().astype("<f4").tobytes()).decode("ascii")
               for name, t in model.state_dict().items()}
    return dict(width=WIDTH, heads=HEADS, inner=INNER, layers=LAYERS, first=len(SPECIAL),
                weights=weights, sections=sections, vocab=ck["vocab"], seen=ck["seen"],
                poems=[vars(p) for p in poems], seeds=START_SEEDS)


def main():
    torch.set_num_threads(1)
    data = payload()
    sampler = Sampler()
    samples = ["THE WEIGHT OF A RIVER", "Eight selected samples from the trained model",
               "Short mode, temperature 0.88, top-p 0.94. No edits to the generated verse."]
    for part, seed in enumerate(START_SEEDS, 1):
        poem = sampler.poem(seed, part)
        assert poem
        samples.append(f"\n\n{part}   {sampler.sections[part-1]}   /   seed {seed}\n\n{poem}")
    (ROOT / "samples.txt").write_text("\n".join(samples) + "\n", encoding="utf-8")
    page = (READER / "page.html").read_text(encoding="utf-8")
    page = page.replace("/* ENGINE */", (READER / "engine.js").read_text())
    packed = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    (ROOT / "river.html").write_text(page.replace("/* DATA */", packed), encoding="utf-8")


if __name__ == "__main__":
    main()
