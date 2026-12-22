"""Poem reader, word tokenizer and causal language model for The Weight of a River."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
BOOK = ROOT / "tidebook.txt"
MODEL = ROOT / "river.pt"
# One randomly chosen validation and test poem per section, fixed before training.
VALID = (14, 27, 36, 51, 68, 94, 107, 116)
TEST = (6, 19, 44, 57, 80, 85, 109, 127)
FREE, EOS, UNK, SHORT = 0, 1, 2, 11
SPECIAL = ["<free>", "<end>", "<unk>"] + [f"<part{i}>" for i in range(1, 9)] + ["<short>"]
WIDTH, HEADS, INNER, LAYERS = 160, 5, 368, 2
PARAMETERS = 600_000


@dataclass(frozen=True)
class Poem:
    number: int
    part: int
    title: str
    body: str


def read_book(path=BOOK):
    sections = re.split(r"(?m)^[IVX]+ +([A-Z ]+)\n\n", path.read_text(encoding="utf-8"))
    names = [name.title().replace(" Of ", " of ").replace(" The ", " the ")
             for name in sections[1::2]]
    poems = []
    for part, section in enumerate(sections[2::2], 1):
        for chunk in section.strip().split("\n\n\n"):
            heading, body = chunk.split("\n\n", 1)
            number, title = heading.split(maxsplit=1)
            poems.append(Poem(int(number), part, title, body.strip()))
    assert len(names) == 8 and [p.number for p in poems] == list(range(1, 129))
    return names, poems


def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)*|\n|[^\s]", text.lower().replace("’", "'"))


def detokenize(tokens):
    text = " ".join(tokens)
    return re.sub(r" *\n *", "\n", re.sub(r" +([.,?!])", r"\1", text))


def vocabulary(poems):
    counts = Counter(t for p in poems for t in tokenize(p.body))
    return SPECIAL + sorted(counts, key=lambda t: (-counts[t], t))


def encode(poem, ids):
    return [2 + poem.part, FREE if poem.number else SHORT, *(ids.get(t, UNK) for t in tokenize(poem.body)), EOS]


class Block(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(nn.Linear(WIDTH, INNER, bias=False), nn.GELU(),
                                nn.Linear(INNER, WIDTH, bias=False))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, mask):
        batch, time, _ = x.shape

        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

        qkv = self.qkv(self.norm1(x)).view(batch, time, 3, HEADS, WIDTH // HEADS)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = (rotate(q) @ rotate(k).transpose(-1, -2)) * (q.size(-1) ** -0.5)
        weights = scores.masked_fill(mask, -torch.inf).softmax(-1)
        mix = (weights @ v).transpose(1, 2).reshape(batch, time, WIDTH)
        x = x + self.drop(self.out(mix))
        return x + self.drop(self.ff(self.norm2(x)))


class River(nn.Module):
    """Pre-norm Transformer with rotary position encoding and a shared word table."""
    def __init__(self, vocab_size, dropout=0.0, context=128):
        super().__init__()
        self.word = nn.Embedding(vocab_size, WIDTH)
        self.start = nn.LayerNorm(WIDTH)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dropout) for _ in range(LAYERS))
        self.end = nn.LayerNorm(WIDTH, bias=False)
        head = WIDTH // HEADS
        angles = torch.outer(torch.arange(context), 10000 ** (-torch.arange(0, head, 2) / head))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        self.register_buffer("mask", torch.ones(context, context, dtype=torch.bool).triu(1),
                             persistent=False)
        nn.init.normal_(self.word.weight, std=0.055)

    def forward(self, indices, last_only=False):
        n = indices.size(1)
        x = self.drop(self.start(self.word(indices)))
        for block in self.blocks:
            x = block(x, self.cos[:n], self.sin[:n], self.mask[:n, :n])
        if last_only:
            x = x[:, -1]
        return F.linear(self.end(x), self.word.weight)


def load_model(path=MODEL, *, checkpoint=None):
    data = checkpoint if checkpoint is not None else torch.load(path, map_location="cpu", weights_only=True)
    net = River(len(data["vocab"]))
    net.load_state_dict(data["weights"])
    assert sum(p.numel() for p in net.parameters()) == PARAMETERS
    return net.eval(), data


def fingerprint(body):
    """A compact ID for checking whole-poem duplicates, independent of the model."""
    return hashlib.sha256(body.strip().encode("utf-8")).hexdigest()[:16]
