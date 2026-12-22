"""Common adapter for River and Poet. The models stay outside the web root."""
from pathlib import Path
import unicodedata

import torch

from astra.generate import Sampler
from astra.river import detokenize, tokenize
from opus.model import PoemLM
from tools.checkpoints import load

BASE = Path(__file__).resolve().parent
POET_FILE = BASE.parent / "opus" / "poet.pt"
RIVER_FILE = BASE.parent / "astra" / "river.pt"


def clean_prompt(value):
    if not isinstance(value, str):
        raise ValueError("An opening line is required.")
    text = " ".join(value.split())
    if not text:
        raise ValueError("Write a few words to start the poem.")
    if len(text) > 120 or len(tokenize(text)) > 32:
        raise ValueError("Try a shorter opening, up to 120 characters and 32 tokens.")
    if not all(c.isprintable() for c in text):
        raise ValueError("Use ordinary text for your opening.")
    return text


def excerpt(text, lines=4):
    result = []
    count = 0
    for line in text.splitlines():
        result.append(line.rstrip())
        count += int(bool(line.strip()))
        if count == lines:
            break
    return "\n".join(result).strip()


class Pair:
    def __init__(self):
        torch.set_num_threads(1)
        self.river = Sampler(checkpoint=load(RIVER_FILE))
        checkpoint = load(POET_FILE)
        self.poet = PoemLM(**checkpoint["cfg"])
        self.poet.load_state_dict(checkpoint["state"])
        self.poet.eval()
        self.chars = checkpoint["chars"]
        self.indices = {ch: i for i, ch in enumerate(self.chars)}
        self.sizes = {name: sum(p.numel() for p in net.parameters())
                      for name, net in [("river", self.river.model), ("poet", self.poet)]}
        assert self.sizes == {"river":600000, "poet":598400} and checkpoint["step"] == 1000

    def char_prefix(self, prompt):
        text = prompt.replace("’", "'").replace("“", '"').replace("”", '"').replace("—", "-")
        text = "".join(c for c in unicodedata.normalize("NFKD", text)
                       if not unicodedata.combining(c))
        body = "".join(c if c in self.indices and c not in "#~" else
                       c.lower() if c.lower() in self.indices and c not in "#~" else "?"
                       for c in text)
        return "~\n# Untitled\n" + body

    @torch.inference_mode()
    def poet_reply(self, prompt, seed, temperature=0.7, lines=4):
        # Same top-20 sampler as Poet, with a request-local RNG for reproducibility.
        prefix = self.char_prefix(prompt)
        seq = [self.indices[c] for c in prefix]
        generator = torch.Generator(device="cpu").manual_seed(seed)
        out = []
        complete = 0
        nonempty = True
        for _ in range(384):
            logits = self.poet(torch.tensor([seq[-self.poet.ctx:]]))[0, -1] / temperature
            cutoff = logits.topk(20).values[-1]
            probs = logits.masked_fill(logits < cutoff, -1e9).softmax(-1)
            token = torch.multinomial(probs, 1, generator=generator).item()
            ch = self.chars[token]
            if ch == "~":
                break
            if ch == "\n":
                complete += int(nonempty)
                if complete >= lines:
                    break
                nonempty = False
            elif not ch.isspace():
                nonempty = True
            out.append(ch)
            seq.append(token)
        return excerpt(prompt + "".join(out), lines)

    def river_reply(self, prompt, seed, temperature=0.88, lines=4):
        canonical = detokenize(tokenize(prompt))
        text = self.river.poem(seed, prompt=prompt, temperature=temperature)
        # Keep the user's spelling and case for the supplied words on both sides.
        assert text.startswith(canonical)
        return excerpt(prompt + text[len(canonical):], lines)

    def reply(self, text, seed, target="both", warmth=1.0, lines=4):
        prompt = clean_prompt(text)
        if target not in ("river", "poet", "both"):
            raise ValueError("Choose River, Poet or both.")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Use a 32-bit unsigned integer for the seed.")
        if type(warmth) not in (int,float) or not 0.6 <= warmth <= 1.4:
            raise ValueError("Choose a temperature multiplier between 0.6 and 1.4.")
        if type(lines) is not int or lines not in (4,8):
            raise ValueError("Choose four or eight lines.")
        replies = {}
        if target != "poet":
            replies["river"] = self.river_reply(prompt, seed, 0.88 * warmth, lines)
        if target != "river":
            replies["poet"] = self.poet_reply(prompt, seed, 0.70 * warmth, lines)
        return {"prompt":prompt,"seed":seed,"replies":replies}
