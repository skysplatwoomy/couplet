"""Read Tide Tables. Each poem has two stanzas, with blank lines between poems."""
import random
import re

if __package__:
    from .river import Poem, ROOT
else:
    from river import Poem, ROOT

TABLES = ROOT / "tide_tables.txt"
FAMILIES = ROOT / "families.txt"


def read_tables(path=TABLES):
    groups, forms = {}, []
    section = None
    for block in path.read_text(encoding="utf-8").strip().split("\n\n\n"):
        if block.startswith(("#", "[", "@")):
            for line in block.splitlines():
                if line.startswith("["):
                    section = int(line[1:-1])
                elif line.startswith("@"):
                    key, choices = line[1:].split(" ", 1)
                    groups[key] = choices.split(" | ")
        else:
            assert section and block.count("\n\n") == 1
            forms.append((section, block))
    assert len(forms) == 64
    return groups, forms


def variations(seed, path=TABLES):
    """Yield distinct readings in a reproducible order, without using any held-out poem."""
    rng = random.Random(seed)
    groups, forms = read_tables(path)
    seen = set()
    while True:
        part, form = rng.choice(forms)
        chosen = {}

        def fill(match):
            key = match[1]
            name = key.removesuffix("2")
            if key not in chosen:
                choices = [item for item in groups[name] if item != chosen.get(name)]
                chosen[key] = rng.choice(choices)
            return chosen[key]

        body = re.sub(r"\{(\w+)\}", fill, form)
        if body not in seen:
            seen.add(body)
            yield Poem(0, part, "", body)


if __name__ == "__main__":
    from itertools import islice
    for poem in islice(variations(600), 8):
        print(poem.body, end="\n\n\n")
