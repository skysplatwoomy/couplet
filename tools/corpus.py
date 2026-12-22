"""Reconstruct the text inputs for both runs and audit the twenty judged poems."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import random

from astra.river import VALID, TEST, read_book
from astra.tides import variations

ROOT = Path(__file__).resolve().parents[1]
ASTRA = ROOT / "astra"
OPUS = ROOT / "opus"


def opus_rows():
    # Keep Opus's split and the exact text that went into its character encoder.
    rows = []
    for path in sorted((OPUS/"poems").glob("*.txt")):
        for i, chunk in enumerate(path.read_text(encoding="utf-8").split("\n~\n"),1):
            poem = chunk.strip().removesuffix("\n~")
            if not poem:
                continue
            assert poem.startswith("# ") and "~" not in poem
            rows.append(dict(source=path.name, number=i, title=poem.splitlines()[0][2:], text=poem))
    random.Random(0).shuffle(rows)
    for i, row in enumerate(rows):
        row["split"] = "validation" if i < 10 else "train"
    assert len(rows) == len({row["text"] for row in rows}) == 98
    return rows


def river_rows():
    sections, poems = read_book()
    return [dict(number=p.number, section=p.part, section_name=sections[p.part-1], title=p.title,
                 split="validation" if p.number in VALID else "test" if p.number in TEST else "train",
                 text=p.body) for p in poems]


def readings():
    metrics = json.loads((ASTRA/"metrics.json").read_text())
    run = metrics["settings"]
    draws = variations(run["seed"])
    for epoch in range(run["epochs"]+1):
        split = "validation" if epoch == 0 else "train" if epoch <= metrics["best_epoch"] else "later"
        size = 192 if epoch == 0 else run["readings"]
        for n, p in enumerate(itertools.islice(draws, size), 1):
            yield dict(split=split, epoch=epoch, number=n, section=p.part, text=p.body)


def line_key(s):
    # Case and whitespace are normalized. Punctuation is significant.
    return " ".join(s.casefold().split())


def overlap(book, more, opus):
    corpora = {"river": book + more, "poet": opus}
    samples = json.loads((ROOT/"duel/public/results.json").read_text())["rounds"]
    result = {}
    for model, records in corpora.items():
        training = [r["text"] for r in records if r["split"] == "train"]
        if model == "poet":
            training = [s.partition("\n")[2] for s in training]
        lines = Counter(line_key(s) for p in training for s in p.splitlines() if s.strip())
        poems = {line_key(p) for p in training}
        details = []
        for pair in samples:
            text = pair[model]["text"]
            # Compare only complete lines after the opening line. Both models receive its prefix.
            tail = [s for s in text.splitlines()[1:] if s.strip()]
            details.append(dict(round=pair["round"], excerpt_matches_whole_training_poem=line_key(text) in poems,
                                lines=[dict(line=s, training_occurrences=lines[line_key(s)]) for s in tail]))
        checks = [line for d in details for line in d["lines"]]
        result[model] = dict(lines_checked=len(checks),
                             matched_lines=sum(line["training_occurrences"] > 0 for line in checks),
                             excerpts_matching_whole_poems=sum(d["excerpt_matches_whole_training_poem"] for d in details),
                             rounds=details)
    return result


def files():
    book, extra, opus = river_rows(), list(readings()), opus_rows()
    assert Counter(row["split"] for row in book) == {"train":112, "validation":8, "test":8}
    assert Counter(row["split"] for row in extra) == {"train":18928, "validation":192, "later":13104}
    assert len(set(r["text"] for r in extra)) == len(extra)
    audit = overlap(book,extra,opus)
    for model, stats in audit.items():
        print(f'{model}: {stats["matched_lines"]} of {stats["lines_checked"]} subsequent lines appear in training, '
              f'{stats["excerpts_matching_whole_poems"]} of 10 excerpts match whole poems.')
    def jsonl(rows):
        return "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows)
    yield OPUS/"data/poems.jsonl", jsonl(opus)
    yield ASTRA/"data/book.jsonl", jsonl(book)
    for split in ("train", "later", "validation"):
        yield ASTRA/f"data/variations.{split}.jsonl", jsonl(r for r in extra if r["split"] == split)
    yield ROOT/"experiment/line-overlap.json", json.dumps(audit,ensure_ascii=False,indent=2)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true",help="Rebuild the JSON and JSONL exports")
    args = parser.parse_args()
    for path, data in files():
        if args.write:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(data.encode("utf-8"))
        if path.read_bytes() != data.encode("utf-8"):
            raise ValueError(f"{path.name} differs from source data")
        print("Checked",path.relative_to(ROOT))


if __name__ == "__main__":
    main()
