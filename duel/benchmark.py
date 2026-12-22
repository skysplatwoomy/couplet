"""Reproduce the fixed blind evaluation, and combine a judgement with its answer key."""
import argparse
from tools.checkpoints import original_digest
import json
import random

from .pair import Pair, BASE, RIVER_FILE, POET_FILE

OPENINGS = ("The first snow", "My father", "A little light", "In the garden", "I hear",
            "The last train", "At night", "We carry", "A cup of", "The wind")
EVAL = BASE/"eval"
JUDGE = "GPT 6.3 Astra"
SCALE = "1 = incoherent, 4 = serviceable with clear weaknesses, 7 = exceptional poetry"


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def dataset():
    rng = random.Random(600000)
    seeds = rng.sample(range(1, 2**31), len(OPENINGS))
    order = ["river"]*5 + ["poet"]*5
    rng.shuffle(order)
    models = Pair()
    blind, key = [], []
    for i, (prompt, seed, first) in enumerate(zip(OPENINGS, seeds, order),1):
        second = "poet" if first == "river" else "river"
        answers = models.reply(prompt, seed)["replies"]
        blind.append(dict(round=i, opening=prompt, A=answers[first], B=answers[second]))
        key.append(dict(round=i, seed=seed, A=first, B=second))
    return blind, key


def report(blind, key, judgement):
    rows = []
    assert len(blind)==len(key)==len(judgement)==10
    for i,(pair, mapping, notes) in enumerate(zip(blind,key,judgement),1):
        assert i==pair["round"]==mapping["round"]==notes["round"]
        row = dict(round=i, prompt=pair["opening"], seed=mapping["seed"])
        for side in "AB":
            grade = notes[side]
            assert type(grade["score"]) is int and 1 <= grade["score"] <= 7
            assert isinstance(grade["note"],str) and grade["note"].strip()
            row[mapping[side]] = dict(text=pair[side],score=grade["score"],note=grade["note"],side=side)
        rows.append(row)
    scores = {m:sum(r[m]["score"] for r in rows)/10 for m in ("river","poet")}
    wins = dict(river=0,poet=0,tie=0)
    for r in rows:
        a,b = r["river"]["score"],r["poet"]["score"]
        wins["river" if a>b else "poet" if b>a else "tie"] += 1
    return dict(judge=JUDGE, effort="medium", scale=SCALE, scores=scores, wins=wins,
                creators={"river": "GPT 6.3 Astra", "poet": "Claude Opus 5.6"},
                files={p.name:original_digest(p) for p in (RIVER_FILE,POET_FILE)},
                rounds=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("draw","score","verify"))
    args=parser.parse_args()
    pair_file,key_file,result_file=EVAL/"blind.json",EVAL/"key.json",BASE/"public"/"results.json"
    if args.action=="draw":
        if pair_file.exists() or key_file.exists():
            parser.error("Benchmark already fixed. Use verify to repeat the draws.")
        pairs,key=dataset()
        dump(pair_file,pairs)
        dump(key_file,key)
    else:
        pairs,key=json.loads(pair_file.read_text()),json.loads(key_file.read_text())
        result=report(pairs,key,json.loads((EVAL/"judgement.json").read_text()))
        if args.action=="score":
            dump(result_file,result)
        else:
            assert dataset()==(pairs,key)
            assert result==json.loads(result_file.read_text())
        print(result["scores"],result["wins"])
