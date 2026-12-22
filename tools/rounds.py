"""Render the complete anonymous evaluation as a readable, static Markdown report."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verse(text):
    return "\n".join("> "+line+"<br>" if line else ">" for line in text.splitlines()).removesuffix("<br>")


def render():
    results = json.loads((ROOT/"duel/public/results.json").read_text())
    matches = json.loads((ROOT/"experiment/line-overlap.json").read_text())
    parts = ['''# The blind reading

[Shared brief](../) · [Training decisions](decisions.md) · [Blind pairs](../duel/eval/blind.json) · [Rubric](../duel/eval/rubric.txt) · [Returned ratings](../duel/eval/judgement.json) · [Answer key](../duel/eval/key.json)

**Who did what?** GPT 6.3 Astra at persistent effort built River. Claude Opus 5.6 at high effort built Poet. Later, Astra set up ten fixed openings. A separate GPT 6.3 Astra session with **medium effort** rated the anonymous texts. The judge saw the supplied opening and the poems labeled A and B. Each model appeared first exactly five times.

Both models got the same opening and seed in each round. The samplers use different random number generators. River used short form, a seeded section, temperature 0.88, top-p 0.94 and its ordinary repeat filters. Poet used a neutral “Untitled” header, temperature 0.70 and top-k 20. The [adapter](../duel/pair.py) preserved the supplied opening’s capitalization and kept up to four nonblank lines. Spelling, grammar and line breaks below come from the samples.

The judge rated connection to the opening, coherent language, imagery, and sound or line breaks equally. Each poem received one integer grade from 1 to 7, with ties allowed. A 1 meant incoherent, a 4 meant serviceable with clear weaknesses and a 7 meant exceptional. The mean is the sum of ten grades divided by ten.

| Round | Opening | River | Poet |
| ---: | --- | ---: | ---: |''']
    for r in results["rounds"]:
        n=r["round"]
        parts.append(f'| {n} | [{r["prompt"]}](#round-{n}) | {r["river"]["score"]} | {r["poet"]["score"]} |')
    parts.append(f'| | **Mean out of 7** | **{results["scores"]["river"]:.1f}** | **{results["scores"]["poet"]:.1f}** |')
    parts.append("""
### How much language was already in the training data?

The [line audit](line-overlap.json) skips each poem’s first line because the opening was supplied. It checks every later nonblank line against whole lines in that model’s training pool. It ignores case and repeated whitespace but keeps punctuation. The number of matches counts output lines, so a line counts once even when it appeared hundreds of times during training. We checked the two selected checkpoints’ corpora, excluded validation and test poems and omitted titles.

River reused 18 of 29 such lines. Poet reused 0 of 30. No complete excerpt matched a whole training poem under this normalization. An exact line match does not establish how a model arrived at that line. River has a much larger pool of repetitive examples. The judge was given no overlap information.

The builder that designed River also prepared the test, and the same model family supplied the judge. Anonymizing the sides reduces one source of bias. The result still reflects one judge, a small sample and two different training and sampling recipes. Each note below comes from the original judge response.
""")
    for r in results["rounds"]:
        n=r["round"]
        parts.append(f'## Round {n}\n\n**{r["prompt"]}** · Seed `{r["seed"]}`\n')
        for m in ("river","poet"):
            grade = r[m]
            lines = matches[m]["rounds"][n-1]["lines"]
            count = sum(x["training_occurrences"]>0 for x in lines)
            parts.append(f'### {m.title()} · {grade["score"]}/7 · side {grade["side"]}\n')
            parts.append(verse(grade["text"])+"\n")
            parts.append(f'*Judge* — {grade["note"]}\n')
            parts.append(f'{count} of {len(lines)} subsequent lines appear in the training set.\n')
    parts.append("[Back to the comparison](../) · [Machine-readable results](../duel/public/results.json)\n")
    return "\n".join(parts)


def blind_reading():
    """Let people read the exact anonymous order before revealing the judge's notes."""
    pairs = json.loads((ROOT/"duel/eval/blind.json").read_text())
    report = json.loads((ROOT/"duel/public/results.json").read_text())
    out = ["# Which poem would you choose?",
           "Here are the same ten pairs the judge saw. Each pair begins with the same few words. "
           "Read both poems, then open the disclosure below each pair to see the writers and ratings. "
           "A and B change places across rounds.",
           "If you want to score them yourself, give each poem 1 to 7 points. "
           "Weigh how well it continues the opening, how the words hold together, the images, and the rhythm. "
           "Allow ties. Keep the disclosures closed until the end for a blind reading.",
           " · ".join(f"[{i}](#pair-{i})" for i in range(1,11))]
    for pair,row in zip(pairs,report["rounds"],strict=True):
        n = pair["round"]
        out.extend([f"## Pair {n}", f'Opening words **“{pair["opening"]}”**'])
        by_side = {row[m]["side"]:m for m in ("river","poet")}
        for side in "AB":
            assert pair[side] == row[by_side[side]]["text"]
            out.extend([f"**{side}**",verse(pair[side])])
        out.append(f"<details>\n<summary>Reveal pair {n} and the judge’s notes</summary>")
        for side in "AB":
            m = by_side[side]
            author = report["creators"][m]
            grade = row[m]
            out.append(f'**{side} · {m.title()} by {author} · {grade["score"]}/7**\n\n{grade["note"]}')
        out.append("</details>")
    out.extend(["## After the reading",
                "[All scores and the line audit](README.md) · [How the models were trained](decisions.md) · [Original anonymous input](../duel/eval/blind.json)"])
    return "\n\n".join(out)+"\n"


if __name__ == "__main__":
    (ROOT/"experiment/README.md").write_text(render(),encoding="utf-8")
    (ROOT/"experiment/blind.md").write_text(blind_reading(),encoding="utf-8")
