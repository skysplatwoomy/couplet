"""Pack a self-contained offline reader, including all 4,800 new outputs."""

import base64
import html
import json
from collections import defaultdict
from itertools import chain
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from common import (
    ARMS,
    CHECK_PROMPTS,
    HERE,
    INIT,
    PROJECT,
    PROMPTS,
    PUBLISHED,
    RESULTS,
    RUNS,
    read,
)
from features import cases, confirmation, line, pool, source


def render(results=RESULTS):
    assets = PROJECT / "duel/public"
    samples = defaultdict(list)
    for r in chain(cases(), confirmation()):
        k = r["arm"]
        if k.endswith(("_heldout", "_shuffled")):
            continue
        look = pool(source(k))[0]
        hits = []
        count = 0
        for i, txt in enumerate(r["text"].split("\n")):
            check = bool(txt.strip()) and (i > 0 or k == "poet_title")
            hits.append(look[line(txt)] if check else 0)
            count += int(check)
        sample = {
            "text": r["text"],
            "seed": r["seed"],
            "hits": hits,
            "matches": sum(bool(i) for i in hits),
            "lines": count,
        }
        if k.endswith("_published"):
            sample.update(grade=PUBLISHED[r["opening"]][k.split("_")[0]]["score"])
        if r["prompt"] in CHECK_PROMPTS:
            k += "_confirm"
        samples[k].append(sample)

    summary = read(results / "summary.json")
    extra = read(results / "confirmation.json")
    assert sum(map(len, samples.values())) == 4820
    for k, ss in samples.items():
        counters = (extra if k.endswith("_confirm") else summary)["conditions"][
            k.removesuffix("_confirm")
        ]["counts"]
        assert counters["matches"] == sum(s["matches"] for s in ss)
        assert counters["lines"] == sum(s["lines"] for s in ss)
    validation = {
        f"{k}_{n}": read(RUNS / f"{k}_{n}.json")["validation"] for k in ARMS for n in INIT
    }
    data = {
        "summary": summary,
        "extra": extra,
        "validation": validation,
        "prompts": PROMPTS,
        "checkPrompts": CHECK_PROMPTS,
        "context": read(results / "integrity.json")["context"],
        "samples": samples,
    }
    page = (HERE / "report.template.html").read_text()
    for tag, f in [("FONT_NEWS", "newsreader.woff2"), ("FONT_SANS", "dm-sans.woff2")]:
        page = page.replace(tag, base64.b64encode((assets / f).read_bytes()).decode())
    credits = "\n\n".join(
        (assets / name).read_text() for name in ("dm-sans-license.txt", "newsreader-license.txt")
    )
    page = page.replace("FONT_LICENSE", html.escape(credits))
    page = page.replace("REPORT_LOGIC", (HERE / "report.js").read_text())
    page = page.replace(
        "REPORT_DATA",
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c"),
    )
    assert str(HERE.resolve()) not in page and "localhost" not in page
    return page


if __name__ == "__main__":
    page = render().encode("utf-8")
    (HERE / "report.html").write_bytes(page)
    # Repository hosts display HTML as source. Offer a single-file download too.
    entry = ZipInfo("report.html", date_time=(2026, 12, 22, 0, 0, 0))
    entry.create_system = 3
    entry.external_attr = 0o100644 << 16
    with ZipFile(HERE / "couplet-reader.zip", "w") as archive:
        archive.writestr(entry, page, compress_type=ZIP_DEFLATED, compresslevel=9)
    print("Packed", len(page), "bytes and 4,820 readable samples as HTML and ZIP")
