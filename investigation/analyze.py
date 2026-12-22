"""Recompute numeric summaries and paired, prompt-level resampling intervals."""

import argparse
import csv
from collections import defaultdict
from statistics import mean

import numpy as np
from common import ARMS, INIT, PROBES, RESULTS, RUNS, dump, read, rows
from features import cases, confirmation, metrics
from probe import digest, normalized

N = 10000


def collect(partial=False, confirm=False):
    data = defaultdict(list)
    caches = {}
    for model in PROBES:
        path = RESULTS / f"{model}.jsonl"
        if path.exists():
            caches[model] = {r["sha256"]: r["per_word"] for r in rows(path)}
        else:
            assert partial
    unavailable = []
    for r in confirmation() if confirm else cases():
        a, b = normalized(r)
        k = digest(a, b)
        m = metrics(r)
        rec = {**r, **m}
        for model in PROBES:
            rec[model] = caches.get(model, {}).get(k)
            if b and rec[model] is None:
                unavailable.append((model, r["arm"]))
        data[r["arm"]].append(rec)
    if unavailable and not partial:
        raise ValueError(f"{len(unavailable)} missing likelihoods, starting with {unavailable[0]}")
    return data


def aggregate(records, partial=False):
    def total(q):
        return sum(r[q] for r in records)

    summed = {
        k: total(k)
        for k in (
            "n_words",
            "n_first",
            "dict_misses",
            "opening_changed",
            "lines",
            "matches",
            "unseen",
            "novel",
            "known_tri",
            "trigrams",
        )
        if k in records[0]
    }
    stats = {
        "n": len(records),
        "counts": summed,
        "mean_words": total("n_words") / len(records),
        "empty": sum(r["n_first"] == 0 for r in records),
        "short": sum(r["n_first"] < 12 for r in records),
        "dict_miss_pct": 100 * total("dict_misses") / max(1, total("n_first")),
        "any_dict_miss": sum(r["dict_misses"] > 0 for r in records),
        "repeated_trigram": sum(r["repeat_trigrams"] > 0 for r in records),
        "unchanged_opening": sum(not r["opening_changed"] for r in records),
    }
    if "matches" in records[0]:
        stats.update(
            line_pct=100 * total("matches") / max(1, total("lines")),
            trigram_pct=100 * total("known_tri") / max(1, total("trigrams")),
            any_line_reuse=sum(r["matches"] > 0 for r in records),
        )
    for model in PROBES:
        vals = [r[model] for r in records if r[model] is not None]
        if len(vals) != len(records) - stats["empty"] and partial:
            continue
        if vals:
            stats[model] = mean(vals)
            for tag, include in [
                ("original", lambda r: r["opening"] < 10),
                ("extra", lambda r: r["opening"] >= 10),
            ]:
                q = [r[model] for r in records if include(r) and r[model] is not None]
                if q:
                    stats[model + "_" + tag] = mean(q)
    return stats


def interval(samples):
    # The opening, not one generated continuation, is the resampled unit.
    x = np.array(samples, dtype=np.float64)
    rng = np.random.default_rng(4137)
    samples = rng.choice(x, size=(N, len(x)), replace=True).mean(axis=1)
    return {
        "mean": float(x.mean()),
        "lo": float(np.quantile(samples, 0.025)),
        "hi": float(np.quantile(samples, 0.975)),
        "positive": int((x > 0).sum()),
        "n_openings": len(x),
    }


def paired(left, right, measure, condition=None):
    differences = defaultdict(list)
    ds = []
    for a, b in zip(left, right, strict=True):
        assert (a["opening"], a["repeat"], a["seed"]) == (b["opening"], b["repeat"], b["seed"])
        if a[measure] is None or b[measure] is None or (condition and not condition(a, b)):
            continue
        delta = a[measure] - b[measure]
        ds.append(delta)
        differences[a["opening"]].append(delta)
    if not differences:
        return None
    summary = interval([mean(x) for x in differences.values()])
    summary.update(pairs=len(ds), pairs_positive=sum(d > 0 for d in ds))
    return summary


def shuffle_pairs(data, model):
    held = [r for k in ("astra", "opus") for r in data[k + "_heldout"]]
    shuffled = [r for k in ("astra", "opus") for r in data[k + "_shuffled"]]
    diff = [s[model] - h[model] for h, s in zip(held, shuffled, strict=True)]
    return {
        "prefer_real": sum(x > 0 for x in diff),
        "pairs": len(diff),
        "mean_real": mean(r[model] for r in held),
        "mean_shuffled": mean(r[model] for r in shuffled),
    }


def matched(data, model):
    results = {}
    for name in sorted(data):
        if name in ("poet", "poet_title") or name.endswith(("_heldout", "_shuffled", "_published")):
            continue
        results["poet_minus_" + name] = paired(data["poet"], data[name], model)
    results["book_minus_short"] = paired(data["river_book"], data["river"], model)
    results["free_minus_short"] = paired(data["river_free"], data["river"], model)
    results["published"] = paired(data["poet_published"], data["river_published"], model)
    for title, fn in [
        ("dictionary_only", lambda a, b: max(a["dict_misses"], b["dict_misses"]) == 0),
        ("no_match", lambda a, b: max(a["matches"], b["matches"]) == 0),
        ("full_length", lambda a, b: min(a["n_first"], b["n_first"]) == 12),
        (
            "all_controls",
            lambda a, b: all(
                r["n_first"] == 12
                and not r["opening_changed"]
                and not r["dict_misses"]
                and not r["matches"]
                for r in (a, b)
            ),
        ),
    ]:
        results[title] = paired(data["poet"], data["river"], model, fn)
    return results


def crossed(data, model):
    out = {}
    for source in ("opus", "astra", "both"):
        with_forms, plain = [], []
        for name in ("opus", "astra") if source == "both" else (source,):
            for seed in INIT:
                plain.extend(data[f"{name}_{seed}"])
                with_forms.extend(data[f"{name}_forms_{seed}"])
                out[f"{name}_{seed}"] = paired(
                    data[f"{name}_{seed}"], data[f"{name}_forms_{seed}"], model
                )
        out[source] = paired(plain, with_forms, model)
        out[source + "_strict"] = paired(
            plain,
            with_forms,
            model,
            lambda a, b: all(
                r["n_first"] == 12
                and not r["dict_misses"]
                and not r["matches"]
                and not r["opening_changed"]
                for r in (a, b)
            ),
        )
    return out


def draw_check(data, model):
    # Compare one published set to paired fresh draws over the same ten prompts.
    rng = np.random.default_rng(554174)

    def array(a):
        return np.array([r[model] for r in data[a] if r["opening"] < 10], dtype=float).reshape(
            10, 8
        )

    gap = array("poet") - array("river")
    samples = gap[np.arange(10), rng.integers(8, size=(N, 10))].mean(axis=1)
    pub = mean(r[model] for r in data["poet_published"]) - mean(
        r[model] for r in data["river_published"]
    )
    return {
        "fresh_mean": float(gap.mean()),
        "published": pub,
        "fresh_percentile": float(100 * (samples <= pub).mean()),
        "fresh_lo": float(np.quantile(samples, 0.025)),
        "fresh_hi": float(np.quantile(samples, 0.975)),
    }


def main(partial=False, output=RESULTS):
    data = collect(partial)
    stats = {k: aggregate(rr, partial) for k, rr in data.items()}
    for k, s in stats.items():
        print(
            f"{k:<20s} {s['n']:3} {s.get('smol', 0):5.3f} {s.get('pythia', 0):5.3f}"
            f" matched {s.get('line_pct', 0):4.1f}%  absent {s['dict_miss_pct']:.1f}%  "
            f"changed {s['counts']['opening_changed']:3} short {s['short']:3} empty {s['empty']}"
        )
    if partial:
        return
    assert len(data) == 32
    for s in INIT:
        tests = [read(RUNS / f"{arm}_{s}.json") for arm in ARMS]
        assert len({t["init_sha256"] for t in tests}) == 1
        assert all(t["training_targets"] == 16384000 for t in tests)
    assert all(
        v["n"] == 160
        for k, v in stats.items()
        if not k.endswith(("_published", "_shuffled", "_heldout"))
    )
    features = [
        {k: v for k, v in r.items() if k not in ("text", "prompt")}
        for rr in data.values()
        for r in rr
    ]
    with (output / "measurements.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(features[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(features)
    report = {"conditions": stats}
    for model in PROBES:
        report[model] = {
            "pairs": matched(data, model),
            "crossover": crossed(data, model),
            "draw_check": draw_check(data, model),
            "calibration": shuffle_pairs(data, model),
        }
    dump(output / "summary.json", report)
    fresh = collect(confirm=True)
    confirmation_report = {"conditions": {k: aggregate(rr) for k, rr in fresh.items()}}
    for scores in confirmation_report["conditions"].values():
        for k in PROBES:
            for suffix in ("_extra", "_original"):
                scores.pop(k + suffix, None)
    for measure in PROBES:
        confirmation_report[measure] = {
            a + "_minus_" + b: paired(fresh[a], fresh[b], measure)
            for a, b in (
                ("poet", "river"),
                ("poet", "river_book"),
                ("poet", "poet_last050_space"),
                ("poet_last050_space", "river"),
                ("poet_last050_space", "river_book"),
            )
        }
    dump(output / "confirmation.json", confirmation_report)
    with (output / "confirm_measurements.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(features[0]), lineterminator="\n")
        writer.writeheader()
        for rr in fresh.values():
            for r in rr:
                writer.writerow({k: v for k, v in r.items() if k not in ("text", "prompt")})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--partial", action="store_true")
    main(p.parse_args().partial)
