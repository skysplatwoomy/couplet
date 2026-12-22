"""Reproduce the follow-up from the public files, without rewriting the archive."""

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from common import ARMS, CHECK_ARMS, HERE, INIT, RESULTS, RUNS, read, rows


def replay(setting):
    folder, name, full = setting
    from draw import Pair, poet, river

    pair = Pair()
    draw = (river if name.startswith("river") else poet)(pair, name)
    count = 0
    for r in rows(RESULTS / folder / f"{name}.jsonl"):
        actual = draw(r["prompt"], r["seed"])
        assert actual == r["text"], (folder, name, r["opening"], r["seed"])
        count += 1
        if not full:
            break
    assert count == (160 if full else 1)
    return count


def check_draws(full, jobs):
    from draw import BASIC, CROSS, EXTRA

    settings = [("samples", k, full) for k in BASIC + CROSS + EXTRA]
    settings += [("confirmation", k, full) for k in CHECK_ARMS]
    # The title-only condition generates up to 384 characters before clipping.
    settings.sort(key=lambda s: s[1] != "poet_title")
    for folder in ("samples", "confirmation"):
        assert {k for f, k, _ in settings if f == folder} == {
            p.stem for p in (RESULTS / folder).glob("*.jsonl")
        }
    if jobs == 1:
        count = sum(map(replay, settings))
    else:
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            count = sum(pool.map(replay, settings))
    print(
        f"Matched {count:,} continuations across {len(settings)} settings and test sets.",
        flush=True,
    )


def check_controls():
    import torch
    from crossover import PoemLM, ck, heldout, state_hash

    from tools.checkpoints import load

    torch.set_num_threads(1)
    for seed in INIT:
        initial = set()
        for arm in ARMS:
            path = RUNS / f"{arm}_{seed}.pt"
            packet = load(path)
            record = read(path.with_suffix(".json"))
            assert (record["arm"], record["seed"]) == (arm, seed)
            assert packet["cfg"] == ck["cfg"] and packet["chars"] == ck["chars"]
            assert packet["step"] == record["step"] == 1000
            assert record["training_targets"] == 16_384_000
            initial.add(record["init_sha256"])
            net = PoemLM(**packet["cfg"])
            net.load_state_dict(packet["state"])
            assert sum(p.numel() for p in net.parameters()) == record["parameters"] == 598_400
            assert state_hash(net) == record["final_sha256"], path.name
            for key, actual in heldout(net, "cpu").items():
                saved = record["validation"][key]
                assert saved["targets"] == actual["targets"]
                assert abs(actual["nats"] - saved["nats"]) < 1e-5, (path.name, key)
        assert len(initial) == 1
    print("Eight control networks match their recorded weights and held-out losses.", flush=True)


def check_cached_scores():
    from itertools import chain

    from common import PROBES
    from features import cases, confirmation
    from probe import digest, normalized

    inputs = {}
    for rec in chain(cases(), confirmation()):
        prefix, tail = normalized(rec)
        if tail:
            inputs[digest(prefix, tail)] = len(tail.split())
    assert len(inputs) == 4753
    for model in PROBES:
        remaining = inputs.copy()
        for r in rows(RESULTS / f"{model}.jsonl"):
            assert remaining.pop(r["sha256"]) == r["words"]
            assert r["pieces"] > 0 and r["per_word"] == r["nats"] / r["words"]
        assert not remaining
    print("Both score files cover all 4,753 distinct nonempty inputs exactly once.", flush=True)


def rebuild():
    from zipfile import ZipFile

    import analyze
    import verify_original
    from build_report import render

    with TemporaryDirectory() as tmp:
        output = Path(tmp)
        with redirect_stdout(StringIO()):
            verify_original.main(output)
            analyze.main(output=output)
        for name in (
            "integrity.json",
            "measurements.csv",
            "confirm_measurements.csv",
            "summary.json",
            "confirmation.json",
        ):
            assert (output / name).read_bytes() == (RESULTS / name).read_bytes(), name
        page = render(output).encode("utf-8")
        assert page == (HERE / "report.html").read_bytes(), "report.html"
        with ZipFile(HERE / "couplet-reader.zip") as archive:
            assert archive.namelist() == ["report.html"]
            assert archive.read("report.html") == page
    print("Poet replay, measurements, summaries and offline report reproduced.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all-samples",
        action="store_true",
        help="Regenerate all 4,800 new continuations instead of one per setting and test set.",
    )
    parser.add_argument("--jobs", type=int, default=1, help="Number of CPU workers for generation.")
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        parser.error("Use positive --jobs and run Python without -O.")
    check_draws(args.all_samples, args.jobs)
    check_controls()
    check_cached_scores()
    rebuild()


if __name__ == "__main__":
    main()
