"""Reconcile the public first-run records without access to any private logs."""
import csv
import json
import re

from astra.river import tokenize
from tools.checkpoints import ROOT, load
from tools.figures import output_chart


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def verify_trace(key, run, brief):
    trace = read(f"{key}/trace.md")
    pattern = r"^\*\*`(\d+):(\d{2})\.(\d{3})` · (.*?)\*\*$"
    messages = [(60_000*int(m) + 1000*int(s) + int(ms), role)
                for m, s, ms, role in re.findall(pattern, trace, re.M)]
    assert len(messages) == run["visible_messages"]
    assert messages == sorted(messages)
    assert messages[0] == (0, "User") and f"> {brief}\n" in trace
    assert messages[1] == (run["first_reply_ms"], run["assistant"])
    assert [t for t, role in messages[1:] if role == "User"] == run["followups_ms"]
    assert messages[-1] == (run["final_reply_ms"], run["assistant"])
    assert 0 <= run["run_completed_ms"] - messages[-1][0] < 1000


def verify_calls(rows, run):
    assert [r["call"] for r in rows] == list(range(1, run["calls"]+1))
    stamps = [r["recorded_ms"] for r in rows]
    assert 0 < stamps[0] and stamps == sorted(stamps) and stamps[-1] <= run["run_completed_ms"]
    for r in rows:
        assert all(v >= 0 for v in r.values())
        assert r["cached_input_tokens"] + r["cache_creation_input_tokens"] <= r["input_tokens"]
    for field in ("input_tokens", "cached_input_tokens", "cache_creation_input_tokens", "output_tokens"):
        assert sum(r[field] for r in rows) == run[field]
    assert run["total_tokens"] == run["input_tokens"] + run["output_tokens"]
    assert run["total_excluding_cache_reads"] == run["total_tokens"] - run["cached_input_tokens"]
    print(f'{run["assistant"]} · {len(rows)} calls · {run["total_tokens"]:,} tokens '
          f'· {run["output_tokens"]:,} output · {run["run_completed_ms"]/1000:.3f}s')


def river_targets(dataset):
    # The trainer supplies section and form, then predicts the body and one end marker.
    rows = map(json.loads, read(f"astra/data/{dataset}.jsonl").splitlines())
    return sum(len(tokenize(r["text"])) + 1 for r in rows if r["split"] in ("train", "later"))


def verify_training(usage):
    book = river_targets("book")
    selected = river_targets("variations.train")
    later = river_targets("variations.later")
    for record, folder in zip(usage["astra"]["training"], ("astra", "astra/book_only"), strict=True):
        metrics = json.loads(read(f"{folder}/metrics.json"))
        settings = metrics["settings"]
        mixed = settings["readings"] > 0
        assert metrics["train"]["targets"] == book
        assert record["elapsed_seconds"] == metrics["elapsed_seconds"]
        best = book*metrics["best_epoch"] + (selected if mixed else 0)
        assert record["selected_targets"] == metrics["targets_at_best"] == best
        assert record["full_targets"] == book*settings["epochs"] + (selected + later if mixed else 0)

    poet, = usage["opus"]["training"]
    history = json.loads(read("opus/poet_history.json"))
    step, seconds = re.findall(r"^step\s+(\d+).*?\s+(\d+)s", read("opus/train.log"), re.M)[-1]
    assert int(step) == history[-1][0] and int(seconds) == poet["elapsed_seconds"]
    assert poet["context_length"] == load(ROOT/"opus/poet.pt")["cfg"]["ctx"]
    batch = re.search(r'add_argument\("--batch", type=int, default=(\d+)\)', read("opus/train.py"))
    assert poet["batch_size"] == int(batch[1])
    predictions = poet["batch_size"] * poet["context_length"]
    assert poet["selected_targets"] == predictions * min(history, key=lambda row: row[2])[0]
    assert poet["full_targets"] == predictions * int(step)


def verify_usage():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    usage = json.loads(read("experiment/usage.json"))
    setup = json.loads(read("experiment/setup.json"))
    calls = {key: [] for key in usage}
    for row in csv.DictReader(read("experiment/calls.csv").splitlines()):
        key = row.pop("builder")
        calls[key].append({k: int(v) for k, v in row.items()})
    for builder in setup["builders"]:
        key = builder["directory"].rstrip("/")
        run = usage[key]
        assert all(run[k] == builder[k] for k in ("assistant", "effort"))
        assert run["model_built"] == builder["model"]
        verify_trace(key, run, setup["brief"])
        verify_calls(calls[key], run)
    verify_training(usage)
    assert output_chart() == read("experiment/output.svg")
    print("Both first-run traces, token totals, figure and training counts match.")


if __name__ == "__main__":
    verify_usage()
