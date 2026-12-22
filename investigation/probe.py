"""Frozen external English-likelihood controls. All text is evaluated locally."""

import argparse
import hashlib
import json
import os
import time
from contextlib import nullcontext
from itertools import chain

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from common import PROBES, RESULTS, rows
from features import LIMIT, cases, confirmation, parts

# The original scoring jobs ran as samples became available. Each job ended
# with a possibly short batch. The last job in each list is confirmation.
ARCHIVED_JOBS = {
    "smol": (1669, 1093, 916, 435, 640),
    "pythia": (2124, 798, 892, 299, 640),
}


def normalized(rec):
    prefix, continuation = parts(rec)
    return " ".join(prefix), " ".join(continuation[:LIMIT])


def digest(prefix, tail):
    return hashlib.sha256((prefix + "\n" + tail).encode("utf-8")).hexdigest()


def groups(records, batch, jobs):
    start = 0
    for size in jobs:
        end = start + size
        for i in range(start, end, batch):
            yield i, records[i : min(i + batch, end)]
        start = end
    assert start == len(records)


def run(probe, device, batch, threads, confirm, verify=False):
    cache = RESULTS / f"{probe}.jsonl"
    saved = {r["sha256"]: r for r in rows(cache)} if cache.exists() else {}
    seen = set() if verify else set(saved)
    todo = {}
    inputs = chain(cases(), confirmation()) if verify else (confirmation() if confirm else cases())
    for rec in inputs:
        a, b = normalized(rec)
        key = digest(a, b)
        if b and key not in seen:
            todo[key] = (a, b)
    if verify:
        assert todo.keys() == saved.keys() and len(saved) == sum(ARCHIVED_JOBS[probe])
        # Restore the original order by input hash. Scores are used only for
        # the check after inference. They never enter either reference model.
        todo = {k: todo[k] for k in saved}
    if not todo:
        print(probe, "All normalized sequences already scored")
        return
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    model_id, revision = PROBES[probe]
    kw = {"revision": revision, "local_files_only": True, "trust_remote_code": False}
    tok = AutoTokenizer.from_pretrained(model_id, **kw)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id, **kw, use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa"
        )
        .eval()
        .to(device)
    )
    print("Frozen", model_id, revision, "device", device, "texts", len(todo), flush=True)
    records = []
    for key, (a, b) in todo.items():
        first = tok.encode(a, add_special_tokens=False)
        joined = tok.encode((a + " " + b).strip(), add_special_tokens=False)
        assert joined[: len(first)] == first and len(joined) > len(first)
        token_ids = [tok.eos_token_id] + joined
        # The model receives exactly the normalized words, no arm names or scores.
        records.append((key, token_ids, len(first), len(b.split())))
    if verify:
        jobs = ARCHIVED_JOBS[probe]
        batch = 16
    else:
        jobs = (len(records),)
        records.sort(key=lambda r: len(r[1]))
    start = time.monotonic()
    deltas = []
    with torch.inference_mode(), nullcontext() if verify else cache.open("a") as out:
        for i, group in groups(records, batch, jobs):
            length = max(len(r[1]) for r in group)
            x = torch.tensor(
                [r[1] + [tok.eos_token_id] * (length - len(r[1])) for r in group], device=device
            )
            logits = model(x[:, :-1], use_cache=False).logits
            labels = x[:, 1:].contiguous()
            losses = (
                F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), labels.view(-1), reduction="none"
                )
                .view_as(labels)
                .cpu()
            )
            assert torch.isfinite(losses).all()
            del logits
            for (key, tokens, first, count), values in zip(group, losses, strict=True):
                xloss = values[first : len(tokens) - 1]
                row = {
                    "sha256": key,
                    "words": count,
                    "pieces": len(xloss),
                    "nats": xloss.sum().item(),
                    "per_word": xloss.sum().item() / count,
                }
                if verify:
                    old = saved[key]
                    assert (row["words"], row["pieces"]) == (old["words"], old["pieces"])
                    assert old["per_word"] == old["nats"] / count
                    deltas.append(abs(row["per_word"] - old["per_word"]))
                else:
                    out.write(json.dumps(row) + "\n")
            if out is not None:
                out.flush()
            if i % (batch * 25) == 0:
                print(
                    i + len(group),
                    "of",
                    len(records),
                    f"{time.monotonic() - start:.1f}s",
                    flush=True,
                )
    if verify:
        assert len(deltas) == len(saved)
        print(
            "Checked",
            len(deltas),
            "scores. Maximum absolute difference in nats per word",
            max(deltas),
        )
        if max(deltas) > 0:
            raise ValueError(
                "Exact replay differs. Check the hardware, dependencies and CPU thread count."
            )
    print("Completed", probe, round(time.monotonic() - start, 1), "seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("probe", choices=list(PROBES))
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch", type=int, default=16)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--confirm", action="store_true")
    modes.add_argument(
        "--verify-archive",
        action="store_true",
        help="Replay both sets in their original batches of 16 without writing any files.",
    )
    args = p.parse_args()
    if not __debug__ or args.batch < 1 or args.threads < 1:
        p.error("Use positive batch and thread counts and run Python without -O.")
    run(args.probe, args.device, args.batch, args.threads, args.confirm, args.verify_archive)
