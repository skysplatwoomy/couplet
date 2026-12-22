"""Fixed-step data crossover. All arms use the unmodified Poet architecture."""

import argparse
import hashlib
import math
import random
import time
import warnings

import numpy as np
import torch
from common import ARMS, INIT, PROJECT, RUNS, book, dump, rows

from opus.model import PoemLM
from tools.checkpoints import load

STEP = 1000
SCHEDULE = 2000
BATCH, CTX = 64, 256
warnings.filterwarnings("ignore", message=".*experimental.*")
ck = load(PROJECT / "opus/poet.pt")
abc = ck["chars"]
ids = {c: i for i, c in enumerate(abc)}
assert len(abc) == 60 and ck["cfg"]["ctx"] == CTX and ck["cfg"]["drop"] == 0.3


def encode(body):
    return np.array([ids[c] for c in "~\n# Untitled\n" + body.lower() + "\n"], dtype=np.int64)


def state_hash(m):
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in m.parameters())
    ).hexdigest()


def pools(name):
    books = [encode(b) for b in book(name.split("_")[0])]
    if not name.endswith("_forms"):
        return [books] * 13
    variations = list(rows(PROJECT / "astra/data/variations.train.jsonl"))
    assert len(variations) == 18928
    groups = [[] for _ in range(13)]
    for row in variations:
        groups[row["epoch"] - 1].append(encode(row["text"]))
    assert all(len(group) == 1456 for group in groups)
    return [books + group for group in groups]


@torch.inference_mode()
def heldout(m, device):
    m.eval()
    out = {}
    data = {
        "opus": book("opus", "validation"),
        "astra": book("astra", "validation"),
        "forms": [r["text"] for r in rows(PROJECT / "astra/data/variations.validation.jsonl")],
    }
    for key, texts in data.items():
        total, count = 0.0, 0
        # Reset at each poem. Score body only, with the supplied neutral header.
        for body in texts:
            d = torch.from_numpy(encode(body)).to(device)
            start = len("~\n# Untitled\n")
            for end in range(start, len(d), 128):
                stop = min(end + 128, len(d))
                first = max(0, stop - 1 - CTX)
                logits = m(d[None, first : stop - 1])[0, end - 1 - first :]
                val = torch.nn.functional.cross_entropy(logits, d[end:stop], reduction="sum")
                count += stop - end
                total += val.item()
        out[key] = {"targets": count, "nats": total / count}
    return out


def train(name, seed, device):
    file = RUNS / f"{name}_{seed}.pt"
    if file.exists() or file.with_suffix(".safetensors").exists():
        print("Already completed", file.stem)
        return
    torch.manual_seed(seed)
    shuffle = random.Random(seed)
    indices = np.random.default_rng(seed)
    bags = pools(name)
    m = PoemLM(**ck["cfg"]).to(device)
    assert sum(p.numel() for p in m.parameters()) == 598400
    init = state_hash(m)
    params = list(m.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in params if p.ndim == 2], "weight_decay": 0.1},
            {"params": [p for p in params if p.ndim != 2], "weight_decay": 0.0},
        ],
        lr=1e-3,
        betas=(0.9, 0.999),  # Explicitly retain the defaults used in the eight controls.
    )
    print(file.stem, "starting", len(bags[0]), "poems per pool. Initial weights", init[:12])
    hist = []
    running = 0.0
    started = time.monotonic()
    hits = [0] * 13
    for step in range(1, STEP + 1):
        lr = (
            0.001
            * min(1, step / 100)
            * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / SCHEDULE)))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        pool = (step - 1) % 13
        hits[pool] += 1
        parts = bags[pool]
        order = shuffle.sample(parts, len(parts))
        # Same separators as the public trainer. Draw windows without padding.
        seq = np.concatenate(order + [np.array([ids["~"], ids["\n"]])])
        start = (indices.random(BATCH) * (len(seq) - CTX - 1)).astype(np.int64)
        w = torch.from_numpy(seq[start[:, None] + np.arange(CTX + 1)]).to(device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = m(w[:, :-1], w[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        running = running + loss.detach()
        if step % 100 == 0:
            avg = running.item() / 100
            assert math.isfinite(avg)
            running = 0.0
            hist.append([step, avg])
            print(f"{file.stem} · {step:4d} · train {avg:.4f} · {time.monotonic() - started:.1f}s")
    elapsed = time.monotonic() - started
    metrics = {
        "arm": name,
        "seed": seed,
        "step": STEP,
        "schedule": SCHEDULE,
        "init_sha256": init,
        "final_sha256": state_hash(m),
        "parameters": 598400,
        "training_targets": STEP * BATCH * CTX,
        "batch": BATCH,
        "context": CTX,
        "batches_per_pool": hits,
        "device": device,
        "torch": str(torch.__version__),
        "train_history": hist,
        "elapsed_seconds": elapsed,
        "validation": heldout(m, device),
    }
    torch.save({"cfg": m.cfg, "chars": abc, "state": m.cpu().state_dict(), "step": STEP}, file)
    dump(file.with_suffix(".json"), metrics)
    print(file.stem, {k: round(v["nats"], 3) for k, v in metrics["validation"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(props.name, getattr(props, "gcnArchName", ""), torch.cuda.mem_get_info())
    for i, seed in enumerate(INIT):
        for name in ARMS if i == 0 else ARMS[::-1]:
            train(name, seed, args.device)
