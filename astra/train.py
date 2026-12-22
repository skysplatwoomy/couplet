"""Train River on the RX 7600 or any supported PyTorch device, starting from scratch."""
import argparse
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from river import (BOOK, PARAMETERS, ROOT, SPECIAL, TEST, UNK, VALID, River,
                   encode, fingerprint, read_book, vocabulary)
from tides import FAMILIES, TABLES, variations

SEED = 600
VALID_SHORT = 192


def batch(poems, ids, device):
    packed = pad_sequence([torch.tensor(encode(p, ids)) for p in poems],
                          batch_first=True, padding_value=-100).to(device)
    x = packed[:, :-1].clamp_min(0)
    y = packed[:, 1:].clone()
    # Section and form are given. Ignore padding and words outside the train vocabulary.
    y[:, 0] = -100
    y[y == UNK] = -100
    return x, y


def cross_entropy(logits, targets):
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


@torch.inference_mode()
def evaluate(net, data):
    net.eval()
    x, y = data
    logits = net(x)
    loss = cross_entropy(logits, y).item()
    correct = (logits.argmax(-1) == y).sum()
    return dict(loss=loss, perplexity=math.exp(loss), accuracy=(correct / (y >= 0).sum()).item(),
                targets=int((y >= 0).sum()), unknown=int((x == UNK).sum()))


@torch.no_grad()
def word_families(table, vocab, shared=0.95):
    """Start related words close together. Return a small shrinkage update for each step."""
    rows = [line.split() for line in FAMILIES.read_text().splitlines() if line.strip()]
    classes = {word: i for i, row in enumerate(rows) for word in row}
    assert set(classes) <= set(vocab)
    groups = [classes.get(word, len(rows) + i) for i, word in enumerate(vocab)]
    _, index, counts = torch.tensor(groups, device=table.device).unique(
        return_inverse=True, return_counts=True)
    means = table.new_empty(len(counts), table.size(1)).normal_() * table.std()
    table.mul_(math.sqrt(1 - shared**2)).add_(means[index], alpha=shared)

    @torch.no_grad()
    def shrink(rate):
        means.zero_().index_add_(0, index, table)
        means.div_(counts[:, None])
        table.lerp_(means[index], rate)
    return shrink


def test_metrics(net, poems, ids, device, train_data):
    info = {}
    test = [p for p in poems if p.number in TEST]
    test_x, test_y = batch(test, ids, device)
    info["test"] = evaluate(net, (test_x, test_y))
    # Unigram reference fitted on the book training poems, scored on the same tokens.
    train_y = train_data[1]
    counts = torch.bincount(train_y[train_y >= 0], minlength=len(ids)).float()
    log_prob = (counts / counts.sum()).log()
    info["test_unigram_perplexity"] = math.exp(-log_prob[test_y[test_y >= 0]].mean().item())
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "retrained")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--dropout", type=float, default=0.28)
    parser.add_argument("--word-dropout", type=float, default=0.04)
    parser.add_argument("--shrink", type=float, default=0.005)
    parser.add_argument("--ema", type=float, default=0.98)
    parser.add_argument("--readings", type=int, default=1456, help="new Tide Tables readings per epoch")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--test", action="store_true", help="score the reserved book poems after selection")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or args.readings < 0:
        parser.error("epochs and batch must be positive, readings must be nonnegative")
    if not all(0 <= p < 1 for p in (args.dropout, args.word_dropout, args.shrink, args.ema)):
        parser.error("dropout, word-dropout, shrink and ema must lie in [0, 1)")
    if args.lr <= 0 or not math.isfinite(args.lr):
        parser.error("lr must be positive and finite")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    parts, poems = read_book()
    train = [p for p in poems if p.number not in VALID + TEST]
    valid = [p for p in poems if p.number in VALID]
    vocab = vocabulary(train)
    ids = {w: i for i, w in enumerate(vocab)}
    train_data = batch(train, ids, device)
    val_data = batch(valid, ids, device)
    readings = variations(args.seed)
    short_val = batch(islice(readings, VALID_SHORT), ids, device) if args.readings else None

    net = River(len(vocab), args.dropout).to(device)
    parameters = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert parameters == PARAMETERS, f"Expected {PARAMETERS} parameters, got {parameters}"
    print(f"{hardware} | torch {torch.__version__} | {parameters:,} trainable parameters")
    print(f"{len(train)} original poems and {args.readings} fresh readings per epoch")
    shrink = word_families(net.word.weight, vocab)
    average = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(args.ema)) if args.ema else None
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))
    can_hide = torch.tensor([i >= len(SPECIAL) and word[0].isalpha()
                             for i, word in enumerate(vocab)], device=device)
    info = dict(parameters=parameters, device=hardware, torch=str(torch.__version__),
                hip=torch.version.hip, vocabulary_size=len(vocab),
                sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (BOOK, TABLES, FAMILIES)},
                training_poems=[p.number for p in train], validation_poems=VALID, test_poems=TEST,
                training_words=sum(len(p.body.split()) for p in train),
                settings={k: v for k, v in vars(args).items() if k not in ("out", "test")})
    seen = {fingerprint(p.body) for p in train}
    start = time.monotonic()
    history = []
    step = tokens = 0
    best = math.inf
    for epoch in range(1, args.epochs + 1):
        more = list(islice(readings, args.readings))
        seen.update(fingerprint(p.body) for p in more)
        x, y = batch(train + more, ids, device)
        assert not (x == UNK).any(), "Companion uses a word outside the training vocabulary"
        tokens += int((y >= 0).sum())
        net.train()
        for idx in torch.randperm(len(x), device=device).split(args.batch):
            step += 1
            decay = 0.65 + 0.35 * math.cos(math.pi * (epoch - 1) / args.epochs)
            opt.param_groups[0]["lr"] = args.lr * min(step / 30, decay)
            bx, by = x[idx], y[idx]
            hide = can_hide[bx] & (torch.rand(bx.shape, device=device) < args.word_dropout)
            opt.zero_grad(set_to_none=True)
            loss = cross_entropy(net(bx.masked_fill(hide, UNK)), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            shrink(args.shrink)
            if average is not None:
                average.update_parameters(net)

        candidate = net if average is None else average.module
        free = evaluate(candidate, val_data)
        short = evaluate(candidate, short_val) if short_val else None
        score = (free["loss"] + short["loss"]) / 2 if short else free["loss"]
        history.append(dict(epoch=epoch, book_loss=free["loss"],
                            short_loss=short and short["loss"], score=score))
        if score < best:
            best = score
            info.update(best_epoch=epoch, best_score=score, validation=free,
                        validation_short=short, steps_at_best=step, targets_at_best=tokens,
                        readings_at_best=epoch * args.readings)
            snapshot = dict(weights={k: v.detach().cpu().clone() for k, v in candidate.state_dict().items()},
                            vocab=vocab, sections=parts, epoch=epoch, seen=sorted(seen),
                            sources=info["sources"], has_short=bool(args.readings))
        print(f"epoch {epoch:2}  validation {score:.4f}  book {free['loss']:.4f}  "
              f"best {info['best_epoch']}", flush=True)

    net.load_state_dict(snapshot["weights"])
    info["train"] = evaluate(net, train_data)
    info["elapsed_seconds"] = round(time.monotonic() - start, 2)
    if args.test:
        info.update(test_metrics(net, poems, ids, device, train_data))
        print("test", info["test"])
    torch.save(snapshot, args.out / "river.pt")
    info["history"] = history
    (args.out / "metrics.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Saved epoch {info['best_epoch']} at {args.out} after {info['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
