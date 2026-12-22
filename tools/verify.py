"""Run CPU checks on the GitHub or Hub distribution without calling a judge."""
import hashlib
import json
import math
from pathlib import Path

import torch

from astra.river import load_model, fingerprint
from duel.benchmark import EVAL, dataset, report
from opus.model import PoemLM
from tools.checkpoints import ROOT, PATHS, load
from tools.corpus import files, opus_rows
from tools.rounds import render, blind_reading
from tools.usage import verify_usage


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_net(model, count):
    params = list(model.parameters())
    assert sum(p.numel() for p in params) == count
    assert all(p.isfinite().all() for p in params)
    model.eval()
    with torch.no_grad():
        x = torch.arange(24).reshape(1,-1)
        torch.testing.assert_close(model(x)[:,:12],model(x[:,:12]),rtol=1e-5,atol=1e-5)


def verify_opus():
    rows = opus_rows()
    history = read(ROOT/"opus/poet_history.json")
    assert len(history) == 20
    chars = sorted(set("\n~\n".join(r["text"] for r in rows) + "~"))
    def encoded(split):
        data = "~\n"+"\n~\n".join(r["text"] for r in rows if r["split"] == split)+"\n~\n"
        return torch.tensor([chars.index(c) for c in data])
    assert len(encoded("train")) == 36205 and len(chars) == 60
    val = encoded("validation")
    for path, entry in zip(PATHS[2:], (min(history,key=lambda r:r[2]), history[-1])):
        ck = load(ROOT/path)
        assert [ck["step"],ck["val"]] == [entry[0],entry[2]]
        assert ck["chars"] == chars
        model = PoemLM(**ck["cfg"])
        model.load_state_dict(ck["state"])
        check_net(model,598400)
        loss = 0.0
        with torch.no_grad():
            for i in range(0,len(val)-1,model.ctx):
                y = val[i+1:i+model.ctx+1]
                x = val[i:i+len(y)]
                loss += model(x[None],y[None])[1].item()*len(y)
        loss /= len(val)-1
        assert math.isclose(loss,ck["val"],abs_tol=1e-5), (loss, ck["val"])
        print(f"Opus / Poet at step {entry[0]:,} · 598,400 parameters · validation loss {loss:.4f}")


def verify_astra():
    records = []
    for name in ("book","variations.train"):
        rows = (ROOT/f"astra/data/{name}.jsonl").read_text(encoding="utf-8").splitlines()
        records.append([r["text"] for r in map(json.loads,rows) if r["split"]=="train"])
    for path in PATHS[:2]:
        ck = load(ROOT/path)
        model, _ = load_model(checkpoint=ck)
        check_net(model,600000)
        metrics = read((ROOT/path).with_name("metrics.json"))
        assert ck["epoch"] == min(metrics["history"],key=lambda r:r["score"])["epoch"]
        assert ck["sources"] == metrics["sources"]
        for filename,digest in ck["sources"].items():
            assert hashlib.sha256((ROOT/"astra"/filename).read_bytes()).hexdigest() == digest
        seen = records[0] + (records[1] if ck["has_short"] else [])
        assert sorted(fingerprint(body) for body in seen) == ck["seen"]
        print(f"Astra / River at epoch {ck['epoch']} · 600,000 parameters · {len(seen):,} texts")


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    torch.set_num_threads(1)
    for path, text in files():
        assert path.read_bytes() == text.encode("utf-8"),path.name
    assert render() == (ROOT/"experiment/README.md").read_text(encoding="utf-8")
    assert blind_reading() == (ROOT/"experiment/blind.md").read_text(encoding="utf-8")
    verify_usage()
    verify_astra()
    verify_opus()
    blind, key, judgement = (read(EVAL/f"{name}.json") for name in ("blind","key","judgement"))
    assert [r["A"] for r in key].count("river") == 5
    assert all({r["A"],r["B"]} == {"river","poet"} for r in key)
    assert report(blind,key,judgement) == read(ROOT/"duel/public/results.json")
    assert dataset() == (blind,key), "Sample drift. Check PyTorch version and CPU."
    print("Both sets of ten draws and all published scores match.")


if __name__ == "__main__":
    main()
