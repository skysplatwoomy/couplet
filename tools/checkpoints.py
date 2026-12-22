"""Access either the original PyTorch checkpoints or their lossless Hub exports."""
from hashlib import sha256
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PATHS = ("astra/river.pt", "astra/book_only/river.pt", "opus/poet.pt", "opus/poet_last.pt")
INVESTIGATION_PATHS = tuple(
    f"investigation/checkpoints/{name}.pt"
    for name in (
        "replay", "replay_last",
        *(f"{book}{forms}_{seed}" for book in ("astra", "opus")
          for forms in ("", "_forms") for seed in (41, 97)),
    )
)
ALL_PATHS = PATHS + INVESTIGATION_PATHS


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def export(source, destination):
    """Write all weights as SafeTensors and all non-tensor fields as plain JSON."""
    from safetensors.torch import save_file
    ck = torch.load(source, map_location="cpu", weights_only=True)
    field = "state" if "state" in ck else "weights"
    weights = ck.pop(field)
    destination.parent.mkdir(exist_ok=True, parents=True)
    save_file({k: v.contiguous() for k,v in weights.items()}, destination.with_suffix(".safetensors"),
              metadata={"format":"pt"})
    info = dict(tensor_field=field, values=ck, source_sha256=digest(source),
                weights_sha256=digest(destination.with_suffix(".safetensors")))
    destination.with_suffix(".metadata.json").write_text(
        json.dumps(info,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    restored = load(destination)
    saved = restored.pop(field)
    assert ck == restored and weights.keys() == saved.keys()
    assert all(t.dtype == saved[name].dtype and torch.equal(t, saved[name]) for name,t in weights.items())


def load(path):
    """Pass the logical .pt path, even when only the SafeTensors files are present."""
    path = Path(path)
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=True)
    from safetensors.torch import load_file
    metadata = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    safe = path.with_suffix(".safetensors")
    if digest(safe) != metadata["weights_sha256"]:
        raise ValueError(f"Unexpected weights in {safe.name}")
    return {**metadata["values"], metadata["tensor_field"]: load_file(safe, device="cpu")}


def original_digest(path):
    """The historical scorecard identifies the original serialized .pt files."""
    if path.exists():
        return digest(path)
    return json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))["source_sha256"]
