"""Export the tracked release tree to an empty folder, replacing .pt with SafeTensors."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess

from tools.checkpoints import ROOT, ALL_PATHS, export



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    folder = parser.parse_args().out.resolve()
    folder.mkdir(exist_ok=True,parents=True)
    if any(folder.iterdir()):
        parser.error("Use an empty output directory.")
    names = subprocess.check_output(["git","ls-files","-z"],cwd=ROOT).decode().split("\0")
    assert set(name for name in names if name.endswith(".pt")) == set(ALL_PATHS)
    for name in names:
        if not name or name.startswith(".") or name in {"README.md","tools/model-card.md","tools/build_hub.py"}:
            continue
        src, dst = ROOT/name, folder/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        if name in ALL_PATHS:
            export(src,dst)
            print("Verified tensor and metadata equality for",name)
        elif name.endswith(".md"):
            text = src.read_text(encoding="utf-8")
            text = re.sub(r"\]\(([^\s()]+)\.pt\)", r"](\1.safetensors)", text)
            dst.write_text(text,encoding="utf-8")
        else:
            shutil.copyfile(src,dst)
    card = (ROOT/"tools/model-card.md").read_text(encoding="utf-8")
    (folder/"README.md").write_text(card,encoding="utf-8")
    assert not list(folder.rglob("*.pt"))


if __name__ == "__main__":
    main()
