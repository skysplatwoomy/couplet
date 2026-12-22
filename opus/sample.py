"""Write new poems:  python sample.py --title "The Lamp" --temp 0.7"""
import argparse, glob, torch
from model import PoemLM

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="poet.pt")
p.add_argument("--title", default="")
p.add_argument("--n", type=int, default=3)
p.add_argument("--temp", type=float, default=0.7)
p.add_argument("--len", type=int, default=700)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
torch.set_num_threads(2)          # tiny model: more threads only slow it down
torch.manual_seed(a.seed)
c = torch.load(a.ckpt, map_location="cpu", weights_only=True)
m = PoemLM(**c["cfg"]); m.load_state_dict(c["state"])
stoi = {ch: i for i, ch in enumerate(c["chars"])}
bad = set(a.title) - set(stoi)
if bad: raise SystemExit(f"characters not in the vocabulary: {bad}")
corpus = "\n".join(open(f).read() for f in glob.glob("poems/*.txt"))
prompt = "~\n# " + (a.title + "\n" if a.title else "")
for _ in range(a.n):
    ids = m.generate(torch.tensor([[stoi[ch] for ch in prompt]]), a.len, a.temp, stop=stoi["~"])[0]
    poem = "".join(c["chars"][i] for i in ids)[2:].strip()
    lines = [l for l in poem.split("\n")[1:] if l.strip()]
    print(poem + f"\n   [{sum(l in corpus for l in lines)}/{len(lines)} lines copied verbatim from the corpus]\n")
