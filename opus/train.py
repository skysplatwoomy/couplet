"""Train on poems/*.txt. Holds out whole poems, keeps the checkpoint with the best held-out loss."""
import argparse, glob, json, math, random, time
import torch, warnings
from model import PoemLM

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--ctx", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--drop", type=float, default=0.3)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--val", type=int, default=10, help="number of poems held out")
p.add_argument("--every", type=int, default=100)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--out", default="poet.pt")
a = p.parse_args()
warnings.filterwarnings("ignore", message=".*experimental.*")
torch.manual_seed(0)

poems = [x.strip() for f in sorted(glob.glob("poems/*.txt")) for x in open(f).read().split("\n~\n")]
poems = [x.removesuffix("\n~") for x in poems if x]
random.Random(0).shuffle(poems)
val, train = poems[:a.val], poems[a.val:]
chars = sorted(set("\n~\n".join(poems) + "~"))
stoi = {c: i for i, c in enumerate(chars)}
enc = lambda ps: torch.tensor([stoi[c] for c in "~\n" + "\n~\n".join(ps) + "\n~\n"])
vdata = enc(val).to(a.device)

def batch():
    # reshuffle poem order each time so the model can't learn which poem follows which
    d = enc(random.sample(train, len(train)))
    i = torch.randint(len(d) - a.ctx - 1, (a.batch,))
    w = d[i[:, None] + torch.arange(a.ctx + 1)].to(a.device)
    return w[:, :-1], w[:, 1:]

model = PoemLM(len(chars), ctx=a.ctx, drop=a.drop).to(a.device)
n = sum(x.numel() for x in model.parameters())
name = torch.cuda.get_device_name() if a.device == "cuda" else "cpu"
print(f"{n:,} parameters | {len(train)} train / {len(val)} held-out poems | "
      f"{len(enc(train)):,} train chars | vocab {len(chars)} | {name}", flush=True)

decay = [x for x in model.parameters() if x.dim() == 2]
rest = [x for x in model.parameters() if x.dim() != 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0}],
                        lr=a.lr, betas=(0.9, 0.99))

@torch.no_grad()
def val_loss():
    model.eval()
    tot = cnt = 0
    for i in range(0, len(vdata) - 1, a.ctx):
        x, y = vdata[i:i + a.ctx], vdata[i + 1:i + a.ctx + 1]
        x = x[:len(y)]
        tot += model(x[None], y[None])[1].item() * len(y); cnt += len(y)
    model.train()
    return tot / cnt

best, hist, run, t0 = 9e9, [], 0.0, time.time()
for step in range(1, a.steps + 1):
    lr = a.lr * min(1, step / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
    for g in opt.param_groups: g["lr"] = lr
    x, y = batch()
    with torch.autocast(a.device, torch.bfloat16, enabled=a.device == "cuda"):
        _, loss = model(x, y)
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    run += loss.detach()
    if step % a.every == 0:
        tr, vl, run = run.item() / a.every, val_loss(), 0.0
        hist.append([step, tr, vl])
        mark = ""
        if vl < best:
            best, mark = vl, " *"
            torch.save(dict(cfg=model.cfg, chars=chars, state=model.state_dict(), step=step, val=vl), a.out)
        print(f"step {step:5d}  train {tr:.3f}  held-out {vl:.3f}  {time.time()-t0:5.0f}s{mark}", flush=True)
json.dump(hist, open(a.out.replace(".pt", "_history.json"), "w"))
torch.save(dict(cfg=model.cfg, chars=chars, state=model.state_dict(), step=a.steps, val=vl), a.out.replace(".pt", "_last.pt"))
print(f"best held-out loss {best:.3f}")
