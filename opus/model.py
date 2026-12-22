"""A ~600k-parameter character-level transformer (RoPE, RMSNorm, tied embeddings)."""
import torch, torch.nn as nn, torch.nn.functional as F

class Block(nn.Module):
    def __init__(s, d, heads, drop):
        super().__init__()
        s.h, s.drop = heads, drop
        s.n1, s.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        s.qkv = nn.Linear(d, 3 * d, bias=False)
        s.out = nn.Linear(d, d, bias=False)
        s.up = nn.Linear(d, 4 * d, bias=False)
        s.down = nn.Linear(4 * d, d, bias=False)

    def forward(s, x, rope):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, rope), rotate(k, rope)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=s.drop if s.training else 0.0)
        x = x + F.dropout(s.out(a.transpose(1, 2).reshape(B, T, D)), s.drop, s.training)
        return x + F.dropout(s.down(F.gelu(s.up(s.n2(x)))), s.drop, s.training)

def rotate(x, rope):
    cos, sin = rope
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), -1)

class PoemLM(nn.Module):
    def __init__(s, vocab, d=128, layers=3, heads=4, ctx=256, drop=0.0):
        super().__init__()
        s.cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx, drop=drop)
        s.ctx, s.drop = ctx, drop
        s.emb = nn.Embedding(vocab, d)
        s.blocks = nn.ModuleList(Block(d, heads, drop) for _ in range(layers))
        s.norm = nn.RMSNorm(d)
        hd = d // heads
        ang = torch.outer(torch.arange(ctx).float(), 10000 ** (-torch.arange(0, hd, 2).float() / hd))
        s.register_buffer("cos", ang.cos(), persistent=False)
        s.register_buffer("sin", ang.sin(), persistent=False)
        for n, p in s.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02 / ((2 * layers) ** 0.5 if n.endswith(("out.weight", "down.weight")) else 1))

    def forward(s, idx, targets=None):
        T = idx.size(1)
        x = F.dropout(s.emb(idx), s.drop, s.training)
        for b in s.blocks:
            x = b(x, (s.cos[:T], s.sin[:T]))
        logits = s.norm(x) @ s.emb.weight.T          # output layer shares the embedding
        if targets is None:
            return logits
        return logits, F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    @torch.no_grad()
    def generate(s, idx, n, temp=0.8, top_k=20, stop=None):
        s.eval()
        for _ in range(n):
            logits = s(idx[:, -s.ctx:])[:, -1] / temp
            kth = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
            nxt = torch.multinomial(logits.masked_fill(logits < kth, -1e9).softmax(-1), 1)
            if stop is not None and nxt.item() == stop:
                break
            idx = torch.cat((idx, nxt), 1)
        return idx
