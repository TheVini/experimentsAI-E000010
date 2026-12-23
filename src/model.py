import math
import torch
import torch.nn as nn
import torch.nn.functional as F

STEPS = {"attn": 0, "hop1": 1, "hop2": 2, "hop3": 3}   # Hopfield update steps (0 = standard fused softmax attention)


class Block(nn.Module):
    """Pre-LayerNorm transformer block. Attention is either standard softmax attention (arm `attn`) or a modern-Hopfield
    retrieval layer (Ramsauer et al. 2020): state q (query projection) is updated T-1 times in key space,
    q <- softmax(beta q K^T) K, then the output is softmax(beta q K^T) V, with causal masking and a learnable inverse
    temperature beta per head initialised at 1/sqrt(head_dim). With T = 1 this is standard attention with a learnable scale."""

    def __init__(self, d, heads, drop, arm):
        super().__init__()
        self.h, self.steps = heads, STEPS[arm]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)
        self.drop = nn.Dropout(drop)
        if self.steps:
            self.log_beta = nn.Parameter(torch.full((heads, 1, 1), math.log(1.0 / math.sqrt(d // heads))))

    def attend(self, q, k, v):
        T = q.shape[-2]
        if not self.steps:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        beta = self.log_beta.exp().to(q.dtype)
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        state = q
        for _ in range(self.steps - 1):
            a = torch.softmax((beta * state @ k.transpose(-2, -1)).masked_fill(~mask, float("-inf")), dim=-1)
            state = a @ k
        a = torch.softmax((beta * state @ k.transpose(-2, -1)).masked_fill(~mask, float("-inf")), dim=-1)
        return a @ v

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        a = self.attend(q, k, v).transpose(1, 2).reshape(B, T, C)
        x = x + self.drop(self.proj(a))
        return x + self.drop(self.out(F.gelu(self.fc(self.ln2(x)))))


class GPT(nn.Module):
    """Same GPT as E000005/E000008 (4 layers, d = 128, 4 heads, context 128, ~0.84M parameters); only the attention differs."""

    def __init__(self, vocab, d=128, layers=4, heads=4, ctx=128, drop=0.1, arm="attn"):
        super().__init__()
        self.ctx = ctx
        self.tok, self.pos = nn.Embedding(vocab, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(Block(d, heads, drop, arm) for _ in range(layers))
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.lnf(x))
