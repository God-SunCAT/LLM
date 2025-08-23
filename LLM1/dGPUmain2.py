# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding='utf-8')

import shutil
import os
import time
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.nn.utils as nn_utils
from torch.utils.tensorboard import SummaryWriter
from collections import OrderedDict

# -----------------------------
# 基础配置 & 数据
# -----------------------------

log_dir = "runs/exp1"
if os.path.exists(log_dir):
    shutil.rmtree(log_dir)
writer = SummaryWriter(log_dir=log_dir)

MASTER_CONFIG = {
    'context_window': 32,
    'd_model': 128,
    'n_layers': 8,
    'n_heads': 8,
    'epochs': 2000,          # 改：按step训练后，这里表示总epoch数
    'steps_per_epoch': 200, # 新增：每epoch训练的batch数
    'log_interval': 200,    # 改：按step计数
    'batch_size': 32,
    'lr': 1e-3,             # 改：从3e-2降到1e-3
    'weight_decay': 0.1,
    'betas': (0.9, 0.95),
    'eps': 1e-9,
    'dropout': 0.1,
    'warmup_steps': 200
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

lines = open('dataset/yifu_split.txt', 'r', encoding='utf-8').read()
vocab = sorted(list(set(lines)))
itos = {i: ch for i, ch in enumerate(vocab)}
stoi = {ch: i for i, ch in enumerate(vocab)}

def encode(s): return [stoi[ch] for ch in s]
def decode(I): return ''.join([itos[i] for i in I])

dataset = torch.tensor(encode(lines), dtype=torch.int32, device=device)
MASTER_CONFIG['vocab_size'] = len(vocab)

def get_batches(data, split, batch_size, context_window):
    n = data.size(0)
    train = data[:int(0.8 * n)]
    val   = data[int(0.8 * n): int(0.9 * n)]
    test  = data[int(0.9 * n):]

    batch_data = {'train': train, 'val': val, 'test': test}[split]
    ix = torch.randint(0, batch_data.size(0) - context_window - 1,
                       (batch_size,), device=device)
    x = torch.stack([batch_data[i:i+context_window] for i in ix]).long()
    y = torch.stack([batch_data[i+1:i+context_window+1] for i in ix]).long()
    return x, y

@torch.no_grad()
def evaluate_loss(model, config):
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = []
        for _ in range(10):
            xb, yb = get_batches(dataset, split, config['batch_size'], config['context_window'])
            _, loss = model(xb, yb)
            losses.append(loss.item())
        out[split] = float(np.mean(losses))
    model.train()
    return out

# -----------------------------
# 模型组件（RoPE多头已优化）
# -----------------------------
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.scale

class RoPEMaskedMultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.d_model = config['d_model']
        self.n_heads = config['n_heads']
        self.head_dim = self.d_model // self.n_heads
        self.dropout = nn.Dropout(config['dropout'])
        self.context_window = config['context_window']

        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out = nn.Linear(self.d_model, self.d_model, bias=False)

        dim_pair = self.head_dim // 2
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim_pair, dtype=torch.float32) / dim_pair))
        t = torch.arange(self.context_window, dtype=torch.float32)
        freqs = torch.einsum('t,f->tf', t, inv_freq)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def _apply_rope(x, cos, sin):
        D = x.size(-1)
        x_2 = x.view(*x.shape[:-1], D // 2, 2)
        x1 = x_2[..., 0]
        x2 = x_2[..., 1]
        rot_x1 = x1 * cos - x2 * sin
        rot_x2 = x1 * sin + x2 * cos
        return torch.stack([rot_x1, rot_x2], dim=-1).reshape_as(x)

    def forward(self, x):
        B, T, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.split(self.d_model, dim=-1)

        def reshape_heads(t):
            return t.view(B, T, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        q, k, v = map(reshape_heads, (q, k, v))

        cos = self.cos_cached[:, :, :T, :]
        sin = self.sin_cached[:, :, :T, :]
        q = self._apply_rope(q, cos, sin)
        k = self._apply_rope(k, cos, sin)

        attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True
        )
        attn = attn.permute(0, 2, 1, 3).contiguous().view(B, T, self.d_model)
        return self.dropout(self.out(attn))

class SwiGLU(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_model, bias=False)
        self.w2 = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        return self.w1(x) * F.silu(self.w2(x))

class LlamaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d_model = config['d_model']
        self.rms1 = RMSNorm(d_model)
        self.attn = RoPEMaskedMultiHeadAttention(config)
        self.rms2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            SwiGLU(d_model),
            nn.Dropout(config['dropout'])
        )

    def forward(self, x):
        x = x + self.attn(self.rms1(x))
        x = x + self.ffn(self.rms2(x))
        return x

class Llama(nn.Module):
    def __init__(self, config):
        super().__init__()
        V = config['vocab_size']
        D = config['d_model']
        L = config['n_layers']

        self.emb = nn.Embedding(V, D)
        self.blocks = nn.Sequential(OrderedDict([(f"llama_{i}", LlamaBlock(config)) for i in range(L)]))
        self.ln_f = RMSNorm(D)
        self.head = nn.Linear(D, V, bias=False)
        self.head.weight = self.emb.weight  # 改：tie weights

        print("model params:", sum(p.numel() for p in self.parameters()))

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

# -----------------------------
# 优化器参数分组 + 调度器
# -----------------------------
def param_groups_for_weight_decay(model, weight_decay):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(nd in n.lower() for nd in ['bias', 'norm', 'rms', 'ln_f', 'emb']):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0}
    ]

def build_scheduler(optimizer, warmup_steps, total_steps, base_lr, min_lr=1e-5):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return (min_lr / base_lr) + (1 - (min_lr / base_lr)) * cosine
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# -----------------------------
# 训练（按step）
# -----------------------------
def train(model, optimizer, scheduler, config):
    os.makedirs("checkpoints", exist_ok=True)
    step = 0
    total_steps = config['epochs'] * config['steps_per_epoch']
    start = time.time()
    for epoch in range(config['epochs']):
        for _ in range(config['steps_per_epoch']):
            xb, yb = get_batches(dataset, 'train', config['batch_size'], config['context_window'])
            optimizer.zero_grad()
            _, loss = model(xb, yb)
            loss.backward()
            nn_utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            writer.add_scalar("Loss/train", loss.item(), step)
            writer.add_scalar("LR", optimizer.param_groups[0]['lr'], step)

            if step % config['log_interval'] == 0:
                eval_out = evaluate_loss(model, config)
                print(f"Step {step} | val loss {eval_out['val']:.3f} | Time {time.time()-start:.3f}")
                start = time.time()
            if step % 400 == 0 or eval_out['val'] <= 3.2:
                if os.path.exists("STOP"):
                    torch.save(model.state_dict(), "checkpoints/model_paused.pth")
                    torch.save(optimizer.state_dict(), "checkpoints/optim_paused.pth")
                    # 推理测试
                    MASTER_CONFIG.update({'dropout': 0.0})
                    out = generate(llama, cfg, prompt="一名少女站在遮风的山壁高崖之间", max_new_tokens=60)
                    print(out)
                    sys.exit(0)
            step += 1

# -----------------------------
# 推理
# -----------------------------
def generate(model, config, prompt, max_new_tokens=30):
    model.eval()
    idx = torch.tensor(encode(prompt), dtype=torch.long, device=device).view(1, -1)
    for _ in range(max_new_tokens):
        logits = model(idx[:, -config['context_window']:])
        next_logits = logits[:, -1, :]
        probs = F.softmax(next_logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)
    return decode(idx[0].tolist())

if __name__ == "__main__":
    cfg = MASTER_CONFIG
    llama = Llama(cfg).to(device)

    param_groups = param_groups_for_weight_decay(llama, cfg['weight_decay'])
    optimizer = torch.optim.AdamW(param_groups, betas=cfg['betas'], eps=cfg['eps'], lr=cfg['lr'])
    total_steps = cfg['epochs'] * cfg['steps_per_epoch']
    scheduler = build_scheduler(optimizer, warmup_steps=cfg['warmup_steps'],
                                 total_steps=total_steps, base_lr=cfg['lr'])

    train(llama, optimizer, scheduler, cfg)

    osave_dir = "./hf_model_save"
    os.makedirs(osave_dir, exist_ok=True)
    with open(osave_dir + "/config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    torch.save(llama.state_dict(), osave_dir + "/pytorch_model.bin")
    torch.save(optimizer.state_dict(), osave_dir + "/optimizer.pt")
    torch.save(scheduler.state_dict(), osave_dir + "/scheduler.pt")

    MASTER_CONFIG.update({'dropout': 0.0})
    out = generate(llama, cfg, prompt="一名少女站在遮风的山壁高崖之间", max_new_tokens=60)
    print(out)



"""
改动点总结

学习率：3e-2 → 1e-3，避免初期震荡、后期发散。

训练循环改为按 step：增加 steps_per_epoch，每个 epoch 多 batch 更新，并让 scheduler 按 step 调整。

优化器参数分组：bias、norm、embedding 不做 weight decay。

调度器：加了 warmup + cosine decay，平滑收敛。

RoPE 多头实现重写：不生成 (T,D,D) 矩阵，直接 pairwise 旋转，节省显存和计算。

权重共享：self.head.weight = self.emb.weight，稳定训练并减少参数。

日志记录：Loss + LR 同时写入 TensorBoard，便于观察。
"""