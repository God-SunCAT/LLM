# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding='utf-8')

import argparse
import os
import json
import torch
import numpy as np
from torch import nn
from torch.nn import functional as F
from collections import OrderedDict

# -----------------------------
# 基础工具：词表 & 编解码
# -----------------------------
def build_vocab(vocab_source_file):
    # 直接从你训练用的数据文件里抽取字符集，确保一致
    text = open(vocab_source_file, 'r', encoding='utf-8').read()
    vocab = sorted(list(set(text)))
    itos = {i: ch for i, ch in enumerate(vocab)}
    stoi = {ch: i for i, ch in enumerate(vocab)}
    return vocab, stoi, itos

def encode(stoi, s):
    return [stoi.get(ch, 0) for ch in s]

def decode(itos, ids):
    return ''.join([itos[i] for i in ids])

# -----------------------------
# 模型组件（与训练脚本一致）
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
        self.dropout = nn.Dropout(config.get('dropout', 0.0))  # 推理时一般设为0.0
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
            dropout_p=0.0,  # 推理关闭dropout
            is_causal=True
        )
        attn = attn.permute(0, 2, 1, 3).contiguous().view(B, T, self.d_model)
        return self.out(attn)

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
            nn.Dropout(config.get('dropout', 0.0))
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
        # 权重共享（与训练脚本一致）
        self.head.weight = self.emb.weight

    def forward(self, idx):
        x = self.emb(idx)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        return logits

# -----------------------------
# 生成（单轮，不记录历史）
# -----------------------------
@torch.no_grad()
def generate(model, device, stoi, itos, config, prompt, max_new_tokens=60, temperature=1.0, top_k=0, eos_id=None):
    model.eval()
    idx = torch.tensor(encode(stoi, prompt), dtype=torch.long, device=device).view(1, -1)

    for _ in range(max_new_tokens):
        # 仅用最后 context_window 长度
        logits = model(idx[:, -config['context_window']:])
        next_logits = logits[:, -1, :]

        if temperature <= 0:
            # greedy
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k and top_k > 0:
                v, ix = torch.topk(next_logits, k=min(top_k, next_logits.size(-1)))
                probs = torch.zeros_like(next_logits).scatter_(1, ix, F.softmax(v, dim=-1))
            else:
                probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        if eos_id is not None and next_id.item() == eos_id:
            break

        idx = torch.cat([idx, next_id], dim=1)

    return decode(itos, idx[0].tolist())

# -----------------------------
# 加载权重（兼容 PyTorch 2.6+）
# -----------------------------
def load_weights_safely(model, ckpt_path, device):
    """
    训练时用 torch.save(model.state_dict(), path) 保存；
    这里优先用 weights_only=True 读取，必要时降级。
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        # 旧版/非2.6：没有weights_only参数
        state = torch.load(ckpt_path, map_location=device)
    except Exception as e:
        # 如果是完整对象保存导致的报错，尝试降级
        state = torch.load(ckpt_path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print("[Warn] Missing keys:", missing)
    if unexpected:
        print("[Warn] Unexpected keys:", unexpected)

# -----------------------------
# 命令行 & 主程序
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Single-turn inference (no dialog history).")
    parser.add_argument("--vocab_file", type=str, default="dataset/yifu_split.txt",
                        help="用来构建字符集的文本文件（需与训练一致）。")
    parser.add_argument("--ckpt", type=str, default="checkpoints/model_paused.pth",
                        help="权重文件路径（默认 checkpoints/model_paused.pth）。")
    parser.add_argument("--config_json", type=str, default="",
                        help="可选：加载训练时的config.json；若不提供，则使用默认与训练一致的关键字段。")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="设备选择。默认auto。")
    parser.add_argument("-n", "--max_new_tokens", type=int, default=60, help="默认生成字数。")
    parser.add_argument("--temperature", type=float, default=1.0, help="采样温度，<=0 则贪心。")
    parser.add_argument("--top_k", type=int, default=0, help="top-k 采样，0 表示不启用。")
    parser.add_argument("--seed", type=int, default=-1, help="随机种子，<0 表示不固定。")
    parser.add_argument("--eos", type=str, default="", help="可选：指定一个单字符作为EOS，生成到此字符即停止。")
    args = parser.parse_args()

    # 设备
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.seed >= 0:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

    # 词表
    vocab, stoi, itos = build_vocab(args.vocab_file)
    V = len(vocab)
    eos_id = stoi[args.eos] if args.eos and args.eos in stoi else None

    # 配置
    if args.config_json and os.path.exists(args.config_json):
        cfg = json.load(open(args.config_json, "r", encoding="utf-8"))
    else:
        # 与训练脚本保持一致的关键字段（推理时将dropout设为0.0）
        cfg = {
            "context_window": 32,
            "d_model": 128,
            "n_layers": 8,
            "n_heads": 8,
            "dropout": 0.0,         # 推理关闭dropout
        }
    cfg["vocab_size"] = V

    # 构建模型并加载权重
    model = Llama(cfg).to(device)
    load_weights_safely(model, args.ckpt, device)
    model.eval()

    # 交互模式（单轮，不保留历史；可随时改字数）
    print("\n== 单轮推理（不记录上下文）==")
    print("输入内容后回车生成；输入命令例如 ':n 120' 调整本次/后续默认字数，':q' 退出。\n")
    max_new_tokens = args.max_new_tokens

    while True:
        try:
            line = input(f">> (n={max_new_tokens}) ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not line:
            continue
        if line.startswith(":q"):
            print("Bye.")
            break
        if line.startswith(":n"):
            # 改默认生成长度：例如 ':n 80'
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                max_new_tokens = int(parts[1])
                print(f"[set] max_new_tokens = {max_new_tokens}")
            else:
                print("用法: :n 120")
            continue

        # 单轮生成（不拼接历史）
        out = generate(
            model=model,
            device=device,
            stoi=stoi,
            itos=itos,
            config=cfg,
            prompt=line,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            eos_id=eos_id
        )
        print(out)

if __name__ == "__main__":
    main()
