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
# 模型组件（与你提供的训练版保持一致）
# -----------------------------
class RoPEMaskedAttentionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d_model = config['d_model']
        n_heads = config['n_heads']
        head_dim = d_model // n_heads

        self.w_q = nn.Linear(d_model, head_dim, bias=False)
        self.w_k = nn.Linear(d_model, head_dim, bias=False)
        self.w_v = nn.Linear(d_model, head_dim, bias=False)

        # 预计算旋转矩阵 R: (context_window, head_dim, head_dim)
        R = torch.zeros(
            (config['context_window'], head_dim, head_dim),
            dtype=torch.get_default_dtype()
        )
        for position in range(config['context_window']):
            for i in range(head_dim // 2):
                theta = 10000. ** (-2. * i / head_dim)
                m_theta = position * theta
                R[position, 2 * i, 2 * i] = np.cos(m_theta)
                R[position, 2 * i, 2 * i + 1] = -np.sin(m_theta)
                R[position, 2 * i + 1, 2 * i] = np.sin(m_theta)
                R[position, 2 * i + 1, 2 * i + 1] = np.cos(m_theta)
        self.register_buffer("R", R, persistent=False)

    def forward(self, x):
        # x: (B, T, D)
        B, T, _ = x.shape
        q = self.w_q(x)  # (B,T,dh)
        k = self.w_k(x)  # (B,T,dh)
        v = self.w_v(x)  # (B,T,dh)

        # 应用 RoPE 旋转：逐位置左乘 R_t
        # 通过把 batch 维挪到 bmm 的 batch 维上： (T,B,dh) @ (T,dh,dh) -> (T,B,dh) -> (B,T,dh)
        q_rot = (torch.bmm(q.transpose(0, 1), self.R[:T])).transpose(0, 1)
        k_rot = (torch.bmm(k.transpose(0, 1), self.R[:T])).transpose(0, 1)

        attn = F.scaled_dot_product_attention(
            q_rot, k_rot, v,
            dropout_p=self.config.get('dropout', 0.0),
            is_causal=True
        )  # (B,T,dh)
        return attn

class RoPEMaskedMultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.heads = nn.ModuleList([RoPEMaskedAttentionHead(config) for _ in range(config['n_heads'])])
        self.linear = nn.Linear(config['d_model'], config['d_model'])
        self.dropout = nn.Dropout(config.get('dropout', 0.0))

    def forward(self, x):
        # 拼多头 -> 线性映射
        h = [head(x) for head in self.heads]        # n_heads * (B,T,dh)
        x = torch.cat(h, dim=-1)                    # (B,T,D)
        x = self.linear(x)                          # (B,T,D)
        x = self.dropout(x)
        return x

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x):                # x: (B,T,D)
        rms = x.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(rms + self.eps)
        return x_norm * self.weight

class SwiGLU(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.linear_gate = nn.Linear(size, size)
        self.linear = nn.Linear(size, size)
        beta = nn.Parameter(torch.ones(1))
        self.register_parameter("beta", beta)

    def forward(self, x):
        gate = self.linear_gate(x)
        swish_gate = gate * torch.sigmoid(self.beta * gate)
        return swish_gate * self.linear(x)

class LlamaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config['d_model']
        self.rms = RMSNorm(d, config.get('eps', 1e-8))
        self.attention = RoPEMaskedMultiHeadAttention(config)
        self.feedforward = nn.Sequential(
            nn.Linear(d, d),
            SwiGLU(d),
        )

    def forward(self, x):
        x = x + self.attention(self.rms(x))
        x = x + self.feedforward(self.rms(x))
        return x


class Llama(nn.Module):
    def __init__(self, config):
        super().__init__()
        V = config['vocab_size']
        D = config['d_model']
        L = config['n_layers']

        self.embeddings = nn.Embedding(V, D)
        self.llama_blocks = nn.Sequential(OrderedDict([(f"llama_{i}", LlamaBlock(config)) for i in range(L)]))
        self.head = nn.Linear(D, V, bias=True)
        # 权重共享
        self.head.weight = self.embeddings.weight

    def forward(self, idx, targets=None):
        x = self.embeddings(idx)   # (B,T,D)
        x = self.llama_blocks(x)
        logits = self.head(x)      # (B,T,V)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

# -----------------------------
# 生成（单轮，不记录历史）
# -----------------------------
# @torch.no_grad()
# def generate(model, device, stoi, itos, config, prompt, max_new_tokens=60, temperature=1.0, top_k=0, eos_id=None):
#     model.eval()
#     idx = torch.tensor(encode(stoi, prompt), dtype=torch.long, device=device).view(1, -1)

#     for _ in range(max_new_tokens):
#         logits = model(idx[:, -config['context_window']:])
#         next_logits = logits[:, -1, :]

#         if temperature <= 0:
#             next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
#         else:
#             next_logits = next_logits / max(temperature, 1e-6)
#             if top_k and top_k > 0:
#                 v, ix = torch.topk(next_logits, k=min(top_k, next_logits.size(-1)))
#                 probs = torch.zeros_like(next_logits).scatter_(1, ix, F.softmax(v, dim=-1))
#             else:
#                 probs = F.softmax(next_logits, dim=-1)
#             next_id = torch.multinomial(probs, num_samples=1)

#         if eos_id is not None and next_id.item() == eos_id:
#             break

#         idx = torch.cat([idx, next_id], dim=1)

#     return decode(itos, idx[0].tolist())

@torch.no_grad()
def generate(model, device, stoi, itos, config, prompt,
             max_new_tokens=60,
             group_size=3,
             temperature=1.0,
             eos_id=None,
             repetition_penalty=1.1,
             first_step_extra_k=0,
             stream=True,
             on_text=None):
    """
    若 stream=True, 将在生成过程中实时输出（或回调）新增文本片段。
    on_text: Callable[[str], None]，默认为 print(..., end="", flush=True)
    """
    assert max_new_tokens % group_size == 0, "max_new_tokens 必须能被 group_size 整除"
    assert group_size >= 1, "group_size 必须 >= 1"
    model.eval()

    if on_text is None and stream:
        def _default_out(s: str):
            print(s, end="", flush=True)
        on_text = _default_out

    idx = torch.tensor(encode(stoi, prompt), dtype=torch.long, device=device).view(1, -1)

    def apply_repetition_penalty(next_logits, generated_ids, penalty: float):
        if penalty is None or penalty == 1.0 or generated_ids.numel() == 0:
            return next_logits
        uniq = torch.unique(generated_ids)
        pos_mask = next_logits[0, uniq] > 0
        next_logits[0, uniq[pos_mask]] /= penalty
        next_logits[0, uniq[~pos_mask]] *= penalty
        return next_logits

    def step_logits(cur_idx):
        logits = model(cur_idx[:, -config['context_window']:])
        return logits[:, -1, :]  # [1, vocab]

    def logits_to_probs(next_logits):
        if temperature <= 0:
            probs = torch.zeros_like(next_logits)
            probs[0, torch.argmax(next_logits, dim=-1)] = 1.0
            return probs
        return F.softmax(next_logits / max(temperature, 1e-6), dim=-1)

    def topk_from_probs(probs_1d, k):
        """probs_1d: [vocab]"""
        k = min(k, probs_1d.numel())
        vals, inds = torch.topk(probs_1d, k=k, dim=-1)  # [k]
        return inds.tolist(), vals.tolist()

    def append_token(cur_idx, token_id):
        tid = torch.tensor([[token_id]], dtype=torch.long, device=device)  # [1,1]
        return torch.cat([cur_idx, tid], dim=1)  # [1, L+1]

    def emit_tokens(token_list):
        """逐 token 解码并输出（更平滑的‘实时’），也避免某些 BPE 边界一次性拼接的突兀感。"""
        nonlocal idx, final_text
        for t in token_list:
            # 仅解码新增 token；若你的 decode 需要上下文才能正确拼接空格/合并，可改成一次性解码片段
            piece = decode(itos, [t])
            if stream:
                on_text(piece)
            final_text += piece

    generated = 0
    final_text = decode(itos, idx[0].tolist())  # 起始 prompt 的文本（用于函数返回）

    while generated < max_new_tokens:
        beam = [(idx, [], 0.0)]  # (cur_idx, tokens_in_group, cum_logp)

        for step in range(group_size):
            new_beam = []
            step_top_k = group_size + first_step_extra_k if step == 0 else group_size

            for cur_idx, tokens, logp in beam:
                next_logits = step_logits(cur_idx)
                next_logits = apply_repetition_penalty(next_logits, cur_idx[0], repetition_penalty)
                probs = logits_to_probs(next_logits)          # [1, vocab]
                probs_1d = probs.squeeze(0)                   # [vocab]
                top_inds, top_probs = topk_from_probs(probs_1d, step_top_k)

                for t, p in zip(top_inds, top_probs):
                    next_idx = append_token(cur_idx, t)
                    next_tokens = tokens + [t]
                    next_logp = logp + torch.log(torch.tensor(p + 1e-12, device=device)).item()
                    new_beam.append((next_idx, next_tokens, next_logp))

            beam = new_beam

        # 选出本组最优路径
        best_idx, best_tokens, _ = max(beam, key=lambda x: x[2])

        # 实时输出：逐 token 回调
        emit_tokens(best_tokens)

        # 推进主序列
        idx = best_idx
        generated += len(best_tokens)

        # 提前终止（遇到 eos）
        if eos_id is not None and eos_id in best_tokens:
            # 仍然保持与原逻辑一致，裁剪 idx 到 eos 之后的位置
            cut_pos = best_tokens.index(eos_id)
            keep_len = idx.shape[1] - (len(best_tokens) - (cut_pos + 1))
            idx = idx[:, :keep_len]
            break

    return final_text


# -----------------------------
# 加载权重（兼容 PyTorch 2.6+）
# -----------------------------
def load_weights_safely(model, ckpt_path, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location=device)
    except Exception:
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
    parser = argparse.ArgumentParser(description="Single-turn inference (no dialog history) for your custom Llama.")
    parser.add_argument("--vocab_file", type=str, default="dataset/yifu.txt",
                        help="与训练一致的文本文件，用来构建字符集。")
    parser.add_argument("--ckpt", type=str, default="model.pth",
                        help="权重文件路径。")
    parser.add_argument("--config_json", type=str, default="",
                        help="训练时的config.json；若不提供则使用一套默认配置。")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"],
                        help="设备选择。")
    parser.add_argument("-n", "--max_new_tokens", type=int, default=60, help="默认生成字数。")
    parser.add_argument("--temperature", type=float, default=1.0, help="采样温度，<=0 则贪心。")
    parser.add_argument("--top_k", type=int, default=0, help="top-k 采样，0 表示不启用。")
    parser.add_argument("--seed", type=int, default=-1, help="随机种子，<0 表示不固定。")
    parser.add_argument("--eos", type=str, default="", help="可选：指定一个单字符作为EOS。")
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

    # 配置（与训练保持字段一致；推理强制关闭dropout）
    if args.config_json and os.path.exists(args.config_json):
        cfg = json.load(open(args.config_json, "r", encoding="utf-8"))
    else:
        cfg = {
            "context_window": 128,
            "d_model": 128,
            "n_layers": 12,
            "n_heads": 8,
            "eps": 1e-9,
            "dropout": 0.3,  # 训练时用；下面会在推理中覆盖为0.0
        }
    cfg["vocab_size"] = V
    # 推理关闭 dropout
    cfg["dropout"] = 0.0

    # 构建模型并加载权重
    model = Llama(cfg).to(device)
    load_weights_safely(model, args.ckpt, device)
    model.eval()

    print("\n== 单轮推理（不记录上下文）==")
    print("输入后回车生成；命令 ':n 120' 改字数，':q' 退出。\n")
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
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                max_new_tokens = int(parts[1])
                print(f"[set] max_new_tokens = {max_new_tokens}")
            else:
                print("用法: :n 120")
            continue

        # out = generate(
        #     model=model,
        #     device=device,
        #     stoi=stoi,
        #     itos=itos,
        #     config=cfg,
        #     prompt=line,
        #     max_new_tokens=max_new_tokens,
        #     temperature=args.temperature,
        #     top_k=args.top_k,
        #     eos_id=eos_id
        # )
        out = generate(
            model=model,
            device=device,
            stoi=stoi,
            itos=itos,
            config=cfg,
            prompt=line,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            eos_id=eos_id
        )
        # print(out)

if __name__ == "__main__":
    main()

"""
目前是可接受性能下的最优化了
联合概率pair3一组，首部+1
重复惩罚
"""