import os
import sys
sys.stdout.reconfigure(encoding='utf-8')

import torch
from torch import nn
from torch.nn import functional as F
import torch.nn.utils as nn_utils
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import time
import pandas as pd
from collections import OrderedDict

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 先把模型架构做好
# Attention+RMSNorm+SwiGLU
# 单头注意力机制
class RoPEMaskedAttentionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # 计算Q权重矩阵
        self.w_q = nn.Linear(config['d_model'], config['d_model'] // config['n_heads'], bias=False)
        # 计算K权重矩阵
        self.w_k = nn.Linear(config['d_model'], config['d_model'] // config['n_heads'], bias=False)
        # 计算V权重矩阵
        self.w_v = nn.Linear(config['d_model'], config['d_model'] // config['n_heads'], bias=False)

        # 获得位置编码矩阵
        R = torch.zeros((config['context_window'], config['d_model'] // config['n_heads'], config['d_model'] // config['n_heads']), dtype=torch.get_default_dtype())
        # 初始化一个0填充，形状为（context_window, embedding_dim, embedding_dim）的张量矩阵，其中context_window为token数量，后面两个embedding_dim组成正方形矩阵，与后面的attention计算对齐格式
        # 遍历每一个位置的token
        embedding_dim = self.config['d_model'] // self.config['n_heads']
        for position in range(self.config['context_window']):
            # 还记得我的上一篇文章中说的，对于特征，两两组合吗，因此需要循环的次数为embedding_dim除以2
            for i in range(embedding_dim // 2):
                # 设置θ值，采样频率，或者说旋转频率，旋转角都可以，除以embedding_dim防止梯度问题。
                theta = 10000. ** (-2. * i / embedding_dim) # 角频率
                # 根据欧拉公式，计算旋转的角度，分别有sin 和cos，将计算拉到复数空间，并将旋转角度应用在上面的0填充的矩阵
                m_theta = position * theta  # 相位
                R[position, 2 * i, 2 * i] = np.cos(m_theta)
                R[position, 2 * i, 2 * i + 1] = -np.sin(m_theta)
                R[position, 2 * i + 1, 2 * i] = np.sin(m_theta)
                R[position, 2 * i + 1, 2 * i + 1] = np.cos(m_theta)
                # 得到的结果是旋转位置编码矩阵，到这里还没覆盖到attention
        self.register_buffer("R", R, persistent=False)
        # PyTorch 在做 .to(device) 的时候，只会处理:
        # Parameter（nn.Parameter）：会参与梯度更新，被优化器更新。
        # Buffer（通过 register_buffer 注册的张量）：不会被优化器更新，但会被视为模型的一部分。


    def forward(self, x, return_attn_weights=False):
        # x -> (batch, sequence, dimension)
        b, m, d = x.shape
        # 线性变换
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        # batch matrix multiplication
        # transpose 交换两个维度的索引->转置
        # q是列向量才需要转置为行向量
        # q.transpose -> (sequence, batch, dimension)
        # self.R -> (context_windows -> m, dim, dim)
        q_rotated = (torch.bmm(q.transpose(0, 1), self.R[:m])).transpose(0, 1)
        k_rotated = (torch.bmm(k.transpose(0, 1), self.R[:m])).transpose(0, 1)
        
        activations = F.scaled_dot_product_attention(
            q_rotated,
            k_rotated,
            v,
            dropout_p=self.config['dropout'],
            is_causal=True # 启用因果编码(防止看到未来token)
        )
        return activations

# 多头注意力机制
class RoPEMaskedMultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.heads = nn.ModuleList([
            RoPEMaskedAttentionHead(config) for _ in range(config['n_heads'])
        ])
        
        # 多个Head -> 单一Head
        self.linear = nn.Linear(config['d_model'], config['d_model'])
        self.dropout = nn.Dropout(self.config['dropout'])

    def forward(self, x):
        # x -> (batch, sequence, dimension)
        heads = [h(x) for h in self.heads]
        x = torch.cat(heads, dim=-1)
        x = self.linear(x)
        # 随机置0
        x = self.dropout(x)
        return x
    
# class RMSNorm(nn.Module):
#     def __init__(self, layer_shape, eps=1e-8, bias=False):
#         super().__init__()
#         # 注册可训练参数
#         self.register_parameter('scale', nn.Parameter(torch.ones(layer_shape)))

#     def forward(self, x):
#         ff_rms = torch.linalg.norm(x, dim=(1, 2)) * x[0].numel() ** -0.5
#         raw = x / ff_rms.unsqueeze(-1).unsqueeze(-1)
#         return self.scale[:x.shape[1], :].unsqueeze(0) * raw
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps
    def forward(self, x):                      # x: (B, T, D)
        rms = x.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(rms + self.eps)
        return x_norm * self.weight

   
class SwiGLU(nn.Module):
    # 门控激活函数，知道输入输出就行，没必要抓其原理
    def __init__(self, size):
        super().__init__()
        # 定义一个门控的线性层，输入输出都是门控结构的尺寸 
        self.linear_gate = nn.Linear(size, size) 
        # 门控结构主干线性层 
        self.linear = nn.Linear(size, size)
        # 初始化一个随机数作为beta系数  
        self.beta = torch.randn(1, requires_grad=True)  

        # nn.Parameter用于指定某一层参数为可学习的，即本来不能通过训练更改参数，现在变成了可以经过训练来更新的参数。
        self.beta = nn.Parameter(torch.ones(1))
        # 将随机数beta指定为一个名为beta的神经网络层
        self.register_parameter("beta", self.beta)

    def forward(self, x):
        # Swish门控但愿的计算：（从括号里开始）对于原始输入的数据张量，经过线性变换乘以beta系数，再经过sigmoid变换为0-1之间的值，再乘以原数据经过门控线性变换。总的来说，线型输出经过非线性变换，再应用到线性变换的结果，元素按位置相乘，修正原本数据张量，就是这个门控结构做的事情。
        swish_gate = self.linear_gate(x) * torch.sigmoid(self.beta * self.linear_gate(x))
        # 将门控结构输出的值再按位乘以线型输出的原数据张量
        # 为啥这么做，我不知道，但是论文复现的代码就是这样滴，有兴趣可以研究一下，我没研究过。
        out = swish_gate * self.linear(x)  
        return out
    
# 构建模型
# LlamaBlock+Llama
class LlamaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rms = RMSNorm(config['d_model'], config['eps'])
        self.attention = RoPEMaskedMultiHeadAttention(config)
        self.feedforward = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            SwiGLU(config['d_model']),
        )

    def forward(self, x): 
        x = x + self.attention(self.rms(x))
        x = x + self.feedforward(self.rms(x))
        return x
    

class Llama(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # Embedding不解释
        self.embeddings = nn.Embedding(config['vocab_size'], config['d_model'])
        # 根据传入的堆叠层数，创建Llama功能块，注意OrderedDict为一种特殊类型的字典数据，保留字典写入的顺序，先插入的数据在前，后插入的数据在后。
        # 这里，我们将llama的功能块堆叠4层
        self.llama_blocks = nn.Sequential(
            OrderedDict([(f"llama_{i}", LlamaBlock(config)) for i in range(config['n_layers'])])
        )
        self.head = nn.Linear(config['d_model'], config['vocab_size'])
        self.head.weight = self.embeddings.weight
        # 看看咱们的大模型多少参数！
        print("model params:", sum([m.numel() for m in self.parameters()]))

    def forward(self, idx, targets=None):
        # embedding嵌入
        x = self.embeddings(idx)
        # Llama模型计算
        x = self.llama_blocks(x)
        # FFN计算，得到logits
        logits = self.head(x)
        # 推理阶段没有目标值，只输出结果
        if targets is None:
            return logits
        # 训练阶段，有目标值，需要输出结果，以及loss，用于反向传播更新权重！
        else:
            loss = F.cross_entropy(logits.view(-1, self.config['vocab_size']), targets.view(-1))
            return logits, loss
        
# 辅助函数
# train+generate+get_batch+evaluate_loss
def get_batches(data, split, batch_size, context_window):
    #数据集切分：训练集(80%) 验证集(10%) 测试集(10%)
    train = data[:int(0.8 * len(data))]
    val = data[int(0.8 * len(data)): int(0.9 * len(data))]  #validation
    test = data[int(0.9 * len(data)):]

    batch_data = train
    if split == 'val':
        batch_data = val
    if split == 'test':
        batch_data = test

    #batch切分
    ix = torch.randint(0, batch_data.size(0) - context_window - 1, (batch_size,), device=device)
    # long把 dtype 转成 torch.int64（很多嵌入层/交叉熵损失要求 LongTensor 作为索引/标签
    x = torch.stack([batch_data[i:i+context_window] for i in ix]).long().to(device)
    y = torch.stack([batch_data[i+1:i+context_window+1] for i in ix]).long().to(device)

    # 返回特征值，目标值 (batch_size, context_window)
    return x, y


i2s = None # 暂不初始化
s2i = None

def encode(s):
    return [s2i[ch] for ch in s]

def decode(I):
    return ''.join([i2s[i] for i in I])

def evaluate_loss(model, dataset, config, writer, epoch):
    #评估结果存储变量
    out = {}
    #将模型置为评估模式
    model.eval()
    #分别会在训练集和验证集里通过get_batches()函数获取评估数据
    for split in ['val']:
        losses = []
        
        #评估10个batch
        for _ in range(20):
            
            xb, yb = get_batches(dataset, split, config['batch_size'], config['context_window'])
            _, loss = model(xb, yb)
            losses.append(loss.item())

        mean = np.mean(losses)
        writer.add_scalar("Loss/vl", mean, epoch // config['log_interval'])
        out[split] = mean
    # 评估完毕,模型置为训练状态
    model.train()
    return out

def train(model, optimizer, dataset, config, log_dir, scheduler=None, print_logs=False):
    writer = SummaryWriter(log_dir=log_dir)
    
    
    losses = []

    start_time = time.time()

    for epoch in range(config['epochs']):
        # one batch, one epoch

        optimizer.zero_grad() # 清空旧梯度
        xs, ys = get_batches(dataset, 'train', config['batch_size'], config['context_window'])

        # torch.nn.Module -> __call__ (对对象使用，而非类)
        # 当执行model(...)时候，会进入前向传播模式
        # 如果在训练会打开梯度追踪，@torch.no_grad修饰除外
        # 调用forward方法，并传入参数
        # 处理hooks(若定义)
        _, loss = model(xs, targets=ys)

        # 注:梯度批间平均，使得梯度不依赖batch_size
        # 反向传播更新权重参数，更新学习率优化器
        # backward 直接回溯整个计算图，默认梯度累加，因此需要清空
        # 梯度累计设计目的:显存不够时便于分多个小批次进行计算并累加
        loss.backward()
        nn_utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step() # 用梯度更新模型

        # 学习率调度器 lr_scheduler
        if scheduler:
            scheduler.step()

        writer.add_scalar("Loss/train", loss.item(), epoch)
        if os.path.exists("STOP") or loss.item() <= 1.2:
            torch.save(model.state_dict(), "checkpoints/model_paused.pth")
            torch.save(optimizer.state_dict(), "checkpoints/optim_paused.pth")
            # 推理测试
            model.eval()
            out = generate(llama, config, promote="一名少女站在遮风的山壁高崖之间", max_new_tokens=60)
            print(out)
            sys.exit(0)
        if os.path.exists("SAVE"):
            torch.save(model.state_dict(), f"checkpoints/model_save_{str(epoch)}_epoch.pth")
            torch.save(optimizer.state_dict(), f"checkpoints/optim_save_{str(epoch)}_epoch.pth")
        if epoch % config['log_interval'] == 0:
            torch.save(model.state_dict(), f"checkpoints/model_back_{str(epoch)}_epoch.pth")
            torch.save(optimizer.state_dict(), f"checkpoints/optim_back_{str(epoch)}_epoch.pth")

            batch_time = time.time() - start_time
            
            x = evaluate_loss(model, dataset, config, writer, epoch)
            losses += [x]

            if print_logs:
                print(
                    f"Epoch {epoch} | "
                    f"val loss {x['val']:.3f} | "
                    f"Time {batch_time:.3f} | "
                    f"ETA in seconds {batch_time * (config['epochs'] - epoch)/config['log_interval'] :.3f}"
                )
            start_time = time.time()

    
    print("Validation loss:", losses[-1]['val'])
    # DataFrame 将数据转换为Pandas DataFrame对象
    # 其需要为Pandas可识别格式: list(list's list),dict,Numpy.Array
    # 多维数据生成多列，每列默认按索引或字典键命名
    # plot 底层调用Matplotlib，默认绘制折线图
    # plt.show() 显示图像
    # python是模块单例缓存机制！！！
    # return pd.DataFrame(losses).plot()


def generate(model, config, promote,max_new_tokens=256):
    # 生成五个换行符作为输入数据
    idx = torch.tensor(encode(promote)).view(1, -1).long().to(device)
    # Python切片越界不会报错，只会返回实际存在的那部分
    
    for _ in range(max_new_tokens):
        # 推理时只依赖后面几个token
        logits = model(idx[:, -config['context_window']:])
        last_time_step_logits = logits[:, -1, :] # 会降维
        # 计算概率分布
        p = F.softmax(last_time_step_logits, dim=-1)
        # 计算next token -> 随机采样
        idx_next = torch.multinomial(p, num_samples=1)
        # 将新的idx通过张量拼接，写入序列
        idx = torch.cat((idx, idx_next), dim=-1)
    return [decode(x) for x in idx.tolist()]

# 调用
lines = open('dataset/yifu.txt', 'r', encoding='utf-8').read()
vocab = sorted(list(set(lines)))

i2s = {i: ch for i, ch in enumerate(vocab)}
s2i = {ch: i for i, ch in enumerate(vocab)}

dataset = torch.tensor(encode(lines), dtype=torch.int16).to(device)

MASTER_CONFIG = {
    'context_window': 192,      # 滑动窗口采样，设置采样大小
    'vocab_size': len(vocab),
    'd_model': 192,
    'n_layers': 8, 
    'n_heads': 8,
    'epochs': 300000,
    'log_interval': 1000,
    'batch_size': 32,

    'lr': 5e-4,            
    'weight_decay': 0.1, # 未知
    'betas': (0.9, 0.95), # 未知
    'eps': 1e-9,
    'dropout': 0.3,
    'warmup_steps': 200 # 未用 且 未知
}

llama = Llama(MASTER_CONFIG).to(device)

# optimizer = torch.optim.Adam(
#     llama.parameters(),
#     betas=MASTER_CONFIG['betas'],
#     weight_decay=MASTER_CONFIG['weight_decay'],
#     eps=MASTER_CONFIG['eps'],
#     lr=MASTER_CONFIG['lr']
# )
optimizer = torch.optim.AdamW(llama.parameters())

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 300, eta_min=1e-5) # 该优化器表现很好,不用换
train(llama, optimizer, dataset, MASTER_CONFIG, 'runs/exp1',scheduler=scheduler, print_logs=True)
# x = generate(llama, MASTER_CONFIG, promote="一名少女站在遮风的山壁高崖之间", max_new_tokens=60)
# print(x)
# Scheduler无用
# ShareWeight无用
# 多batch更新 !!! 无效
# RoPE优化 无效
# 优化器参数分组 无效

"""
多小头Attention
共享权重
Llama最终单一Linear输出层
梯度裁剪 !!!
改了一下旋转矩阵！！！
SwiGLU
"""