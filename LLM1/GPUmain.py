import sys
sys.stdout.reconfigure(encoding='utf-8')

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from matplotlib import pyplot as plt
import time
import pandas as pd
import urllib.request
from collections import OrderedDict
import json

MASTER_CONFIG = {
    # 参数放这里
}

writer = SummaryWriter(log_dir="runs/exp1")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(torch.cuda.is_available())
lines = open('dataset/yifu_split.txt', 'r', encoding='utf-8').read()
# 整理词表(字符级&去重)
vocab = sorted(list(set(lines)))
#词表输出
head_num = 50
# print(f'词表前{head_num}个:', vocab[:head_num])
# print(f'词表大小:{len(vocab)}')
#词表双向映射
itos = {i: ch for i, ch in enumerate(vocab)}
stoi = {ch: i for i, ch in enumerate(vocab)}

def encode(s):
    return [stoi[ch] for ch in s]

def decode(I):
    return ''.join([itos[i] for i in I])

# print(encode('悟空拿命来'), decode(encode('悟空拿命来')))

#数据集编码
dataset = torch.tensor(encode(lines), dtype=torch.int16).to(device)
# print(dataset.shape)
# print(dataset)

#构建batch
def get_batches(data, split, batch_size, context_window, config=MASTER_CONFIG):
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

# 根据上面构造的get_batchs()函数，更新参数字典。
# update 不存在则追加，存在则更新
MASTER_CONFIG.update({
    'context_window': 32,      # 滑动窗口采样，设置采样大小
    'vocab_size': len(vocab),
    'd_model': 128,
    'n_layers': 8, 
    'n_heads': 8,
    'epochs': 2000,
    'log_interval': 50,
    'batch_size': 32,
})

xs, ys = get_batches(dataset, 'train', MASTER_CONFIG['batch_size'], MASTER_CONFIG['context_window'])
# print([decode(xs[0].tolist()), decode(ys[0].tolist())])

@torch.no_grad()
def evaluate_loss(model, config=MASTER_CONFIG):
    #评估结果存储变量
    out = {}
    #将模型置为评估模式
    model.eval()
    #分别会在训练集和验证集里通过get_batchs()函数获取评估数据
    for split in ['train', 'val']:
        losses = []
        
        #评估10个batch
        for _ in range(10):
            
            xb, yb = get_batches(dataset, split, config['batch_size'], config['context_window'])
            _, loss = model(xb, yb)
            losses.append(loss.item())

        out[split] = np.mean(losses)
    # 评估完毕,模型置为训练状态
    model.train()
    return out

class RMSNorm(nn.Module):
    def __init__(self, layer_shape, eps=1e-8, bias=False):
        super().__init__()
        # 注册可训练参数
        self.register_parameter('scale', nn.Parameter(torch.ones(layer_shape)))

    def forward(self, x):
        ff_rms = torch.linalg.norm(x, dim=(1, 2)) * x[0].numel() ** -0.5
        raw = x / ff_rms.unsqueeze(-1).unsqueeze(-1)
        return self.scale[:x.shape[1], :].unsqueeze(0) * raw
    
# 单头注意力机制
class RoPEMaskedAttentionHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # 计算Q权重矩阵
        self.w_q = nn.Linear(config['d_model'], config['d_model'], bias=False)
        # 计算K权重矩阵
        self.w_k = nn.Linear(config['d_model'], config['d_model'], bias=False)
        # 计算V权重矩阵
        self.w_v = nn.Linear(config['d_model'], config['d_model'], bias=False)
        # 获得位置编码矩阵
        self.R = self.get_rotary_matrix(config['context_window'], config['d_model'])

    def get_rotary_matrix(self, context_window, embedding_dim):
        # 初始化一个0填充，形状为（context_window, embedding_dim, embedding_dim）的张量矩阵，其中context_window为token数量，后面两个embedding_dim组成正方形矩阵，与后面的attention计算对齐格式
        R = torch.zeros((context_window, embedding_dim, embedding_dim), requires_grad=False)
        
        # 遍历每一个位置的token
        for position in range(context_window):
            # 还记得我的上一篇文章中说的，对于特征，两两组合吗，因此需要循环的次数为embedding_dim除以2
            for i in range(embedding_dim // 2):
                # 设置θ值，采样频率，或者说旋转频率，旋转角都可以，除以embedding_dim防止梯度问题。
                theta = 10000. ** (-2. * (i - 1) / embedding_dim)
                # 根据欧拉公式，计算旋转的角度，分别有sin 和cos，将计算拉到复数空间，并将旋转角度应用在上面的0填充的矩阵
                m_theta = position * theta
                R[position, 2 * i, 2 * i] = np.cos(m_theta)
                R[position, 2 * i, 2 * i + 1] = -np.sin(m_theta)
                R[position, 2 * i + 1, 2 * i] = np.sin(m_theta)
                R[position, 2 * i + 1, 2 * i + 1] = np.cos(m_theta)
                # 得到的结果是旋转位置编码矩阵，到这里还没覆盖到attention
        return R
    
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
        q_rotated = (torch.bmm(q.transpose(0, 1), self.R[:m].to(x.device))).transpose(0, 1)
        k_rotated = (torch.bmm(k.transpose(0, 1), self.R[:m].to(x.device))).transpose(0, 1)
        
        activations = F.scaled_dot_product_attention(
            q_rotated,
            k_rotated,
            v,
            dropout_p=0.1,
            is_causal=True # 启用因果编码(防止看到未来token)
        )

        # 若 return_attn_weights 参数为1，则对attention进行掩码
        if return_attn_weights:
            """
            创建掩码矩阵，取左下三角
            0       * -∞  -∞  -∞  -∞
            1       *  *  -∞  -∞  -∞
            2       *  *   *  -∞  -∞
            3       *  *   *   *  -∞
            4       *  *   *   *   *
            """
            # tril = triangular lower（下三角），会保留矩阵的下三角部分（包括对角线）
            # 上三角部分全部置为 0。diagonal=0 表示包含主对角线。
            # diagonal = 0 → 主对角线（从左上到右下的那条线）
            # diagonal > 0 → 往上移动，保留更多上方的元素
            # diagonal < 0 → 往下移动，保留更少的上方元素
            attn_mask = torch.tril(torch.ones(m, m, device=x.device), diagonal=0)
            
            # 计算注意力权重矩阵，并归一化
            # torch.tensor 和 numpy.ndarray 可以互相兼容
            # 额外加分（bias mask），它会改变注意力分数的大小，而不是直接屏蔽
            attn_weights = torch.bmm(q_rotated, k_rotated.transpose(1, 2)) \
                / np.sqrt(d) \
                + attn_mask
            attn_weights = F.softmax(attn_weights, dim=-1)
            return activations, attn_mask
        return activations

# 多头注意力机制
class RoPEMaskedMultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.heads = nn.ModuleList([
            RoPEMaskedAttentionHead(config) for _ in range(config['n_heads'])
        ])
        
        # 多个完整Head -> 单一Head
        self.linear = nn.Linear(config['n_heads'] * config['d_model'], config['d_model'])
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # x -> (batch, sequence, dimension)
        heads = [h(x) for h in self.heads]
        x = torch.cat(heads, dim=-1)
        x = self.linear(x)
        # 随机置0
        x = self.dropout(x)
        return x
    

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
    

# 构建训练函数
def train(model, optimizer, scheduler=None, config=MASTER_CONFIG, print_logs=False):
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
        logits, loss = model(xs, targets=ys)

        # 注:梯度批间平均，使得梯度不依赖batch_size
        # 反向传播更新权重参数，更新学习率优化器
        # backward 直接回溯整个计算图，默认梯度累加，因此需要清空
        # 梯度累计设计目的:显存不够时便于分多个小批次进行计算并累加
        loss.backward()
        optimizer.step() # 用梯度更新模型

        # 学习率调度器 lr_scheduler
        if scheduler:
            scheduler.step()

        if epoch % config['log_interval'] == 0:
            batch_time = time.time() - start_time
            
            x = evaluate_loss(model)
            losses += [x]

            writer.add_scalar("Loss/train", loss.item(), epoch)
            if print_logs:
                print(
                    f"Epoch {epoch} | "
                    f"val loss {x['val']:.3f} | "
                    f"Time {batch_time:.3f} | "
                    f"ETA in seconds {batch_time * (config['epochs'] - epoch)/config['log_interval'] :.3f}"
                )
            start_time = time.time()
            # 输出下一轮学习率(若使用lr_scheduler)
            # 看对象是否为None(方法是否定义:__bool__ -> __len__ -> None)
            # if scheduler:
            #     print("lr: ", scheduler.get_lr())
    
    print("Validation loss:", losses[-1]['val'])
    # DataFrame 将数据转换为Pandas DataFrame对象
    # 其需要为Pandas可识别格式: list(list's list),dict,Numpy.Array
    # 多维数据生成多列，每列默认按索引或字典键命名
    # plot 底层调用Matplotlib，默认绘制折线图
    # plt.show() 显示图像
    # python是模块单例缓存机制！！！
    return pd.DataFrame(losses).plot()

# train(model, optimizer)
# plt.show()
# 咱能修！

# \n 的ASCII为10，比所有可见字符都小，会被sorted(由小到大)排在前面。
# 推理函数
def generate(model, config=MASTER_CONFIG, max_new_tokens=30):
    # 生成五个换行符作为输入数据
    idx = torch.tensor(encode('一名少女站在遮风的山壁高崖之间')).view(-1, 1).long().to(device)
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

class RopeModel(nn.Module):
    def __init__(self, config=MASTER_CONFIG):
        super().__init__()
        self.config = config

        # embedding 输入:词表大小,输出:维度大小
        self.embedding = nn.Embedding(config['vocab_size'],config['d_model'])
        # RMS Norm
        self.rms = RMSNorm((config['context_window'], config['d_model']))
        # Rope+Attention
        self.rope_attention = RoPEMaskedMultiHeadAttention(config)
        # Feedforward
        self.linear = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            nn.ReLU(config['d_model']), # 还是ReLU好用
            nn.Linear(config['d_model'], config['vocab_size'])
        )
        # 重要
        print('模型参数量:', sum([m.numel() for m in self.parameters()]))

    def forward(self, idx, targets=None):
        # id->vocab_vec
        x = self.embedding(idx)
        # RMS
        x = self.rms(x)
        # RoPE+Attention
        # Attention是覆盖到原矩阵的(与论文一致)
        x = x + self.rope_attention(x)
        # Feedforward
        logits = self.linear(x) # 自动执行了Sequential
        # logits一般指模型最后一层输出的原始分数(未经过sigmoid和softmax)
        # Pytorch的CE自带log_softmax
        # logits = F.softmax(a, dim=1)

        # 条件判断目标值是否存在，如果不存在，则只输出模型输出的结果，如果目标值存在，则还要返还loss值
        if targets is not None:
            # 自带one-hot处理，标签标量即可 -> 类别索引(从0开始)
            loss = F.cross_entropy(
                # view 用来重新调整张量形状，不会复制数据，只是改变看法
                # -1 代表自动推断该维度大小，第二个是拉平到一维
                logits.view(-1, self.config['vocab_size']), targets.view(-1)
            )
            return logits, loss
        return logits # 倾向于不加else

# model = SimpleBrokenModel(MASTER_CONFIG)

# xs, ys = get_batches(dataset, 'train', MASTER_CONFIG['batch_size'], MASTER_CONFIG['context_window'])
# logits, loss = model(xs, ys)
# # 未训练 | tensor(8.3735, grad_fn=<NllLossBackward0>)
# print(loss)

# 配置优化器
# model = RopeModel(MASTER_CONFIG)
# optimizer = torch.optim.Adam(
#     model.parameters() #优化器执行优化全部模型参数
# )

# print([''.join(x) for _, x in enumerate(generate(model))][4])
# t = time.time()
# train(model, optimizer)
# plt.show()
# print(time.time() - t)
# print([''.join(x) for _, x in enumerate(generate(model))][4])

class LlamaBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rms = RMSNorm((config['context_window'], config['d_model']))
        self.attention = RoPEMaskedMultiHeadAttention(config)
        self.feedforward = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            nn.ReLU(config['d_model']),
        )

    def forward(self, x):

        x = self.rms(x) 
        x = x + self.attention(x)
        x = self.rms(x) 
        x = x + self.feedforward(x)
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
        # FFN层，包含：线性层、激活函数非线性变换、再用线性层输出最终解码数值。
        self.ffn = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model']),
            SwiGLU(config['d_model']),
            nn.Linear(config['d_model'], config['vocab_size']),
        )

        # 看看咱们的大模型多少参数！
        print("model params:", sum([m.numel() for m in self.parameters()]))

    def forward(self, idx, targets=None):
        # embedding嵌入
        x = self.embeddings(idx)
        # Llama模型计算
        x = self.llama_blocks(x)
        # FFN计算，得到logits
        logits = self.ffn(x)

        # 推理阶段没有目标值，只输出结果
        if targets is None:
            return logits
        # 训练阶段，有目标值，需要输出结果，以及loss，用于反向传播更新权重！
        else:
            loss = F.cross_entropy(logits.view(-1, self.config['vocab_size']), targets.view(-1))
            return logits, loss
        
llama = Llama(MASTER_CONFIG).to(device)
xs, ys = get_batches(dataset, 'train', MASTER_CONFIG['batch_size'], MASTER_CONFIG['context_window'])
logits, loss = llama(xs, ys)
optimizer = torch.optim.Adam(
    llama.parameters(),
    betas=(.9, .95),
    weight_decay=.1,
    eps=1e-9,
    lr=1e-3
)
# 余弦退火
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 300, eta_min=1e-5)
train(llama, optimizer, scheduler=scheduler, print_logs=True)

# 保存
config_save_path = "./hf_model_save/config.json"
with open(config_save_path, 'w') as f:
    json.dump(MASTER_CONFIG, f)

model_save_path = "./hf_model_save/pytorch_model.bin"
torch.save(llama.state_dict(), model_save_path)

optimizer_save_path = "./hf_model_save/optimizer.pt"
torch.save(llama.state_dict(), optimizer_save_path)

scheduler_save_path = "./hf_model_save/scheduler.pt"
torch.save(scheduler.state_dict(), scheduler_save_path)

# 推理
llama.eval()
output = generate(llama, MASTER_CONFIG)
x = "一名少女站在遮风的山壁高崖之间"
print(x[:-1] + output[len(x) - 1])
print(output)
