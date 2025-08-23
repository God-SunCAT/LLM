import torch
import numpy
import matplotlib.pyplot as plt

shape = (24, 128)
dtype = torch.float16

Q_data = torch.randn(*shape,dtype=dtype)

# 128个特征数值两两成对
Q_data_token_split_into_pairs = \
    Q_data.float().view(Q_data.shape[0], -1, 2)
# 初始化旋转编码器
zero_to_one_split_into_64_parts = \
    torch.tensor(range(64))/64

# 计算频率 看不懂
rope_theta=100000
freqs = 1.0 / (rope_theta ** zero_to_one_split_into_64_parts)

# 旋转
# (24, 64)
# (24, 1) | freqs^T (1, 64)
freqs_for_each_token = torch.outer(torch.arange(24), freqs)

# torch.polar(幅值 magnitude, 相位角度 angle)
# 将极坐标形式的实数转换为复数
# magnitude -> r 极坐标系圆的半径
# angle -> theta
# z = r * (cos(theta) + i * sin(theta))
# 得到形状不变，但是转换成复数表示的极坐标。
# torch.tensor支持复数
freqs_cis = torch.polar(torch.ones_like(freqs_for_each_token), freqs_for_each_token)
print(freqs_cis.shape, freqs_cis[2].shape)
#画图
for z in range(freqs_cis.shape[0]):
    value = freqs_cis[z]
    plt.figure()
    for i, element in enumerate(value):
        plt.plot(
            [0,element.real], 
            [0, element.imag],
            color='blue',
            linewidth=1,
            label=f'Index:{i}'
            )
        plt.annotate(
            f'{i}',
            xy=(element.real, element.imag),
            color='red'
            )
    plt.xlabel('Real')
    plt.ylabel('Imaginary')
    plt.title('Plot of one row of freqs_cis')
    plt.show()

# 将128个特征两两组成一对的数据拉入 复数表示的极坐标系
# 传入张量最后一维必须是2
# 索引0 -> Real
# 索引 -> Imag
# 传入张量 dtype float32/64
# 传出张量 dtype complex64/128
q_per_token_as_complex_numbers = torch.view_as_complex(Q_data_token_split_into_pairs)

# 将旋转位置信息加入到数据中
# 正常虚数运算规则
q_per_token_as_complex_numbers_rotated = q_per_token_as_complex_numbers * freqs_cis
# ([24, 64])
# print(q_per_token_as_complex_numbers_rotated.shape)

# 转回笛卡尔坐标系 不就是虚数转实数吗，说这么高大上
q_per_token_split_into_pairs_rotated = torch.view_as_real(q_per_token_as_complex_numbers_rotated)
# ([24, 64, 2])
# print(q_per_token_split_into_pairs_rotated.shape)

# (24, 64, 2) -> (24, 128)
q_per_token_rotated = q_per_token_split_into_pairs_rotated.view(Q_data.shape)

"""
梳理喵~

1. 特征值两两配对
2. 初始化编码器+计算频率
3. 外积 分配各个序列的旋转 | 每个特征的基础旋转 * 序列值
4. 旋转值 笛卡尔坐标系转极坐标系()
    torch.polar(r, theta) -> 欧拉公式 r * (cos(theta) + i * sin(theta))
5. 特征值 笛卡尔坐标系转极坐标系
6. 复数相乘 -> 旋转
7. 结果 极坐标系转笛卡尔坐标系
8. 还原 反两两配对
"""