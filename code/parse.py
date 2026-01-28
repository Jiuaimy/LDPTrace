"""
命令行参数解析模块

该模块定义了LDPTrace系统的所有命令行参数，包括：
- 隐私预算设置
- 网格划分参数
- 实验配置
- 数据集选择
- 系统选项

所有参数都有合理的默认值，支持灵活的实验配置。

"""

import argparse

# 创建参数解析器
parser = argparse.ArgumentParser(description='LDPTrace: 基于局部差分隐私的轨迹生成系统')

# 隐私保护参数
parser.add_argument('--epsilon', type=float, default=1.5,
                    help='隐私预算ε，越小隐私保护越强 (默认: 1.5)')

# 网格划分参数
parser.add_argument('--grid_num', type=int, default=6,
                    help='网格边长n，地理空间将被划分为n×n的网格 (默认: 6)')

# 实验参数
parser.add_argument('--query_num', type=int, default=200,
                    help='实验中使用的查询数量，用于评估点查询准确性 (默认: 200)')

# 数据集参数
parser.add_argument('--dataset', type=str, default='oldenburg',
                    choices=['oldenburg', 'porto', 'campus'],
                    help='选择数据集: oldenburg、porto 或 campus (默认: oldenburg)')

# 系统控制参数
parser.add_argument('--re_syn', action='store_true',
                    help='是否重新生成合成轨迹，为False时使用已保存的文件 (默认: False)')

parser.add_argument('--max_len', type=float, default=0.9,
                    help='轨迹最大长度的分位数阈值，用于限制轨迹长度 (默认: 0.9)')

parser.add_argument('--multiprocessing', action='store_true',
                    help='是否使用多进程并行计算，提高处理大型数据集的速度 (默认: False)')

# 解析命令行参数
args = parser.parse_args()
