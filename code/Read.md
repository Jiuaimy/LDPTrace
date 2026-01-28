parse.py - 参数解析模块
详细说明了每个命令行参数的含义和作用

dataset.py - 数据集处理模块
读取Brinkhoff格式数据集的功能
数据集统计信息计算功能

utils.py - 工具函数模块
数学计算函数（欧几里得距离、DTW距离、点到线距离）
信息论度量（KL散度、JS距离）
马尔可夫矩阵预计算

grid.py - 网格模块
Grid类和GridMap类的详细说明
网格操作和路径查找功能

map_func.py - 映射函数模块
网格索引映射和反向映射功能
相邻网格对的索引处理

trajectory.py - 轨迹处理模块
轨迹格式转换功能
几何计算（直径、行程距离）
马尔可夫转移统计

ldp.py - LDP机制实现
LDP服务端和客户端基类
OUE（Optimal Unary Encoding）算法实现

experiment.py - 实验评估模块
多种评估指标的实现
查询处理和模式挖掘功能

attack.py - 攻击实验模块
重识别攻击和异常点攻击的实现
隐私保护效果评估

main.py - 主程序
LDPTrace算法的完整执行流程
数据处理、模型学习、合成生成、评估的全过程