"""
数据集处理模块

该模块负责轨迹数据集的读取、解析和统计信息计算。
支持Brinkhoff格式的数据集和统计信息的提取。

"""

from typing import List, Tuple, Dict
import numpy as np
import json


def read_brinkhoff(dataset: str = 'brinkhoff') -> List[List[Tuple[float, float]]]:
    """
    读取Brinkhoff格式的轨迹数据集

    Brinkhoff数据集格式说明：
    - 以#开头的行是注释
    - 轨迹数据行格式：>0: x1,y1;x2,y2;...;
    - 每个轨迹包含多个GPS坐标点

    Args:
        dataset: 数据集名称（不含扩展名）

    Returns:
        轨迹数据库，每条轨迹是GPS坐标点序列的列表

    Raises:
        SystemExit: 当遇到格式错误的行时退出程序

    Note:
        - 数据文件应位于../data/目录下，扩展名为.dat
        - 使用eval()解析坐标值，可能存在安全风险（仅用于可信数据）
    """
    db = []
    file_name = f'../data/{dataset}.dat'

    with open(file_name, 'r') as f:
        row = f.readline()
        while row:
            # 跳过注释行
            if row[0] == '#':
                row = f.readline()
                continue

            # 检查轨迹数据行格式
            if not row[0] == '>':
                print(f"Unexpected row format: {row}")
                exit()

    # 解析轨迹数据：跳过'>0:'前缀和末尾的';\n'
    row = row[3:-2].split(';')  # 分割为坐标对字符串列表

    # 解析每个坐标对：字符串"1.23,4.56" -> 列表["1.23", "4.56"]
    t = [coord.split(',') for coord in row]

    # 转换为数值坐标元组：["1.23", "4.56"] -> (1.23, 4.56)
    t = [(float(x[0]), float(x[1])) for x in t]
    db.append(t)
    row = f.readline()

    return db


def dataset_stats(db: List[List[Tuple[float, float]]], db_name: str) -> Dict:
    """
    计算轨迹数据集的统计信息

    分析数据集的轨迹数量、长度分布、空间范围等基本统计特征。

    Args:
        db: 轨迹数据库，每条轨迹是GPS坐标点序列
        db_name: 统计信息保存文件名（JSON格式）

    Returns:
        数据集统计信息字典，包含：
        - num: 轨迹总数
        - min_len: 最短轨迹长度
        - max_len: 最长轨迹长度
        - mean_len: 平均轨迹长度
        - min_x, min_y: 坐标下界
        - max_x, max_y: 坐标上界

    Note:
        - 统计信息同时打印到控制台和保存为JSON文件
        - 坐标范围用于后续网格地图的创建
        - 长度统计用于理解数据集特征分布
    """
    # 计算每条轨迹的长度
    lengths = np.asarray([len(t) for t in db])

    # 提取所有轨迹的x坐标和y坐标
    xs = [[p[0] for p in t] for t in db]
    ys = [[p[1] for p in t] for t in db]

    # 计算每条轨迹的坐标范围
    min_xs = [min(x) for x in xs]
    min_ys = [min(y) for y in ys]
    max_xs = [max(x) for x in xs]
    max_ys = [max(y) for y in ys]

    # 汇总统计信息
    stats = {
        'num': len(db),                           # 轨迹总数
        'min_len': int(min(lengths)),             # 最短轨迹长度
        'max_len': int(max(lengths)),             # 最长轨迹长度
        'mean_len': float(np.mean(lengths)),      # 平均轨迹长度
        'min_x': min(min_xs),                     # 最小x坐标
        'min_y': min(min_ys),                     # 最小y坐标
        'max_x': max(max_xs),                     # 最大x坐标
        'max_y': max(max_ys)                      # 最大y坐标
    }

    # 打印统计信息
    print(stats)

    # 保存统计信息到JSON文件
    with open(db_name, 'w') as f:
        json.dump(stats, f)

    return stats
