"""
工具函数模块

该模块提供了轨迹分析和隐私保护算法所需的各种数学工具函数，包括：
- 马尔可夫链概率计算
- 几何距离计算（欧几里得距离、DTW距离、点到线距离）
- 概率分布距离度量（KL散度、JS散度）

这些函数是系统核心算法的基础数学支持。

"""

import numpy as np
from typing import Tuple, List
from math import sqrt


def precompute_markov(one_level_mat: np.ndarray, max_level: int):
    """
    使用一阶马尔可夫矩阵预计算高阶马尔可夫转移概率

    通过矩阵幂运算从一阶转移矩阵计算出二阶及更高阶的马尔可夫转移矩阵。
    高阶马尔可夫链考虑了更多的历史状态，可以提高轨迹生成的准确性。

    Args:
        one_level_mat: 一阶马尔可夫转移矩阵 [n×n]
        max_level: 最大马尔可夫阶数

    Returns:
        List[np.ndarray]: 马尔可夫矩阵列表，从1阶到max_level阶

    Note:
        - 使用矩阵乘法：M_k = M_{k-1} × M_1
        - 虽然函数名为precompute，但当前实现只返回一阶矩阵的幂次
        - 可用于轨迹生成的更复杂建模
    """
    # 初始化：使用一阶矩阵作为0阶和1阶的占位符
    markov_mats = [one_level_mat, one_level_mat]

    # 通过迭代矩阵乘法计算高阶矩阵
    for i in range(2, max_level + 1):
        prev_level_mat = markov_mats[i - 1]

        # 高阶矩阵 = 上一阶矩阵 × 一阶矩阵
        markov_mats.append(np.matmul(prev_level_mat, one_level_mat))

    return markov_mats


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]):
    """
    计算两点间的欧几里得距离

    Args:
        p1, p2: 坐标点 (x, y)

    Returns:
        float: 欧几里得距离
    """
    return sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def dtw_distance(t0: List[Tuple[float, float]], t1: List[Tuple[float, float]]):
    """
    计算两条轨迹间的动态时间规整(DTW)距离

    DTW通过找到两条轨迹点序列之间的最优对齐来计算相似性，
    允许轨迹长度不同和时间扭曲。

    Args:
        t0, t1: GPS轨迹序列

    Returns:
        float: DTW距离，越小表示轨迹越相似

    Note:
        时间复杂度O(n*m)，空间复杂度O(n*m)，其中n和m是轨迹长度
    """

    n0 = len(t0)
    n1 = len(t1)

    # 初始化累积距离矩阵
    C = np.zeros((n0 + 1, n1 + 1))
    C[1:, 0] = np.inf  # 第一列初始化为无穷大
    C[0, 1:] = np.inf  # 第一行初始化为无穷大

    # 动态规划计算DTW距离
    for i in range(1, n0 + 1):
        for j in range(1, n1 + 1):
            # 当前点距离 + 前一个最优路径的距离
            cost = euclidean_distance(t0[i - 1], t1[j - 1])
            C[i, j] = cost + min(C[i, j - 1],    # 左侧
                                C[i - 1, j - 1],  # 对角线
                                C[i - 1, j])      # 上方

    dtw = C[n0, n1]
    return dtw


def point_to_line_distance(p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]):
    """
    计算点到线段的欧几里得距离

    使用点到直线的距离公式计算点p0到线段p1p2的距离

    Args:
        p0: 目标点
        p1, p2: 线段端点

    Returns:
        float: 点到线段的距离

    Note:
        使用一般式直线方程：Ax + By + C = 0
        距离公式：|Ax + By + C| / sqrt(A² + B²)
    """
    # 直线一般式系数计算
    A = p2[1] - p1[1]  # A = y2 - y1
    B = p1[0] - p2[0]  # B = x1 - x2
    C = p1[0] * (p1[1] - p2[1]) + p1[1] * (p2[0] - p1[0])  # C = x1(y1-y2) + y1(x2-x1)

    return np.abs(A * p0[0] + B * p0[1] + C) / (np.sqrt(A ** 2 + B ** 2))


def kl_divergence(prob1, prob2):
    """
    计算两个概率分布间的KL散度（Kullback-Leibler divergence）

    KL散度衡量了两个概率分布之间的差异，是非对称的距离度量

    Args:
        prob1, prob2: 概率分布数组

    Returns:
        float: KL散度值

    Note:
        KL(p||q) = Σ p_i * log(p_i / q_i)
        添加1e-8避免除零和log(0)问题
    """
    prob1 = np.asarray(prob1)
    prob2 = np.asarray(prob2)

    # KL散度计算：Σ p * log(p/q)
    kl = np.log((prob1 + 1e-8) / (prob2 + 1e-8)) * prob1

    return np.sum(kl)


def jensen_shannon_distance(prob1, prob2):
    """
    计算两个概率分布间的Jensen-Shannon散度

    JS散度是对称化的KL散度，通过计算两个分布到其平均分布的KL散度平均值得到

    Args:
        prob1, prob2: 概率分布数组

    Returns:
        float: JS散度值，范围[0, 1]，越小表示分布越相似

    Note:
        JS(p||q) = 0.5 * KL(p||m) + 0.5 * KL(q||m)
        其中m = (p + q) / 2
        用于实验评估中比较轨迹统计特征的相似性
    """
    prob1 = np.asarray(prob1)
    prob2 = np.asarray(prob2)

    # 计算平均分布
    avg_prob = (prob1 + prob2) / 2

    # JS散度 = 0.5 * KL(p||m) + 0.5 * KL(q||m)
    return 0.5 * kl_divergence(prob1, avg_prob) + 0.5 * kl_divergence(prob2, avg_prob)




