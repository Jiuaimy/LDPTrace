"""
实验评估模块

该模块实现各种隐私保护轨迹生成算法的性能评估方法，包括：
- 点查询准确性评估
- 位置覆盖相似性评估（Kendall-tau相关系数）
- 轨迹直径分布相似性评估
- 轨迹长度分布相似性评估
- 轨迹模式挖掘相似性评估

所有评估方法都基于原始轨迹数据集和合成轨迹数据集之间的比较。

"""

import random
from typing import List, Tuple
import utils
import numpy as np
from grid import Grid, GridMap
import trajectory
import map_func
import multiprocessing

# 使用一半的CPU核心进行并行计算
CORES = multiprocessing.cpu_count() // 2


class Query:
    """
    查询基类

    定义轨迹数据库查询的通用接口，所有具体的查询类型都应继承此类
    """
    def __init__(self):
        pass

    def point_query(self, db):
        """
        执行点查询，返回查询结果

        Args:
            db: 轨迹数据库

        Returns:
            查询结果（具体类型由子类决定）
        """
        raise NotImplementedError


class GridQuery(Query):
    """
    网格区域点查询类

    查询指定网格区域内的轨迹点数量，用于评估轨迹密度查询的准确性

    Attributes:
        region: 查询区域内的所有网格列表
    """
    def __init__(self,
                 grid_map: GridMap,
                 size: int):
        """
        初始化网格查询

        Args:
            grid_map: 网格地图对象
            size: 查询区域的边长（网格数）
        """
        super().__init__()
        # 随机选择左上角网格位置
        start_i = random.randint(0, len(grid_map.map) - size)
        start_j = random.randint(0, len(grid_map.map[0]) - size)

        # 构建查询区域（size x size的网格区域）
        self.region = []
        for i in range(size):
            for j in range(size):
                self.region.append(grid_map.map[start_i + i][start_j + j])

    def point_query(self, db: List[List[Grid]]):
        """
        计算查询区域内的轨迹点总数

        Args:
            db: 网格轨迹数据库

        Returns:
            int: 区域内的轨迹点数量
        """
        count = 0
        for t in db:
            for g in t:
                if g in self.region:
                    count += 1
        return count


class Pattern:
    """
    轨迹模式类

    表示轨迹中的连续网格序列模式，用于模式挖掘和相似性分析

    Attributes:
        grids: 组成模式的网格序列
    """
    def __init__(self, grids: List[Grid]):
        """
        初始化轨迹模式

        Args:
            grids: 连续的网格序列
        """
        self.grids = grids

    @property
    def size(self):
        """模式的长度（网格数量）"""
        return len(self.grids)

    def __eq__(self, other):
        """
        判断两个模式是否相等

        比较网格序列的索引值是否完全相同
        """
        if other is None:
            return False
        if not type(other) == Pattern:
            return False
        if not other.size == self.size:
            return False

        for i in range(self.size):
            if not self.grids[i].index == other.grids[i].index:
                return False

        return True

    def __hash__(self):
        """
        计算模式的哈希值

        使用31作为基数计算网格序列的哈希值，用于字典键
        """
        prime = 31
        result = 1
        for g in self.grids:
            result = result * prime + g.__hash__()

        return result


def calculate_point_query(orig_db,
                          syn_db,
                          queries: List[Query],
                          sanity_bound=0.01):
    """
    计算点查询的平均相对误差（AvRE）

    通过在原始数据集和合成数据集上执行相同的查询，计算查询结果的相对误差

    Args:
        orig_db: 原始轨迹数据库
        syn_db: 合成轨迹数据库
        queries: 查询对象列表
        sanity_bound:  sanity检查边界（占总点数的比例）

    Returns:
        float: 平均相对误差，越小表示合成数据越准确
    """
    actual_ans = list()
    syn_ans = list()

    # 计算原始数据库的总点数（用于sanity检查）
    total_points = np.sum([len(t) for t in orig_db])

    # 对每个查询在两个数据集上执行
    for q in queries:
        actual_ans.append(q.point_query(orig_db))
        syn_ans.append(q.point_query(syn_db))

    actual_ans = np.asarray(actual_ans)
    syn_ans = np.asarray(syn_ans)

    # 计算相对误差：|actual-syn| / max{actual, sanity_bound * total_points}
    # 使用max避免分母为0，并提供最小误差基准
    numerator = np.abs(actual_ans - syn_ans)
    denominator = np.asarray([max(actual_ans[i], total_points * sanity_bound) for i in range(len(actual_ans))])

    error = numerator / denominator

    return np.mean(error)


def calculate_coverage_kendall_tau(orig_db: List[List[Grid]],
                                   syn_db: List[List[Grid]],
                                   grid_map: GridMap):
    """
    计算位置覆盖的Kendall-tau相关系数

    评估原始轨迹和合成轨迹在网格访问频次排名上的一致性。
    Kendall-tau系数测量两个排名之间的序数关联。

    Args:
        orig_db: 原始网格轨迹数据库
        syn_db: 合成网格轨迹数据库
        grid_map: 网格地图对象

    Returns:
        float: Kendall-tau相关系数，范围[-1, 1]，1表示完全一致
    """
    actual_counts = np.zeros(grid_map.size)  # 原始轨迹的网格访问计数
    syn_counts = np.zeros(grid_map.size)     # 合成轨迹的网格访问计数

    # 计算每个网格被轨迹访问的次数
    for i in range(len(grid_map.map)):
        for j in range(len(grid_map.map[0])):
            g = grid_map.map[i][j]
            index = map_func.grid_index_map_func(g, grid_map)
            for t in orig_db:
                actual_counts[index] += trajectory.pass_through(t, g)
            for t in syn_db:
                syn_counts[index] += trajectory.pass_through(t, g)

    # 计算Kendall-tau系数
    concordant_pairs = 0  #  concordant对数（排名一致）
    reversed_pairs = 0    # 不一致对数

    # 比较所有网格对的访问频次排名
    for i in range(grid_map.size):
        for j in range(i + 1, grid_map.size):
            # 检查原始数据中的排名关系
            orig_i_greater = actual_counts[i] > actual_counts[j]
            orig_i_less = actual_counts[i] < actual_counts[j]

            # 检查合成数据中的排名关系
            syn_i_greater = syn_counts[i] > syn_counts[j]

            if orig_i_greater:
                if syn_i_greater:
                    concordant_pairs += 1
                else:
                    reversed_pairs += 1
            elif orig_i_less:
                if not syn_i_greater:  # syn_i <= syn_j
                    concordant_pairs += 1
                else:
                    reversed_pairs += 1

    # 计算Kendall-tau系数
    denominator = grid_map.size * (grid_map.size - 1) / 2
    return (concordant_pairs - reversed_pairs) / denominator


def calculate_diameter_error(orig_db: List[List[Tuple[float, float]]],
                             syn_db: List[List[Tuple[float, float]]],
                             bucket_num=20, multi=False):
    """
    计算轨迹直径分布误差

    轨迹直径指轨迹中任意两点间最大距离，通过比较直径分布的JS散度来评估相似性

    Args:
        orig_db: 原始GPS轨迹数据库
        syn_db: 合成GPS轨迹数据库
        bucket_num: 直方图桶数量
        multi: 是否使用多进程并行计算

    Returns:
        float: Jensen-Shannon散度，越小表示分布越相似
    """
    # 计算所有轨迹的直径
    if multi:
        # 使用多进程加速计算
        pool = multiprocessing.Pool(CORES)
        orig_diameter = pool.map(trajectory.get_diameter, orig_db)
        pool.close()
        pool = multiprocessing.Pool(CORES)
        syn_diameter = pool.map(trajectory.get_diameter, syn_db)
        pool.close()
    else:
        # 串行计算
        orig_diameter = [trajectory.get_diameter(t) for t in orig_db]
        syn_diameter = [trajectory.get_diameter(t) for t in syn_db]

    # 将直径分布离散化为直方图
    bucket_size = (max(orig_diameter) - min(orig_diameter)) / bucket_num

    orig_count = np.zeros(bucket_num)
    syn_count = np.zeros(bucket_num)

    # 统计每个桶内的轨迹数量
    for i in range(bucket_num):
        start = i * bucket_size
        end = start + bucket_size

        for d in orig_diameter:
            if start <= d <= end:
                orig_count[i] += 1
        for d in syn_diameter:
            if start <= d <= end:
                syn_count[i] += 1

    # 归一化概率分布
    orig_count /= np.sum(orig_count)
    syn_count /= np.sum(syn_count)

    # 计算Jensen-Shannon散度
    return utils.jensen_shannon_distance(orig_count, syn_count)


def calculate_length_error(orig_db: List[List[Tuple[float, float]]],
                           syn_db: List[List[Tuple[float, float]]],
                           bucket_num=20):
    """
    计算轨迹长度分布误差

    轨迹长度指轨迹的总行程距离，通过比较长度分布的JS散度来评估相似性

    Args:
        orig_db: 原始GPS轨迹数据库
        syn_db: 合成GPS轨迹数据库
        bucket_num: 直方图桶数量

    Returns:
        float: Jensen-Shannon散度，越小表示分布越相似
    """
    # 计算所有轨迹的总行程距离
    orig_length = [trajectory.get_travel_distance(t) for t in orig_db]
    syn_length = [trajectory.get_travel_distance(t) for t in syn_db]

    # 将长度分布离散化为直方图
    bucket_size = (max(orig_length) - min(orig_length)) / bucket_num

    orig_count = np.zeros(bucket_num)
    syn_count = np.zeros(bucket_num)

    # 统计每个桶内的轨迹数量
    for i in range(bucket_num):
        start = i * bucket_size
        end = start + bucket_size

        for d in orig_length:
            if start <= d <= end:
                orig_count[i] += 1
        for d in syn_length:
            if start <= d <= end:
                syn_count[i] += 1

    # 归一化概率分布
    orig_count /= np.sum(orig_count)
    syn_count /= np.sum(syn_count)

    # 计算Jensen-Shannon散度
    return utils.jensen_shannon_distance(orig_count, syn_count)


def mine_patterns(db: List[List[Grid]], min_size=2, max_size=8):
    """
    从轨迹数据库中挖掘频繁出现的连续网格模式

    通过滑动窗口的方式提取所有指定长度范围内的连续子序列作为模式

    Args:
        db: 网格轨迹数据库
        min_size: 最小模式长度
        max_size: 最大模式长度

    Returns:
        Dict[Pattern, int]: 模式到出现次数的映射字典
    """
    pattern_dict = {}

    # 对每种模式长度进行挖掘
    for curr_size in range(min_size, max_size + 1):
        for t in db:
            # 使用滑动窗口提取连续子序列
            for i in range(0, len(t) - curr_size + 1):
                # 创建模式对象
                p = Pattern(t[i: i + curr_size])
                # 统计模式出现次数
                try:
                    pattern_dict[p] += 1
                except KeyError:
                    pattern_dict[p] = 1

    return pattern_dict


def calculate_pattern_f1_error(orig_pattern,
                               syn_pattern,
                               k=100):
    """
    计算模式挖掘的F1分数误差

    比较原始轨迹和合成轨迹top-k频繁模式的交集，计算F1分数

    Args:
        orig_pattern: 原始轨迹的模式字典
        syn_pattern: 合成轨迹的模式字典
        k: 考虑的top-k模式数量

    Returns:
        float: F1分数，范围[0,1]，1表示模式集合完全匹配
    """
    # 按频次降序排序模式
    sorted_orig = sorted(orig_pattern.items(), key=lambda x: x[1], reverse=True)
    sorted_syn = sorted(syn_pattern.items(), key=lambda x: x[1], reverse=True)

    # 提取top-k模式
    orig_top_k = [x[0] for x in sorted_orig][:k]
    syn_top_k = [x[0] for x in sorted_syn][:k]

    # 计算交集大小
    count = 0
    for p1 in syn_top_k:
        if p1 in orig_top_k:
            count += 1

    # 计算F1分数（这里precision=recall=count/k）
    precision = count / k
    recall = count / k

    if precision + recall == 0:
        return 0
    return 2 * precision * recall / (precision + recall)


def calculate_pattern_support(orig_pattern, syn_pattern, k=100):
    """
    计算模式支持度（频次）的平均相对误差

    对原始轨迹的top-k模式，计算其在合成轨迹中的支持度误差

    Args:
        orig_pattern: 原始轨迹的模式字典
        syn_pattern: 合成轨迹的模式字典
        k: 考虑的top-k模式数量

    Returns:
        float: 平均相对误差，越小表示支持度越相似
    """
    # 获取原始轨迹的top-k模式
    sorted_orig = sorted(orig_pattern.items(), key=lambda x: x[1], reverse=True)
    orig_top_k = [x[0] for x in sorted_orig][:k]

    error = 0
    for i in range(len(orig_top_k)):
        p: Pattern = orig_top_k[i]
        orig_support = orig_pattern[p]  # 原始支持度

        # 获取合成轨迹中的支持度
        try:
            syn_support = syn_pattern[p]
        except KeyError:
            syn_support = 0  # 模式不存在时支持度为0

        # 累加相对误差
        error += np.abs(orig_support - syn_support) / orig_support

    return error / k
