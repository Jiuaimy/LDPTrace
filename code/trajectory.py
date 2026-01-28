"""
轨迹处理模块

该模块提供了轨迹数据的核心处理功能，包括：
- GPS轨迹与网格轨迹之间的转换
- 轨迹几何特征计算（直径、长度）
- 轨迹统计分析（通过检测、马尔可夫转移）

这些函数是轨迹隐私保护系统的核心组件。

"""

from typing import List, Tuple
from grid import GridMap, Grid
import grid
import utils
import map_func
import numpy as np


def trajectory_point2grid(t: List[Tuple[float, float]], g: GridMap, interp=True):
    """
    将GPS轨迹转换为网格轨迹

    将连续的GPS坐标点序列映射到离散的网格序列，支持轨迹插值以处理非相邻移动

    Args:
        t: GPS轨迹，每个元素是(x, y)坐标元组
        g: 网格地图对象
        interp: 是否进行轨迹插值，如果相邻网格不连续则自动插入中间网格

    Returns:
        List[Grid]: 网格轨迹，每个元素是Grid对象

    Note:
        - 首先将每个GPS点映射到其所在的网格
        - 去除连续的重复网格
        - 如果启用插值，对非相邻网格对使用最短路径填充
    """
    grid_map = g.map
    grid_t = list()

    # 第一步：将每个GPS点映射到其所在的网格
    for p in range(len(t)):
        point = t[p]
        found = False
        # 遍历所有网格查找包含当前点的网格
        for i in range(len(grid_map)):
            for j in range(len(grid_map[i])):
                if grid_map[i][j].in_cell(point):
                    grid_t.append(grid_map[i][j])
                    found = True
                    break
            if found:
                break

    # 第二步：去除连续的重复网格（轨迹在同一网格内移动）
    grid_t_new = [grid_t[0]]
    for i in range(1, len(grid_t)):
        if not grid_t[i].index == grid_t_new[-1].index:
            grid_t_new.append(grid_t[i])

    # 第三步：轨迹插值（可选）
    if interp:
        grid_t_final = list()
        for i in range(len(grid_t_new)-1):
            current_grid = grid_t_new[i]
            next_grid = grid_t_new[i+1]

            # 如果相邻网格直接相连，无需插值
            if grid.is_adjacent_grids(current_grid, next_grid):
                grid_t_final.append(current_grid)
            else:
                # 使用最短路径填充非相邻网格间的空白
                # 注意：find_shortest_path不包含终点
                grid_t_final.extend(g.find_shortest_path(current_grid, next_grid))

        # 添加最后一个网格
        grid_t_final.append(grid_t_new[-1])
        return grid_t_final

    return grid_t_new


def trajectory_grid2points(g_t: List[Grid]):
    """
    将网格轨迹转换为GPS轨迹

    在每个网格内随机采样一个GPS点来重建连续轨迹

    Args:
        g_t: 网格轨迹

    Returns:
        List[Tuple[float, float]]: GPS轨迹
    """
    return [g.sample_point() for g in g_t]


def pass_through(t: List[Grid], g: Grid):
    """
    检查轨迹是否经过指定网格

    Args:
        t: 网格轨迹
        g: 待检查的网格

    Returns:
        bool: 轨迹是否包含该网格
    """
    for t_g in t:
        if t_g.index == g.index:
            return True

    return False


def get_diameter(t: List[Tuple[float, float]]):
    """
    计算轨迹的直径（最大点间距离）

    Args:
        t: GPS轨迹

    Returns:
        float: 轨迹直径
    """
    max_d = 0
    for i in range(len(t)):
        for j in range(i+1, len(t)):
            max_d = max(max_d, utils.euclidean_distance(t[i], t[j]))

    return max_d


def get_travel_distance(t: List[Tuple[float, float]]):
    """
    计算轨迹的总行程距离

    Args:
        t: GPS轨迹

    Returns:
        float: 轨迹总长度
    """
    dist = 0
    for i in range(len(t) - 1):
        curr_p = t[i]
        next_p = t[i+1]
        dist += utils.euclidean_distance(curr_p, next_p)

    return dist


def get_real_markov(grid_db: List[List[Grid]], grid_map: GridMap):
    """
    从网格轨迹数据库中提取真实的马尔可夫转移统计

    统计所有相邻网格对之间的转移频次，用于分析真实的轨迹模式

    Args:
        grid_db: 网格轨迹数据库
        grid_map: 网格地图对象

    Returns:
        np.ndarray: 马尔可夫转移向量，长度为grid_map.size * 8
                   每个元素表示特定相邻网格对的转移次数

    Note:
        这个函数用于对比分析，与LDP学习到的隐私保护转移概率相对应
    """
    markov_vec = np.zeros(grid_map.size * 8)

    # 遍历所有轨迹，统计相邻网格对的转移
    for t in grid_db:
        for i in range(len(t) - 1):
            curr_grid = t[i]
            next_grid = t[i + 1]

            # 将相邻网格对映射为索引并计数
            map_id = map_func.adjacent_pair_grid_map_func((curr_grid, next_grid), grid_map)
            markov_vec[map_id] += 1

    return markov_vec


