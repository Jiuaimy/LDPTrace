"""
网格映射函数模块

该模块提供了网格对象与索引之间的映射转换函数，用于：
- 将网格坐标转换为一维索引
- 将网格对转换为索引（用于马尔可夫转移矩阵）
- 将相邻网格对转换为紧凑索引（用于LDP编码）
- 相应的逆映射函数

这些映射函数是LDP轨迹生成算法的核心组件。

"""

from typing import Tuple
from grid import GridMap, Grid


# =========================== MAP FUNCTIONS ========================== #
def grid_index_map_func(g: Grid, grid_map: GridMap):
    """
    将单个网格映射为索引

    将二维网格坐标(i,j)转换为一维索引，采用行优先顺序

    Args:
        g: 待映射的网格对象
        grid_map: 网格地图对象（用于获取列数）

    Returns:
        int: 网格的一维索引，计算公式：i * 列数 + j

    Example:
        对于4x4网格，网格(1,2)的索引为1*4+2=6
    """
    i, j = g.index
    return i * len(grid_map.map[0]) + j


def pair_grid_index_map_func(grid_pair: Tuple[Grid, Grid], grid_map: GridMap):
    """
    将网格对映射为索引

    将两个网格的组合映射为单一索引，用于起点-终点对的编码

    Args:
        grid_pair: 网格对(g1, g2)
        grid_map: 网格地图对象

    Returns:
        int: 网格对的索引，计算公式：index1 * N + index2
             其中N为网格总数，形成了N×N的矩阵映射

    Note:
        用于编码轨迹的起点-终点分布
    """
    g1, g2 = grid_pair
    index1 = grid_index_map_func(g1, grid_map)
    index2 = grid_index_map_func(g2, grid_map)

    return index1 * grid_map.size + index2


def adjacent_pair_grid_map_func(grid_pair: Tuple[Grid, Grid], grid_map: GridMap):
    """
    将相邻网格对映射为紧凑索引

    将相邻的网格对编码为高效的索引，用于LDP中的马尔可夫转移学习

    相邻方向编码：
    |0|1|2|  表示：西北、北、东北
    |3|-|4|  表示：西、中央、东
    |5|6|7|  表示：西南、南、东南

    Args:
        grid_pair: 相邻网格对(g1, g2)
        grid_map: 网格地图对象

    Returns:
        int: 相邻对的索引，计算公式：index1 * 8 + direction_index
             如果网格不相邻则返回-1

    Note:
        这种紧凑编码将N×N的转移矩阵压缩为N×8，大大提高了LDP效率
    """
    g1, g2 = grid_pair

    # 检查网格是否相邻
    if not grid_map.is_adjacent_grids(g1, g2):
        return -1

    index1 = grid_index_map_func(g1, grid_map)
    i1, j1 = g1.index
    i2, j2 = g2.index

    # 根据相对位置确定方向索引
    if j2 == j1 + 1:  # 右侧列
        index2 = i2 - i1 + 1  # 0:左上, 1:右上, 2:右下
    elif j2 == j1:    # 同列
        index2 = 3 if i2 == i1 - 1 else 4  # 3:上方, 4:下方
    else:             # 左侧列 (j2 == j1 - 1)
        index2 = i2 - i1 + 6  # 5:左上, 6:左, 7:左下

    return index1 * 8 + index2


def grid_index_inv_func(index: int, grid_map: GridMap):
    """
    grid_index_map_func的逆函数

    将一维索引转换回网格对象

    Args:
        index: 网格的一维索引
        grid_map: 网格地图对象

    Returns:
        Grid: 对应的网格对象
    """
    i = index // len(grid_map.map[0])
    j = index % len(grid_map.map[0])
    return grid_map.map[i][j]


def pair_grid_index_inv_func(index: int, grid_map: GridMap):
    """
    pair_grid_index_map_func的逆函数

    将网格对索引转换回网格对

    Args:
        index: 网格对的索引
        grid_map: 网格地图对象

    Returns:
        Tuple[Grid, Grid]: 对应的网格对
    """
    index1 = index // grid_map.size
    index2 = index % grid_map.size
    return grid_index_inv_func(index1, grid_map), grid_index_inv_func(index2, grid_map)


def adjacent_pair_grid_inv_func(index: int, grid_map: GridMap):
    """
    adjacent_pair_grid_map_func的逆函数

    将相邻网格对索引转换回网格对

    Args:
        index: 相邻网格对的索引
        grid_map: 网格地图对象

    Returns:
        Tuple[Grid, Grid or None]: 对应的网格对，如果越界则g2为None
    """
    # 分离网格索引和方向索引
    index1 = index // 8  # g1的索引
    g1 = grid_index_inv_func(index1, grid_map)
    i1, j1 = g1.index
    index2 = index % 8   # 方向索引

    # 根据方向索引计算g2的坐标
    if 0 <= index2 <= 2:      # 右侧列（东北、北、东南）
        j2 = j1 + 1
        i2 = index2 + i1 - 1  # 0->i1-1, 1->i1, 2->i1+1
    elif 3 <= index2 <= 4:    # 同列（西、东）
        j2 = j1
        i2 = i1 - 1 if index2 == 3 else i1 + 1
    else:                     # 左侧列（西南、南、西南）
        j2 = j1 - 1
        i2 = index2 + i1 - 6  # 5->i1-1, 6->i1, 7->i1+1

    # 检查坐标是否越界
    if not (0 <= i2 < len(grid_map.map) and 0 <= j2 < len(grid_map.map[0])):
        return g1, None

    g2 = grid_map.map[i2][j2]
    return g1, g2



