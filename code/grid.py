"""
网格地图模块

该模块定义了轨迹隐私保护中使用的网格数据结构，包括：
- Grid类：表示单个网格单元
- GridMap类：表示整个地理区域的网格划分

网格系统将连续的地理空间离散化为规则的网格，便于轨迹分析和LDP处理。

"""

from typing import Tuple, List
import random


class Grid:
    """
    网格单元类

    表示地理空间中的一个矩形网格单元，用于轨迹点的离散化表示

    Attributes:
        min_x, min_y: 网格左下角坐标
        max_x, max_y: 网格右上角坐标
        index: 网格在地图矩阵中的索引 (i, j)
    """
    def __init__(self,
                 min_x: float,
                 min_y: float,
                 step_x: float,
                 step_y: float,
                 index: Tuple[int, int]):
        """
        初始化网格单元

        Args:
            min_x, min_y: 网格左下角坐标
            step_x, step_y: 网格在x和y方向的尺寸
            index: 网格在地图矩阵中的索引 (i, j)
        """
        self.min_x = min_x
        self.min_y = min_y
        self.max_x = min_x + step_x
        self.max_y = min_y + step_y
        self.index = index

    def in_cell(self, p: Tuple[float, float]):
        """
        判断点是否在网格内

        Args:
            p: GPS坐标点 (x, y)

        Returns:
            bool: 点是否在网格边界内（包含边界）
        """
        if self.min_x <= p[0] <= self.max_x and self.min_y <= p[1] <= self.max_y:
            return True
        else:
            return False

    def sample_point(self):
        """
        在网格内随机采样一个GPS坐标点

        Returns:
            Tuple[float, float]: 随机采样点坐标
        """
        x = self.min_x + random.random() * (self.max_x - self.min_x)
        y = self.min_y + random.random() * (self.max_y - self.min_y)

        return x, y

    def equal(self, other):
        """
        判断两个网格是否相等（基于索引）

        Args:
            other: 另一个Grid对象

        Returns:
            bool: 是否为同一个网格
        """
        return self.index == other.index


class GridMap:
    """
    网格地图类

    将连续的地理空间划分为规则的n×n网格矩阵，用于轨迹数据的离散化处理

    Attributes:
        min_x, min_y, max_x, max_y: 地图边界坐标
        step_x, step_y: 每个网格在x和y方向的尺寸
        map: 二维网格矩阵，map[i][j]表示第i行第j列的网格
    """
    def __init__(self,
                 n: int,
                 min_x: float,
                 min_y: float,
                 max_x: float,
                 max_y: float):
        """
        初始化网格地图

        Args:
            n: 网格边长（每边网格数量）
            min_x, min_y: 地图左下角坐标
            max_x, max_y: 地图右上角坐标
        """
        # 轻微扩展边界以避免边界点的问题
        min_x -= 1e-6
        min_y -= 1e-6
        max_x += 1e-6
        max_y += 1e-6

        self.min_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y

        # 计算每个网格的尺寸
        step_x = (max_x - min_x) / n
        step_y = (max_y - min_y) / n
        self.step_x = step_x
        self.step_y = step_y

        # 创建n×n的网格矩阵
        self.map: List[List[Grid]] = list()
        for i in range(n):
            self.map.append(list())
            for j in range(n):
                # 创建每个网格，左下角坐标为(min_x + step_x * i, min_y + step_y * j)
                self.map[i].append(Grid(min_x + step_x * i, min_y + step_y * j, step_x, step_y, (i, j)))

    def find_shortest_path(self, start: Grid, end: Grid):
        """
        计算两个网格之间的曼哈顿最短路径

        使用网格坐标的曼哈顿距离，沿直线移动到目标网格

        Args:
            start: 起始网格
            end: 目标网格

        Returns:
            List[Grid]: 最短路径上的网格序列（不包含终点）
        """
        start_i, start_j = start.index
        end_i, end_j = end.index

        shortest_path = list()
        current_i, current_j = start_i, start_j

        while True:
            # 注意：最短路径不包含终点网格
            shortest_path.append(self.map[current_i][current_j])

            # 向x方向移动
            if end_i > current_i:
                current_i += 1
            elif end_i < current_i:
                current_i -= 1

            # 向y方向移动
            if end_j > current_j:
                current_j += 1
            elif end_j < current_j:
                current_j -= 1

            # 到达终点时停止
            if end_i == current_i and end_j == current_j:
                break

        return shortest_path

    def get_adjacent(self, g: Grid) -> List[Tuple[int, int]]:
        """
        获取网格的8个相邻网格索引

        相邻网格包括上下左右和四个对角方向的网格

        Args:
            g: 目标网格

        Returns:
            List[Tuple[int, int]]: 相邻网格的索引列表（已过滤越界网格）
        """
        i, j = g.index
        # 8个可能相邻的网格索引（包括对角线）
        adjacent_index = [(i - 1, j - 1), (i - 1, j), (i - 1, j + 1), (i, j + 1),
                          (i, j - 1), (i + 1, j + 1), (i + 1, j), (i + 1, j - 1)]
        adjacent_index_new = []

        # 过滤掉越界的网格索引
        for index in adjacent_index:
            if len(self.map) > index[0] >= 0 and len(self.map[0]) > index[1] >= 0:
                adjacent_index_new.append(index)

        return adjacent_index_new

    def is_adjacent_grids(self, g1: Grid, g2: Grid):
        """
        判断两个网格是否相邻

        Args:
            g1, g2: 待判断的网格

        Returns:
            bool: 是否相邻
        """
        return True if g2.index in self.get_adjacent(g1) else False

    def get_list_map(self):
        """
        将二维网格矩阵转换为一维列表

        Returns:
            List[Grid]: 所有网格的平面列表
        """
        list_map = []
        for li in self.map:
            list_map.extend(li)
        return list_map

    @property
    def size(self):
        """网格总数（n × n）"""
        return len(self.map) * len(self.map[0])


def is_adjacent_grids(g1: Grid, g2: Grid):
    """
    判断两个网格是否相邻（不考虑地图边界）

    仅在没有全局网格地图对象时使用此函数。
    相邻定义为8个方向上的邻接关系。

    Args:
        g1, g2: 待判断的网格对象

    Returns:
        bool: 是否相邻
    """
    i1, j1 = g1.index
    i2, j2 = g2.index

    # 东、东北、东南方向相邻
    if i2 == i1 + 1 and (j2 == j1 or j2 == j1 + 1 or j2 == j1 - 1):
        return True

    # 西、西北、西南方向相邻
    if i2 == i1 - 1 and (j2 == j1 or j2 == j1 + 1 or j2 == j1 - 1):
        return True

    # 北、南方向相邻
    if i2 == i1 and (j2 == j1 + 1 or j2 == j1 - 1):
        return True

    return False

