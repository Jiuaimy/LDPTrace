"""
隐私攻击模块

该模块实现了对LDP轨迹生成算法的隐私攻击实验，包括：
- 重识别攻击：通过嗅探特定区域来识别用户身份
- 异常检测攻击：通过检测统计异常来识别真实轨迹

这些攻击实验用于评估合成轨迹的隐私保护强度。

"""

from grid import Grid, GridMap
from typing import List, Tuple
import numpy as np
from utils import dtw_distance
import trajectory
from scipy.spatial.kdtree import KDTree
from parse import args


def get_sniffed_traj(syn_db: List[List[Grid]], sniffed_region: List[Grid]):
    """
    获取经过嗅探区域的轨迹索引

    找出所有包含指定嗅探区域中所有网格的轨迹

    Args:
        syn_db: 网格轨迹数据库
        sniffed_region: 嗅探区域的网格列表

    Returns:
        List[int]: 经过嗅探区域的轨迹索引列表
    """
    sniffed_traj = []
    for i in range(len(syn_db)):
        # 检查嗅探区域是否是轨迹的子集
        if set(sniffed_region).issubset(set(syn_db[i])):
            sniffed_traj.append(i)

    return sniffed_traj


def get_sniffed_points(trj: List[Tuple[float, float]], sniffed_region: List[Grid]):
    """
    获取轨迹在嗅探区域内的GPS点

    Args:
        trj: GPS轨迹
        sniffed_region: 嗅探区域的网格列表

    Returns:
        List[Tuple[float, float]]: 在嗅探区域内的GPS点列表
    """
    sniffed_points = []
    for point in trj:
        for g in sniffed_region:
            if g.in_cell(point):
                sniffed_points.append(point)
                break

    return sniffed_points


def re_identification_attack(orig_grid_db: List[List[Grid]], syn_grid_db: List[List[Grid]],
                             orig_db: List[List[Tuple[float, float]]],
                             syn_db: List[List[Tuple[float, float]]],
                             grid_map: GridMap):
    """
    执行重识别攻击实验

    通过嗅探特定区域的轨迹片段，使用DTW距离进行相似性匹配，
    评估攻击者是否能将合成轨迹与原始轨迹关联起来

    Args:
        orig_grid_db: 原始网格轨迹数据库
        syn_grid_db: 合成网格轨迹数据库
        orig_db: 原始GPS轨迹数据库
        syn_db: 合成GPS轨迹数据库
        grid_map: 网格地图对象
    """
    # 定义不同数据集的嗅探区域
    # 默认嗅探区域（Oldenburg数据集）
    sniffed_region = [grid_map.map[3][1],
                      grid_map.map[2][1],
                      grid_map.map[1][1],
                      grid_map.map[1][0]]

    # Porto数据集的特殊嗅探区域
    if args.dataset == 'taxi':
        sniffed_region = [grid_map.map[4][3],
                          grid_map.map[4][2],
                          grid_map.map[4][1]]

    # 找出经过嗅探区域的轨迹
    sniffed_syn_id = get_sniffed_traj(syn_grid_db, sniffed_region)
    sniffed_orig_id = get_sniffed_traj(orig_grid_db, sniffed_region)

    print(f'Orig: {len(sniffed_orig_id)}, Syn: {len(sniffed_syn_id)}')

    if not len(sniffed_orig_id):
        return

    # 计算嗅探区域内轨迹片段间的DTW距离矩阵
    distance_matrix = np.zeros((len(sniffed_syn_id), len(sniffed_orig_id)))
    for i in range(len(sniffed_syn_id)):
        sniffed_syn_points = get_sniffed_points(syn_db[sniffed_syn_id[i]], sniffed_region)
        for j in range(len(sniffed_orig_id)):
            sniffed_orig_points = get_sniffed_points(orig_db[sniffed_orig_id[j]], sniffed_region)
            distance_matrix[i][j] = dtw_distance(sniffed_syn_points, sniffed_orig_points)

    # 攻击参数设置
    thetas = [100000, 120000, 150000, 200000, 250000]  # DTW距离阈值
    Ks = [2, 4, 6, 8, 10, 12, 14]  # K近邻参数

    # 对每个距离阈值theta进行攻击评估
    for theta in thetas:
        count = np.zeros_like(Ks)
        for j in range(len(sniffed_orig_id)):
            # 对每个原始轨迹，计算其与所有合成轨迹的距离并排序
            dist = sorted(distance_matrix[:, j])

            # 检查是否能在K近邻内找到匹配
            for i, K in enumerate(Ks):
                if dist[0] > theta:  # 最近距离都大于阈值，无法匹配
                    count += 1  # 计数为成功防御（未被识别）
                    break
                if dist[K - 1] < theta:  # K近邻内有匹配
                    count[i] += 1

        print(f'Theta: {theta}')
        # 输出在不同K值下的防御成功率
        print(count / len(sniffed_orig_id))


def outlier_attack(orig_db: List[List[Tuple[float, float]]], syn_db: List[List[Tuple[float, float]]],
                   out_type='length'):
    """
    执行异常检测攻击实验

    通过检测合成数据中的统计异常点，并在原始数据中寻找相似轨迹来进行关联攻击

    Args:
        orig_db: 原始GPS轨迹数据库
        syn_db: 合成GPS轨迹数据库
        out_type: 异常检测类型 ('length': 长度异常, 'start': 起点异常)
    """
    betas = [10, 20, 30, 40, 50, 80, 100, 150]  # 距离阈值参数

    if out_type == 'length':
        # 基于轨迹长度进行异常检测
        lengths = np.array([trajectory.get_travel_distance(t) for t in syn_db]).reshape(-1, 1)
        length_tree = KDTree(lengths)

        # 计算每条轨迹到其第20近邻的距离
        dist, _ = length_tree.query(lengths, k=20)
        # index_dist: (轨迹索引, 到第20近邻的距离)
        index_dist = [(i, dist[i, -1]) for i in range(len(dist))]

        # 选择距离最大的200条轨迹作为异常点
        index_dist = sorted(index_dist, key=lambda x: x[1], reverse=True)
        outliers = index_dist[:200]

        # 在原始数据中构建长度KD树
        orig_lengths = np.array([trajectory.get_travel_distance(t) for t in orig_db]).reshape(-1, 1)
        orig_length_tree = KDTree(orig_lengths)

        # 提取异常轨迹的长度特征
        outlier_lengths = lengths[[outlier for outlier, _ in outliers]]
        # 在原始数据中搜索最相似的轨迹
        outlier_dist, _ = orig_length_tree.query(outlier_lengths, k=20)

    elif out_type == 'start':
        # 基于轨迹起点进行异常检测
        starts = np.array([list(t[0]) for t in syn_db]).reshape(-1, 2)  # 提取起点坐标
        start_tree = KDTree(starts)

        dist, _ = start_tree.query(starts, k=20)
        index_dist = [(i, dist[i, -1]) for i in range(len(dist))]

        # 选择起点最孤立的轨迹作为异常点
        index_dist = sorted(index_dist, key=lambda x: x[1], reverse=True)
        outliers = index_dist[:200]

        # 在原始数据中构建起点KD树
        orig_starts = np.array([list(t[0]) for t in orig_db]).reshape(-1, 2)
        orig_start_tree = KDTree(orig_starts)

        outlier_starts = starts[[outlier for outlier, _ in outliers]]
        outlier_dist, _ = orig_start_tree.query(outlier_starts, k=20)

    # K近邻参数设置
    Ks = [2, 4, 6, 8, 10, 12, 14]

    # 对每个距离阈值beta进行攻击评估
    for beta in betas:
        count = np.zeros_like(Ks)
        for i in range(len(outliers)):
            # 检查异常轨迹是否能在原始数据中找到足够相似的匹配
            for j, k in enumerate(Ks):
                if outlier_dist[i, 0] > beta:  # 最近距离都大于阈值，无法匹配
                    count += 1  # 计数为成功防御
                    break
                if outlier_dist[i, k - 1] < beta:  # 在K近邻内找到匹配
                    count[j] += 1

        print(f'Beta: {beta}')
        # 输出在不同K值下的防御成功率
        print(count / len(outliers))
