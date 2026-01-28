"""
主程序文件 - LDPTrace轨迹隐私保护系统
负责数据集加载、轨迹转换、LDP参数更新、合成轨迹生成和各种实验评估

实验用！
"""

from typing import List, Tuple, Dict

import numpy as np

import trajectory
import ldp
from grid import GridMap, Grid
import map_func
import utils
import experiment
from experiment import GridQuery
from parse import args
import dataset
import pickle
import random
import lzma

from logger.logger import ConfigParser
import multiprocessing

# 设置随机种子保证实验可重现
np.random.seed(2022)
random.seed(2022)
CORES = multiprocessing.cpu_count() // 2

# 配置日志记录器
config = ConfigParser(name='LDPTrace', save_dir='./')
logger = config.get_logger(config.exper_name)

logger.info(f'Parameters: {args}')


# ======================= CONVERTING FUNCTIONS ======================= #

"""
轨迹转换函数模块
负责在原始GPS轨迹和网格轨迹之间进行转换
"""


def convert_raw_to_grid(raw_trajectories: List[List[Tuple[float, float]]],
                        interp=True):
    """
    将原始GPS轨迹转换为网格轨迹

    Args:
        raw_trajectories: 原始GPS轨迹列表，每个轨迹是坐标点对列表
        interp: 是否进行轨迹插值处理

    Returns:
        List[List[Grid]]: 网格轨迹列表，每个轨迹是Grid对象列表
    """
    grid_db = [trajectory.trajectory_point2grid(t, grid_map, interp)
               for t in raw_trajectories]
    return grid_db


def convert_grid_to_raw(grid_db: List[List[Grid]]):
    """
    将网格轨迹转换为原始GPS轨迹

    Args:
        grid_db: 网格轨迹列表，每个轨迹是Grid对象列表

    Returns:
        List[List[Tuple[float, float]]]: 原始GPS轨迹列表，每个轨迹是坐标点对列表
    """
    raw_trajectories = [trajectory.trajectory_grid2points(g_t) for g_t in grid_db]

    return raw_trajectories


# =============================== END ================================ #


# ======================= LDP UPDATE FUNCTIONS ======================= #

"""
LDP参数更新函数模块
使用局部差分隐私技术从原始轨迹中学习马尔可夫转移概率和轨迹长度分布
"""


def estimate_max_length(grid_db: List[List[Grid]], epsilon):
    """
    使用LDP技术估计轨迹最大长度（90%分位数）

    通过OUE机制收集轨迹长度分布，并计算指定分位数作为最大长度阈值

    Args:
        grid_db: 网格轨迹数据库
        epsilon: 隐私预算

    Returns:
        Tuple[ldp.OUEServer, int]: LDP服务器对象和估计的最大长度
    """
    ldp_server = ldp.OUEServer(epsilon, grid_map.size, lambda x: x - 1)
    ldp_client = ldp.OUEClient(epsilon, grid_map.size, lambda x: x - 1)

    for t in grid_db:
        if len(t) > grid_map.size:
            binary_vec = ldp_client.privatise(grid_map.size)
        else:
            binary_vec = ldp_client.privatise(len(t))
        ldp_server.aggregate(binary_vec)

    ldp_server.adjust()
    sum_count = np.sum(ldp_server.adjusted_data)
    count = 0
    quantile = len(ldp_server.adjusted_data)
    for i in range(len(ldp_server.adjusted_data)):
        count += ldp_server.adjusted_data[i]
        if count >= args.max_len * sum_count:
            quantile = i + 1
            break

    return ldp_server, quantile


def update_markov_prob(grid_db: List[List[Grid]], epsilon, max_len=36):
    """
    使用LDP技术更新马尔可夫转移概率矩阵

    通过OUE机制收集轨迹中的相邻网格对、起点和终点信息，
    用于构建隐私保护的马尔可夫转移矩阵

    Args:
        grid_db: 网格轨迹数据库
        epsilon: 总隐私预算
        max_len: 轨迹最大长度限制

    Returns:
        Tuple[ldp.OUEServer, ldp.OUEServer, ldp.OUEServer]:
            马尔可夫转移服务器、起点服务器、终点服务器
    """
    # 初始化LDP服务器和客户端用于收集马尔可夫转移信息
    ldp_server = ldp.OUEServer(epsilon / max_len, grid_map.size * 8,
                               lambda x: x)
    ldp_client = ldp.OUEClient(epsilon / max_len, grid_map.size * 8,
                               lambda x: x)

    # 初始化起点和终点LDP服务器
    start_server = ldp.OUEServer(epsilon / max_len, grid_map.size,
                                 lambda x: map_func.grid_index_map_func(x, grid_map))
    start_client = ldp.OUEClient(epsilon / max_len, grid_map.size,
                                 lambda x: map_func.grid_index_map_func(x, grid_map))
    end_server = ldp.OUEServer(epsilon / max_len, grid_map.size,
                               lambda x: map_func.grid_index_map_func(x, grid_map))
    end_client = ldp.OUEClient(epsilon / max_len, grid_map.size,
                               lambda x: map_func.grid_index_map_func(x, grid_map))

    # 遍历所有轨迹，收集LDP统计信息
    for t in grid_db:
        length = min(len(t), max_len)

        # 处理轨迹起点
        start = t[0]
        binary_vec = start_client.privatise(start)
        start_server.aggregate(binary_vec)

        # 处理轨迹中的相邻网格对转移
        for i in range(length - 1):
            curr_grid = t[i]
            next_grid = t[i + 1]
            if grid_map.is_adjacent_grids(curr_grid, next_grid):
                # 计算相邻网格对的映射ID并进行隐私化
                map_id = map_func.adjacent_pair_grid_map_func((curr_grid, next_grid), grid_map)
                binary_vec = ldp_client.privatise(map_id)
                ldp_server.aggregate(binary_vec)
            else:
                logger.info('Trajectory has non-adjacent moves, use non-adjacent map function!')

        # 处理轨迹终点
        end = t[length - 1]
        binary_vec = end_client.privatise(end)
        end_server.aggregate(binary_vec)

    # 调整LDP统计结果以去除噪声影响
    ldp_server.adjust()
    start_server.adjust()
    end_server.adjust()
    return ldp_server, start_server, end_server


# =============================== END ================================ #


# ======================== AGGREGATE FUNCTIONS ======================= #

"""
聚合函数模块
负责将LDP收集到的统计信息转换为概率分布和转移矩阵
"""


def generate_markov_matrix(markov_vec: np.ndarray, start_vec, end_vec):
    """
    将提取的马尔可夫计数转换为概率矩阵

    构建完整的马尔可夫转移概率矩阵，包括虚拟起点和终点状态

    Args:
        markov_vec: 马尔可夫转移计数向量 [1 x 8n^2]，n为网格边长
        start_vec: 起点分布向量 [1 x n^2]
        end_vec: 终点分布向量 [1 x n^2]

    Returns:
        np.ndarray: 马尔可夫概率矩阵 [n^2+1 x n^2+1]，
                   第n^2+1行：起点->其他状态的转移概率
                   第n^2+1列：其他状态->终点的转移概率
    """
    n = grid_map.size + 1  # 包含虚拟起点和终点
    markov_mat = np.zeros((n, n), dtype=float)

    # 填充马尔可夫转移矩阵的主体部分（网格间的转移）
    for k in range(8 * grid_map.size):
        if markov_vec[k] <= 0:
            continue

        # 将索引k转换为矩阵中的位置(i, j)
        g1, g2 = map_func.adjacent_pair_grid_inv_func(k, grid_map)

        # 检查g2是否越界
        if g2 is None:
            continue

        i = map_func.grid_index_map_func(g1, grid_map)
        j = map_func.grid_index_map_func(g2, grid_map)

        markov_mat[i][j] = markov_vec[k]

    # 清理负值
    for i in range(len(start_vec)):
        if start_vec[i] < 0:
            start_vec[i] = 0
        if end_vec[i] < 0:
            end_vec[i] = 0

    # 设置起点->其他状态的转移概率（第n^2+1行）
    markov_mat[-1, :-1] = start_vec
    # 设置其他状态->终点的转移概率（第n^2+1列）
    markov_mat[:-1, -1] = end_vec

    # 按行归一化概率（每行和为1）
    markov_mat = markov_mat / (markov_mat.sum(axis=1).reshape((-1, 1)) + 1e-8)
    return markov_mat


# =============================== END ================================ #


# ======================== SAMPLING FUNCTIONS ======================== #

"""
采样函数模块
负责从学习到的概率分布中采样生成合成轨迹
"""


def sample_start_point(markov_mat: np.ndarray):
    """
    根据马尔可夫矩阵采样轨迹起点

    从虚拟起点状态（第n^2+1行）到其他网格的转移概率中采样

    Args:
        markov_mat: 马尔可夫转移概率矩阵

    Returns:
        Grid: 采样得到的起点网格
    """
    prob = markov_mat[-1]

    sample_id = np.random.choice(np.arange(grid_map.size), p=prob[:-1])

    return map_func.grid_index_inv_func(sample_id, grid_map)


def sample_length(length_dis: np.ndarray):
    """
    根据长度分布采样轨迹长度

    Args:
        length_dis: 轨迹长度分布数组

    Returns:
        int: 采样得到的轨迹长度（从1开始）
    """
    prob = length_dis / np.sum(length_dis)

    length = np.random.choice(np.arange(len(length_dis)), p=prob)

    return length + 1


def sample_markov_next(one_level_mat: np.ndarray,
                       prev_grid: Grid,
                       length: int) -> Grid:
    """
    基于马尔可夫概率采样下一个网格位置

    考虑当前网格的所有邻接网格以及虚拟终点，根据转移概率进行采样

    Args:
        one_level_mat: 一阶马尔可夫转移矩阵
        prev_grid: 前一个网格位置
        length: 当前轨迹长度（用于调整终点概率）

    Returns:
        Grid: 采样得到的下一个网格（可能是虚拟终点）
    """
    # 获取当前网格的所有邻接网格候选者
    candidates = grid_map.get_adjacent(prev_grid)

    candidate_probabilities = np.zeros(len(candidates) + 1, dtype=float)

    # 计算每个邻接网格的转移概率
    for k, (i, j) in enumerate(candidates):
        # 使用一阶马尔可夫矩阵计算转移概率P(Candidate|T[0 ~ k-1])
        row = map_func.grid_index_map_func(prev_grid, grid_map)
        col = map_func.grid_index_map_func(grid_map.map[i][j], grid_map)
        prob1 = one_level_mat[row][col]

        if np.isnan(prob1):
            candidate_probabilities[k] = 0
        else:
            candidate_probabilities[k] = prob1

    # 计算虚拟终点的转移概率，并根据轨迹长度进行调整
    row = map_func.grid_index_map_func(prev_grid, grid_map)
    col = -1
    prob1 = one_level_mat[row][col]

    # 根据轨迹长度动态调整终点概率
    prob1 *= min(1.0, 0.3 + (length - 1) * 0.2)

    candidate_probabilities[-1] = prob1

    # 处理概率和为0的情况
    if candidate_probabilities.sum() < 0.00001:
        return prev_grid

    # 归一化概率
    candidate_probabilities = candidate_probabilities / candidate_probabilities.sum()

    # 按概率分布采样
    sample_id = np.random.choice(np.arange(len(candidate_probabilities)), p=candidate_probabilities)

    # 如果采样到虚拟终点，返回前一个网格表示轨迹结束
    if sample_id == len(candidate_probabilities) - 1:
        return prev_grid

    # 返回采样到的邻接网格
    i, j = candidates[sample_id]
    return grid_map.map[i][j]


# =============================== END ================================ #


def generate_synthetic_database(length_dis: np.ndarray,
                                markov_mat: np.ndarray,
                                size: int):
    """
    生成合成轨迹数据库

    使用学习到的长度分布和马尔可夫转移矩阵，通过采样生成隐私保护的合成轨迹

    Args:
        length_dis: 轨迹长度分布数组
        markov_mat: 马尔可夫转移概率矩阵
        size: 合成数据库大小（轨迹数量）

    Returns:
        List[List[Grid]]: 合成网格轨迹列表
    """

    # 清理长度分布中的负值
    for i in range(len(length_dis)):
        if length_dis[i] < 0:
            length_dis[i] = 0

    synthetic_db = list()

    # 生成指定数量的合成轨迹
    for i in range(size):
        # 采样轨迹起点
        start_grid = sample_start_point(markov_mat)

        # 采样轨迹长度
        length = sample_length(length_dis)
        syn_trajectory = [start_grid]

        # 逐点生成轨迹
        for j in range(1, length):
            prev_grid = syn_trajectory[j - 1]
            # 基于马尔可夫概率采样下一个网格
            next_grid = sample_markov_next(markov_mat,
                                           prev_grid, len(syn_trajectory))
            # 检测虚拟终点（如果返回与前一个网格相同，则表示轨迹结束）
            if next_grid.equal(prev_grid):
                break

            syn_trajectory.append(next_grid)
        synthetic_db.append(syn_trajectory)

    return synthetic_db


def get_start_end_dist(grid_db: List[List[Grid]]):
    """
    计算轨迹的起点-终点对分布

    Args:
        grid_db: 网格轨迹数据库

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]:
            起点-终点对分布、起点分布、终点分布
    """
    dist = np.zeros(grid_map.size * grid_map.size)
    start_dist = np.zeros(grid_map.size)
    end_dist = np.zeros(grid_map.size)

    for g_t in grid_db:
        start = g_t[0]
        end = g_t[-1]
        index = map_func.pair_grid_index_map_func((start, end), grid_map)
        dist[index] += 1
        start_index = map_func.grid_index_map_func(start, grid_map)
        start_dist[start_index] += 1
        end_index = map_func.grid_index_map_func(end, grid_map)
        end_dist[end_index] += 1

    return dist, start_dist, end_dist


def get_real_density(grid_db: List[List[Grid]]):
    """
    计算轨迹数据库的真实密度分布（各网格的访问频次）

    Args:
        grid_db: 网格轨迹数据库

    Returns:
        np.ndarray: 各网格的访问计数
    """
    real_dens = np.zeros(grid_map.size)

    for t in grid_db:
        for g in t:
            index = map_func.grid_index_map_func(g, grid_map)
            real_dens[index] += 1

    return real_dens


# ============================ 主程序逻辑 =========================== #

"""
主程序执行流程：
1. 加载和预处理数据集
2. 将原始轨迹转换为网格轨迹
3. 使用LDP学习轨迹统计信息
4. 生成合成轨迹
5. 进行各种隐私保护效果评估实验
"""

# 数据集加载和预处理
logger.info(f'Reading {args.dataset} dataset...')
if args.dataset == 'oldenburg':
    db = dataset.read_brinkhoff(args.dataset)
elif args.dataset == 'porto':
    with lzma.open('../data/porto.xz', 'rb') as f:
        db = pickle.load(f)
elif args.dataset == 'campus':
    with lzma.open('../data/campus.xz', 'rb') as f:
        db = pickle.load(f)
else:
    logger.info(f'Invalid dataset: {args.dataset}')
    db = None
    exit()

# 随机打乱数据集保证实验公平性
random.shuffle(db)

# 计算数据集统计信息
stats = dataset.dataset_stats(db, f'../data/{args.dataset}_stats.json')

# 创建网格地图
grid_map = GridMap(args.grid_num,
                   stats['min_x'],
                   stats['min_y'],
                   stats['max_x'],
                   stats['max_y'])

# 将原始GPS轨迹转换为网格轨迹
logger.info('Convert raw trajectories to grids...')
grid_trajectories = convert_raw_to_grid(db)

# 轨迹合成流程
if args.re_syn:
    # 使用LDP估计轨迹最大长度
    length_server, quantile = estimate_max_length(grid_trajectories, args.epsilon / 10)
    logger.info(f'Quantile: {quantile}')

    # 使用LDP更新马尔可夫转移概率
    logger.info('Updating Markov prob...')
    markov_servers = update_markov_prob(grid_trajectories, 9 * args.epsilon / 10, max_len=quantile)

    # 聚合LDP统计信息生成马尔可夫矩阵
    logger.info('Aggregating...')

    one_level_mat = generate_markov_matrix(markov_servers[0].adjusted_data,
                                           markov_servers[1].adjusted_data,
                                           markov_servers[2].adjusted_data)

    # 生成合成轨迹
    logger.info('Synthesizing...')
    synthetic_database = generate_synthetic_database(length_server.adjusted_data,
                                                     one_level_mat,
                                                     len(db))

    synthetic_trajectories = convert_grid_to_raw(synthetic_database)

    # 保存合成轨迹到文件
    with open(f'../data/{args.dataset}/syn_{args.dataset}_eps_{args.epsilon}_max_{args.max_len}_grid_{args.grid_num}.pkl', 'wb') as f:
        pickle.dump(synthetic_trajectories, f)

    synthetic_grid_trajectories = synthetic_database

else:
    # 尝试读取已保存的合成轨迹
    try:
        logger.info('Reading saved synthetic database...')
        with open(f'../data/{args.dataset}/syn_{args.dataset}_eps_{args.epsilon}_max_{args.max_len}_grid_{args.grid_num}.pkl',
                  'rb') as f:
            synthetic_trajectories = pickle.load(f)
        synthetic_grid_trajectories = convert_raw_to_grid(synthetic_trajectories)
    except FileNotFoundError:
        logger.info('Synthesized file not found! Use --re_syn')
        exit()

# 保存原始数据引用
orig_trajectories = db
orig_grid_trajectories = grid_trajectories

# ============================ 实验评估 =========================== #

"""
执行各种隐私保护效果评估实验：
1. 密度分布误差 - 评估空间分布相似性
2. 点查询平均相对误差 - 评估查询准确性
3. Kendall-tau相关性 - 评估位置覆盖相似性
4. 行程分布误差 - 评估起点-终点对分布相似性
5. 直径误差 - 评估轨迹空间跨度相似性
6. 长度误差 - 评估轨迹长度分布相似性
7. 模式挖掘误差 - 评估轨迹模式相似性
"""

# 重新设置随机种子保证实验可重现
np.random.seed(2022)
random.seed(2022)

# 密度分布误差实验
logger.info('Experiment: Density Error...')
orig_density = get_real_density(orig_grid_trajectories)
syn_density = get_real_density(synthetic_grid_trajectories)
orig_density /= np.sum(orig_density)  # 归一化
syn_density /= np.sum(syn_density)
density_error = utils.jensen_shannon_distance(orig_density, syn_density)
logger.info(f'Density Error: {density_error}')

# 点查询平均相对误差实验
logger.info('Experiment: Query AvRE...')

queries = [GridQuery(grid_map, round(args.grid_num / 3)) for _ in range(args.query_num)]

query_error = experiment.calculate_point_query(orig_grid_trajectories,
                                               synthetic_grid_trajectories,
                                               queries)
logger.info(f'Point Query AvRE: {query_error}')

# 位置覆盖Kendall-tau相关性实验
logger.info('Experiment: Kendall-tau...')
kendall_tau = experiment.calculate_coverage_kendall_tau(orig_grid_trajectories,
                                                        synthetic_grid_trajectories,
                                                        grid_map)
logger.info(f'Kendall_tau:{kendall_tau}')

# 行程分布误差实验
logger.info('Experiment: Trip error...')
orig_trip_dist, _, _ = get_start_end_dist(orig_grid_trajectories)
syn_trip_dist, _, _ = get_start_end_dist(synthetic_grid_trajectories)

orig_trip_dist = np.asarray(orig_trip_dist) / np.sum(orig_trip_dist)
syn_trip_dist = np.asarray(syn_trip_dist) / np.sum(syn_trip_dist)
trip_error = utils.jensen_shannon_distance(orig_trip_dist, syn_trip_dist)
logger.info(f'Trip error: {trip_error}')

# 直径误差实验（轨迹空间跨度）
logger.info('Experiment: Diameter error...')
diameter_error = experiment.calculate_diameter_error(orig_trajectories, synthetic_trajectories,
                                                     multi=args.multiprocessing)
logger.info(f'Diameter error: {diameter_error}')

# 长度误差实验
logger.info('Experiment: Length error...')
length_error = experiment.calculate_length_error(orig_trajectories, synthetic_trajectories)
logger.info(f'Length error: {length_error}')

# 模式挖掘误差实验
logger.info('Experiment: Pattern mining errors...')
orig_pattern = experiment.mine_patterns(orig_grid_trajectories)
syn_pattern = experiment.mine_patterns(synthetic_grid_trajectories)

pattern_f1_error = experiment.calculate_pattern_f1_error(orig_pattern, syn_pattern)
pattern_support_error = experiment.calculate_pattern_support(orig_pattern, syn_pattern)

logger.info(f'Pattern F1 error: {pattern_f1_error}')
logger.info(f'Pattern support error: {pattern_support_error}')

