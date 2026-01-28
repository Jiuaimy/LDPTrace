"""
局部差分隐私(LDP)模块

该模块实现了轨迹隐私保护中使用的局部差分隐私机制，包括：
- LDPServer：LDP服务器基类
- LDPClient：LDP客户端基类
- OUEServer：最优一元编码服务器实现
- OUEClient：最优一元编码客户端实现

LDP允许在不信任服务器的情况下实现差分隐私保护。

"""

import numpy as np
import random
import math


class LDPServer:
    """
    LDP服务器基类

    定义了LDP协议服务器端的基本接口和属性，用于收集和处理客户端的隐私化数据

    Attributes:
        epsilon: 隐私预算参数
        d: 数据域大小（可能值的数量）
        map_func: 数据到索引的映射函数
        aggregated_data: 聚合的原始数据向量
        adjusted_data: 调整后的无偏估计向量
        n: 参与的用户数量
    """
    def __init__(self, epsilon, d, map_func=None):
        """
        初始化LDP服务器

        Args:
            epsilon: 隐私预算，越小隐私保护越强
            d: 数据域大小
            map_func: 数据项到索引的映射函数，默认为恒等映射
        """
        self.epsilon = epsilon
        self.d = d
        self.map_func = lambda x: x if map_func is None else map_func

        # 聚合的隐私化数据总和
        self.aggregated_data = np.zeros(self.d)
        # 调整后的无偏频率估计
        self.adjusted_data = np.zeros(self.d)

        # 参与聚合的用户数量
        self.n = 0

    def aggregate(self, data):
        """
        聚合用户的隐私化数据

        Args:
            data: 用户上传的隐私化数据向量
        """
        raise NotImplementedError('服务器端聚合方法未实现！')

    def adjust(self):
        """
        调整聚合数据以获得无偏频率估计

        通过减去噪声偏置来恢复真实的频率分布
        """
        raise NotImplementedError('服务器端调整方法未实现！')

    def initialize(self, epsilon, d, map_func=None):
        """
        重新初始化服务器状态

        Args:
            epsilon: 新的隐私预算
            d: 新的数据域大小
            map_func: 新的映射函数
        """
        self.epsilon = epsilon
        self.d = d
        self.map_func = map_func

        # 重置聚合数据
        self.aggregated_data = np.zeros(self.d)
        self.adjusted_data = np.zeros(self.d)

        # 重置用户计数
        self.n = 0


class LDPClient:
    """
    LDP客户端基类

    定义了LDP协议客户端的基本接口，用于将真实数据隐私化后上传给服务器

    Attributes:
        epsilon: 隐私预算参数
        d: 数据域大小
        map_func: 数据到索引的映射函数
    """
    def __init__(self, epsilon, d, map_func=None):
        """
        初始化LDP客户端

        Args:
            epsilon: 隐私预算
            d: 数据域大小
            map_func: 数据项到索引的映射函数
        """
        self.epsilon = epsilon
        self.d = d
        self.map_func = map_func

    def _perturb(self, index):
        """
        内部方法：对真实数据添加噪声

        Args:
            index: 真实数据的索引

        Returns:
            隐私化后的数据向量
        """
        raise NotImplementedError('客户端扰动方法未实现！')

    def privatise(self, data):
        """
        公开方法：隐私化真实数据

        Args:
            data: 原始数据项

        Returns:
            隐私化后的数据向量
        """
        raise NotImplementedError('客户端隐私化方法未实现！')

    def initialize(self, epsilon, d, map_func=None):
        """
        重新初始化客户端状态

        Args:
            epsilon: 新的隐私预算
            d: 新的数据域大小
            map_func: 新的映射函数
        """
        self.epsilon = epsilon
        self.d = d
        self.map_func = lambda x: x if map_func is None else map_func


class OUEServer(LDPServer):
    """
    最优一元编码(OUE)服务器实现

    OUE是一种高效的LDP频率估计算法，通过一元编码和特定的扰动概率实现最优效用

    Attributes:
        p: 真实值为1时保持为1的概率（固定为0.5）
        q: 真实值为0时变为1的概率（通过epsilon计算）
    """
    def __init__(self, epsilon, d, map_func=None):
        """
        初始化OUE服务器

        Args:
            epsilon: 隐私预算
            d: 数据域大小
            map_func: 数据到索引的映射函数
        """
        super(OUEServer, self).__init__(epsilon, d, map_func)

        # OUE协议的概率参数
        self.p = 0.5  # 真实值为1时保持为1的概率
        self.q = 1 / (math.pow(math.e, self.epsilon) + 1)  # 真实值为0时变为1的概率

    def aggregate(self, data):
        """
        聚合OUE客户端上传的隐私化向量

        Args:
            data: OUE隐私化后的二进制向量
        """
        self.aggregated_data += data
        self.n += 1

    def adjust(self) -> np.ndarray:
        """
        调整聚合数据以获得无偏频率估计

        使用OUE的反变换公式：(聚合值 - n*q) / (p - q)

        Returns:
            无偏频率估计向量
        """
        # epsilon < 0 表示使用真实数据，不需要调整
        if self.epsilon < 0:
            self.adjusted_data = self.aggregated_data
            return self.adjusted_data

        # OUE反变换公式
        self.adjusted_data = (self.aggregated_data - self.n * self.q) / (self.p - self.q)
        return self.adjusted_data

    def estimate(self, data) -> float:
        """
        估计特定数据项的频率

        Args:
            data: 待估计的数据项

        Returns:
            估计的频率值
        """
        index = self.map_func(data)
        return self.adjusted_data[index]


class OUEClient(LDPClient):
    """
    最优一元编码(OUE)客户端实现

    OUE客户端将真实数据编码为一元向量，然后根据概率添加噪声实现隐私保护

    Attributes:
        p: 真实值为1时保持为1的概率（固定为0.5）
        q: 真实值为0时变为1的概率
    """
    def __init__(self, epsilon, d, map_func=None):
        """
        初始化OUE客户端

        Args:
            epsilon: 隐私预算
            d: 数据域大小
            map_func: 数据到索引的映射函数
        """
        super(OUEClient, self).__init__(epsilon, d, map_func)

        # OUE协议的概率参数
        self.p = 0.5  # 真实值为1时保持为1的概率
        self.q = 1 / (math.pow(math.e, self.epsilon) + 1)  # 真实值为0时变为1的概率

    def _perturb(self, index):
        """
        对索引位置应用OUE扰动

        OUE算法：
        1. 初始化所有位置为0，概率为q；为1，概率为1-q
        2. 如果真实位置为1，则以概率p保持为1，以概率1-p变为0

        Args:
            index: 真实数据的索引位置

        Returns:
            隐私化后的二进制向量
        """
        # epsilon < 0 表示不添加噪声，直接返回真实值
        if self.epsilon < 0:
            perturbed_data = np.zeros(self.d)
            perturbed_data[index] = 1
            return perturbed_data

        # 步骤1：为所有位置生成基础噪声
        # 真实值为0的位置：以概率q变为1，以概率1-q保持为0
        perturbed_data = np.random.choice([1, 0], size=self.d, p=[self.q, 1-self.q])

        # 步骤2：处理真实值为1的位置
        # 以概率p保持为1，以概率1-p变为0（当前已是0）
        if random.random() < self.p:
            perturbed_data[index] = 1

        return perturbed_data

    def privatise(self, data):
        """
        隐私化输入数据

        Args:
            data: 原始数据项

        Returns:
            OUE隐私化后的二进制向量
        """
        index = self.map_func(data)
        return self._perturb(index)
