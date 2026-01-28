"""
日志配置和记录模块

该模块提供了完整的日志记录功能，包括：
- 基于JSON配置文件的日志设置
- 自动创建带时间戳的日志目录
- 不同详细级别的日志记录
- 结构化的日志输出格式

作者: LDPTrace团队
"""

from collections import OrderedDict
import logging
import logging.config
from pathlib import Path
import json
from datetime import datetime


def read_json(fname):
    """
    读取JSON配置文件并保持键的顺序

    Args:
        fname: JSON配置文件路径

    Returns:
        OrderedDict: 保持顺序的配置字典
    """
    fname = Path(fname)
    with fname.open('rt') as handle:
        return json.load(handle, object_hook=OrderedDict)


def setup_logging(save_dir, log_config='logger/logger_config.json', default_level=logging.INFO):
    """
    设置日志记录配置

    根据JSON配置文件初始化日志系统，并将日志文件路径设置为指定的保存目录

    Args:
        save_dir: 日志文件保存目录
        log_config: 日志配置文件路径
        default_level: 默认日志级别（当配置文件不存在时使用）
    """
    log_config = Path(log_config)
    if log_config.is_file():
        config = read_json(log_config)
        # 根据运行配置修改日志文件路径
        for _, handler in config['handlers'].items():
            if 'filename' in handler:
                handler['filename'] = str(save_dir / handler['filename'])

        logging.config.dictConfig(config)
    else:
        print("Warning: logging configuration file is not found in {}.".format(log_config))
        logging.basicConfig(level=default_level)


class ConfigParser:
    """
    日志配置解析器

    负责创建带时间戳的日志目录，配置日志系统，并提供获取日志记录器的接口

    Attributes:
        exper_name: 实验名称
        log_dir: 日志保存目录路径
        log_levels: 详细级别到日志级别的映射
    """
    def __init__(self, name, save_dir):
        """
        初始化日志配置解析器

        Args:
            name: 实验名称，用于创建日志子目录
            save_dir: 根保存目录
        """
        self.exper_name = name
        # 生成带时间戳的运行ID (MMDD_HHMMSS格式)
        run_id = datetime.now().strftime(r'%m%d_%H%M%S')
        self.log_dir = Path(save_dir) / 'log' / self.exper_name / run_id

        # 创建日志目录（包含父目录）
        self.log_dir.mkdir(parents=True)

        # 配置日志记录模块
        setup_logging(self.log_dir)

        # 定义详细级别映射
        self.log_levels = {
            0: logging.WARNING,  # 只显示警告及以上级别
            1: logging.INFO,     # 显示信息及以上级别
            2: logging.DEBUG     # 显示调试及以上级别（最详细）
        }

    def get_logger(self, name, verbosity=2):
        """
        获取配置好的日志记录器

        Args:
            name: 日志记录器名称
            verbosity: 详细级别 (0: WARNING, 1: INFO, 2: DEBUG)

        Returns:
            logging.Logger: 配置好的日志记录器实例

        Raises:
            AssertionError: 当verbosity不在有效范围内时
        """
        msg_verbosity = 'verbosity option {} is invalid. Valid options are {}.'.format(
            verbosity, self.log_levels.keys())
        assert verbosity in self.log_levels, msg_verbosity

        logger = logging.getLogger(name)
        logger.setLevel(self.log_levels[verbosity])
        return logger
