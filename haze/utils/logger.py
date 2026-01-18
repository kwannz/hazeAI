"""
Haze 日志工具

提供结构化日志和性能监控
"""

import logging
import time
from typing import Optional, Dict, Any
from functools import wraps

# 配置日志格式
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
DATE_FORMAT = '%Y-%m-%d %H:%M:%S'


def setup_logger(
    name: str,
    level: int = logging.INFO,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    配置并返回一个logger实例

    参数：
        name: logger名称
        level: 日志级别（默认INFO）
        log_file: 日志文件路径（可选）

    返回：
        配置好的logger实例
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加handler
    if logger.handlers:
        return logger

    # 控制台handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # 文件handler（如果指定）
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


def log_performance(logger: Optional[logging.Logger] = None):
    """
    装饰器：记录函数执行时间

    用法：
        @log_performance()
        def my_function():
            ...
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            _logger = logger or logging.getLogger(func.__module__)
            start_time = time.perf_counter()

            try:
                result = func(*args, **kwargs)
                elapsed = (time.perf_counter() - start_time) * 1000  # ms
                _logger.debug(f"{func.__name__} 执行时间: {elapsed:.2f}ms")
                return result
            except Exception as e:
                elapsed = (time.perf_counter() - start_time) * 1000
                _logger.error(
                    f"{func.__name__} 执行失败 (耗时: {elapsed:.2f}ms): {e}"
                )
                raise

        return wrapper
    return decorator


class PerformanceMonitor:
    """
    性能监控器

    用法：
        monitor = PerformanceMonitor()
        with monitor.measure('indicator_calculation'):
            # ... 计算指标
        monitor.report()
    """

    def __init__(self):
        self.measurements: Dict[str, list] = {}
        self.logger = setup_logger(self.__class__.__name__)

    class _MeasureContext:
        def __init__(self, monitor: 'PerformanceMonitor', name: str):
            self.monitor = monitor
            self.name = name
            self.start_time = None

        def __enter__(self):
            self.start_time = time.perf_counter()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            elapsed = (time.perf_counter() - self.start_time) * 1000
            self.monitor.record(self.name, elapsed)

    def measure(self, name: str):
        """返回上下文管理器用于测量代码块执行时间"""
        return self._MeasureContext(self, name)

    def record(self, name: str, elapsed_ms: float):
        """记录一次测量"""
        if name not in self.measurements:
            self.measurements[name] = []
        self.measurements[name].append(elapsed_ms)

    def report(self) -> Dict[str, Dict[str, float]]:
        """
        生成性能报告

        返回：
            {
                'indicator_name': {
                    'count': 10,
                    'total_ms': 1234.56,
                    'avg_ms': 123.45,
                    'min_ms': 100.0,
                    'max_ms': 150.0
                },
                ...
            }
        """
        report = {}

        for name, times in self.measurements.items():
            if not times:
                continue

            report[name] = {
                'count': len(times),
                'total_ms': sum(times),
                'avg_ms': sum(times) / len(times),
                'min_ms': min(times),
                'max_ms': max(times)
            }

        return report

    def log_report(self):
        """将性能报告输出到日志"""
        report = self.report()

        if not report:
            self.logger.info("没有性能数据")
            return

        self.logger.info("=" * 60)
        self.logger.info("性能报告")
        self.logger.info("=" * 60)

        for name, stats in report.items():
            self.logger.info(
                f"{name}: "
                f"调用{stats['count']}次, "
                f"平均{stats['avg_ms']:.2f}ms, "
                f"总计{stats['total_ms']:.2f}ms"
            )

        self.logger.info("=" * 60)

    def clear(self):
        """清空所有测量数据"""
        self.measurements.clear()


# 默认logger实例
default_logger = setup_logger('haze')
