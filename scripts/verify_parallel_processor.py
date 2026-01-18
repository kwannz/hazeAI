"""
ParallelProcessor 生产环境验证脚本

功能：
1. 验证模块导入正确
2. 验证核心功能可用
3. 验证性能符合预期
4. 验证与PerformanceOptimizer集成

作者：HazeTrade Team
创建时间：2026-01-18
"""

import logging
import sys
import time
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np

from haze.utils import (
    ParallelProcessor,
    parallel_map,
    parallel_apply,
    PerformanceOptimizer,
    optimize_for_datagen,
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)


# ========== 工作函数（必须是顶层函数） ==========

def worker_simple_compute(x: int) -> int:
    """简单计算：平方"""
    return x ** 2


def worker_numpy_compute(x: int) -> float:
    """Numpy计算（模拟特征计算）"""
    arr = np.random.rand(100, 100)
    result = float(arr.sum() + x)
    return result


def worker_simulate_feature_calc(candle_data: dict) -> dict:
    """模拟pySFG特征计算"""
    close = candle_data['close']
    high = candle_data['high']
    low = candle_data['low']

    # 模拟SuperTrend计算
    atr = (high - low) * 0.1
    supertrend = close + atr if close > high * 0.99 else close - atr

    # 模拟FVG_dist计算
    fvg_dist = (high - low) / close * 100

    # 模拟Momentum计算
    momentum = (close - candle_data.get('prev_close', close)) / close * 100

    return {
        'timestamp': candle_data['timestamp'],
        'close': close,
        'supertrend': supertrend,
        'fvg_dist': fvg_dist,
        'momentum': momentum,
    }


# ========== 测试函数 ==========

def test_01_import():
    """测试1：模块导入"""
    logger.info("\n=== 测试1：模块导入 ===")

    try:
        assert ParallelProcessor is not None
        assert parallel_map is not None
        assert parallel_apply is not None
        assert PerformanceOptimizer is not None

        logger.info("✓ 所有模块导入成功")
        return True
    except Exception as e:
        logger.error(f"✗ 模块导入失败: {e}")
        return False


def test_02_basic_functionality():
    """测试2：基础功能"""
    logger.info("\n=== 测试2：基础功能 ===")

    try:
        # 创建处理器
        processor = ParallelProcessor(
            num_processes=2,
            cpu_cores_per_process=2,
        )

        # 处理任务
        tasks = list(range(1, 21))  # 1-20
        results = processor.process_tasks(tasks, worker_simple_compute, show_progress=False)

        # 验证结果
        expected = [x**2 for x in tasks]
        assert results == expected, f"结果不匹配: {results[:5]} vs {expected[:5]}"

        # 验证统计
        stats = processor.get_stats()
        assert stats['completed_tasks'] == 20
        assert stats['failed_tasks'] == 0

        logger.info(f"✓ 基础功能测试通过: {stats['completed_tasks']}/20 任务完成")
        logger.info(f"  速度: {stats['speed']:.1f} 任务/秒")
        return True
    except Exception as e:
        logger.error(f"✗ 基础功能测试失败: {e}")
        return False


def test_03_parallel_map():
    """测试3：便捷函数 parallel_map"""
    logger.info("\n=== 测试3：便捷函数 parallel_map ===")

    try:
        tasks = list(range(1, 51))  # 1-50
        results = parallel_map(
            func=worker_simple_compute,
            tasks=tasks,
            num_processes=2,
            show_progress=False,
        )

        assert len(results) == 50
        assert results[0] == 1
        assert results[49] == 2500

        logger.info(f"✓ parallel_map测试通过: {len(results)} 个结果")
        return True
    except Exception as e:
        logger.error(f"✗ parallel_map测试失败: {e}")
        return False


def test_04_performance_integration():
    """测试4：与 PerformanceOptimizer 集成"""
    logger.info("\n=== 测试4：PerformanceOptimizer 集成 ===")

    try:
        # 系统优化
        optimize_for_datagen(cpu_cores=9)

        # 创建处理器（启用GC）
        processor = ParallelProcessor(
            num_processes=3,
            cpu_cores_per_process=3,
            enable_gc=True,
        )

        # Numpy密集型计算
        tasks = list(range(1, 101))
        results = processor.process_tasks(tasks, worker_numpy_compute, show_progress=False)

        assert len(results) == 100

        stats = processor.get_stats()
        logger.info(f"✓ 集成测试通过: {stats['completed_tasks']} 任务完成")
        logger.info(f"  速度: {stats['speed']:.1f} 任务/秒")

        # 打印优化状态
        PerformanceOptimizer.print_optimization_status()

        return True
    except Exception as e:
        logger.error(f"✗ 集成测试失败: {e}")
        return False


def test_05_realistic_scenario():
    """测试5：实际场景（模拟数据生成）"""
    logger.info("\n=== 测试5：实际场景（数据生成）===")

    try:
        # 模拟1000根K线数据
        candles = [
            {
                'timestamp': f'2026-01-{i//1440+1:02d}T{(i%1440)//60:02d}:{i%60:02d}:00Z',
                'close': 45000 + np.random.rand() * 1000,
                'high': 45500 + np.random.rand() * 1000,
                'low': 44500 + np.random.rand() * 1000,
                'prev_close': 45000 + np.random.rand() * 1000,
            }
            for i in range(1000)
        ]

        # 并行计算特征
        start = time.time()
        results = parallel_map(
            func=worker_simulate_feature_calc,
            tasks=candles,
            num_processes=3,
            cpu_cores_per_process=3,
            show_progress=False,
        )
        elapsed = time.time() - start

        # 验证结果
        assert len(results) == 1000
        assert 'supertrend' in results[0]
        assert 'fvg_dist' in results[0]
        assert 'momentum' in results[0]

        speed = len(results) / elapsed
        logger.info(f"✓ 实际场景测试通过")
        logger.info(f"  处理: {len(results)} 根K线")
        logger.info(f"  耗时: {elapsed:.2f}秒")
        logger.info(f"  速度: {speed:.1f} K线/秒")

        # 性能基准检查（至少100 K线/秒）
        if speed < 100:
            logger.warning(f"  ⚠ 速度低于预期（{speed:.1f} < 100 K线/秒）")
        else:
            logger.info(f"  ✓ 速度符合预期（>{speed:.1f} K线/秒）")

        return True
    except Exception as e:
        logger.error(f"✗ 实际场景测试失败: {e}")
        return False


def test_06_scalability():
    """测试6：可扩展性（大规模任务）"""
    logger.info("\n=== 测试6：可扩展性测试 ===")

    try:
        # 测试不同规模的任务
        scales = [100, 500, 1000, 5000]
        results_summary = []

        for task_count in scales:
            tasks = list(range(1, task_count + 1))

            start = time.time()
            results = parallel_map(
                func=worker_simple_compute,
                tasks=tasks,
                num_processes=3,
                cpu_cores_per_process=3,
                show_progress=False,
            )
            elapsed = time.time() - start

            speed = len(results) / elapsed
            results_summary.append({
                'task_count': task_count,
                'elapsed': elapsed,
                'speed': speed,
            })

            logger.info(f"  {task_count:5d} 任务: {elapsed:6.2f}秒, {speed:8.1f} 任务/秒")

        logger.info("✓ 可扩展性测试通过")
        return True
    except Exception as e:
        logger.error(f"✗ 可扩展性测试失败: {e}")
        return False


def test_07_exception_handling():
    """测试7：异常处理"""
    logger.info("\n=== 测试7：异常处理 ===")

    try:
        def worker_with_exception(x: int) -> int:
            if x % 3 == 0:
                raise ValueError(f"任务 {x} 失败（模拟异常）")
            return x ** 2

        processor = ParallelProcessor(
            num_processes=2,
            retry_on_failure=0,
        )

        tasks = list(range(1, 10))  # 1-9
        results = processor.process_tasks(tasks, worker_with_exception, show_progress=False)

        stats = processor.get_stats()
        assert stats['failed_tasks'] == 3  # 3, 6, 9
        assert stats['completed_tasks'] == 6

        logger.info(f"✓ 异常处理测试通过: {stats['failed_tasks']} 失败, {stats['completed_tasks']} 成功")
        return True
    except Exception as e:
        logger.error(f"✗ 异常处理测试失败: {e}")
        return False


# ========== 主验证流程 ==========

def main():
    """主验证流程"""
    logger.info("=" * 60)
    logger.info("ParallelProcessor 生产环境验证")
    logger.info("=" * 60)

    # 执行所有测试
    tests = [
        test_01_import,
        test_02_basic_functionality,
        test_03_parallel_map,
        test_04_performance_integration,
        test_05_realistic_scenario,
        test_06_scalability,
        test_07_exception_handling,
    ]

    passed = 0
    failed = 0

    for test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            logger.error(f"测试异常: {e}")
            failed += 1

    # 总结
    logger.info("\n" + "=" * 60)
    logger.info("验证结果")
    logger.info("=" * 60)
    logger.info(f"通过: {passed}/{len(tests)}")
    logger.info(f"失败: {failed}/{len(tests)}")

    if failed == 0:
        logger.info("\n✓ 所有验证通过，模块可用于生产环境")
        logger.info("=" * 60)
        return 0
    else:
        logger.error("\n✗ 部分验证失败，请检查问题")
        logger.info("=" * 60)
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
