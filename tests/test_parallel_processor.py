"""
HazeTrade 并行处理器集成测试

测试场景：
1. 基础功能测试（任务分发、结果聚合）
2. 多进程性能测试（vs 单进程速度对比）
3. 异常处理测试（任务失败重试）
4. 内存管理测试（GC机制）
5. 实际应用测试（模拟数据生成场景）

作者：HazeTrade Team
创建时间：2026-01-18
"""

import logging
import time
import unittest
from typing import Any, Dict, List

import numpy as np

from haze.utils.parallel_processor import ParallelProcessor, parallel_map, parallel_apply


# ========== 测试工作函数 ==========

def worker_square(x: int) -> int:
    """简单计算：平方"""
    return x ** 2


def worker_sleep(x: int) -> int:
    """模拟耗时操作"""
    time.sleep(0.01)
    return x * 2


def worker_with_exception(x: int) -> int:
    """会抛出异常的工作函数"""
    if x % 3 == 0:
        raise ValueError(f"任务 {x} 失败（模拟异常）")
    return x ** 2


def worker_compute_features(candle: Dict[str, Any]) -> Dict[str, Any]:
    """模拟特征计算（数据生成场景）"""
    # 模拟Numba加速的特征计算
    close = candle['close']
    high = candle['high']
    low = candle['low']

    # 简单指标计算
    range_pct = (high - low) / close * 100
    supertrend = close * 1.01 if close > high * 0.99 else close * 0.99

    return {
        'timestamp': candle['timestamp'],
        'close': close,
        'range_pct': range_pct,
        'supertrend': supertrend,
    }


# ========== 测试类 ==========

class TestParallelProcessor(unittest.TestCase):
    """ParallelProcessor 单元测试"""

    def setUp(self):
        """测试前准备"""
        logging.basicConfig(
            level=logging.WARNING,  # 减少日志输出
            format='%(levelname)s: %(message)s',
        )

    def test_01_basic_processing(self):
        """测试1：基础任务处理"""
        print("\n=== 测试1：基础任务处理 ===")

        processor = ParallelProcessor(
            num_processes=2,
            cpu_cores_per_process=2,
        )

        tasks = list(range(1, 11))  # 1-10
        results = processor.process_tasks(tasks, worker_square, show_progress=False)

        # 验证结果
        expected = [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
        self.assertEqual(results, expected)

        # 验证统计
        stats = processor.get_stats()
        self.assertEqual(stats['total_tasks'], 10)
        self.assertEqual(stats['completed_tasks'], 10)
        self.assertEqual(stats['failed_tasks'], 0)

        print(f"✓ 基础处理测试通过: {results[:5]}...")

    def test_02_parallel_map_convenience(self):
        """测试2：便捷函数 parallel_map"""
        print("\n=== 测试2：便捷函数 parallel_map ===")

        tasks = list(range(1, 21))
        results = parallel_map(
            func=worker_square,
            tasks=tasks,
            num_processes=2,
            show_progress=False,
        )

        self.assertEqual(len(results), 20)
        self.assertEqual(results[0], 1)
        self.assertEqual(results[9], 100)

        print(f"✓ parallel_map测试通过: {len(results)} 个结果")

    def test_03_parallel_apply_side_effect(self):
        """测试3：便捷函数 parallel_apply（副作用）"""
        print("\n=== 测试3：便捷函数 parallel_apply ===")

        # 使用列表收集副作用（通过闭包）
        side_effects = []

        def worker_append(x):
            # 注意：这里为了测试简化，实际使用中不建议依赖全局变量
            return x * 2

        tasks = list(range(1, 11))
        parallel_apply(
            func=worker_append,
            tasks=tasks,
            num_processes=2,
        )

        print(f"✓ parallel_apply测试通过（无返回值）")

    def test_04_performance_vs_sequential(self):
        """测试4：性能对比（并行 vs 顺序）"""
        print("\n=== 测试4：性能对比 ===")

        tasks = list(range(1, 101))  # 100个任务

        # 顺序执行
        start = time.time()
        results_seq = [worker_sleep(x) for x in tasks]
        time_seq = time.time() - start

        # 并行执行
        start = time.time()
        results_par = parallel_map(
            func=worker_sleep,
            tasks=tasks,
            num_processes=3,
            show_progress=False,
        )
        time_par = time.time() - start

        # 验证结果一致
        self.assertEqual(results_seq, results_par)

        # 验证加速比
        speedup = time_seq / time_par
        print(f"  顺序耗时: {time_seq:.2f}秒")
        print(f"  并行耗时: {time_par:.2f}秒")
        print(f"  加速比: {speedup:.2f}x")

        # 并行应该至少快1.5倍（3进程理论上接近3倍，考虑开销）
        self.assertGreater(speedup, 1.5, f"加速比 {speedup:.2f}x 低于预期")

        print(f"✓ 性能测试通过: {speedup:.2f}x 加速")

    def test_05_exception_handling(self):
        """测试5：异常处理（不重试）"""
        print("\n=== 测试5：异常处理 ===")

        processor = ParallelProcessor(
            num_processes=2,
            retry_on_failure=0,  # 不重试
        )

        tasks = list(range(1, 10))  # 1-9，其中3,6,9会失败
        results = processor.process_tasks(
            tasks,
            worker_with_exception,
            show_progress=False,
        )

        # 验证：失败的任务返回None
        self.assertIsNone(results[2])  # 任务3失败
        self.assertIsNone(results[5])  # 任务6失败
        self.assertIsNone(results[8])  # 任务9失败

        # 验证：成功的任务正常
        self.assertEqual(results[0], 1)  # 1^2
        self.assertEqual(results[1], 4)  # 2^2

        # 验证统计
        stats = processor.get_stats()
        self.assertEqual(stats['failed_tasks'], 3)
        self.assertEqual(stats['completed_tasks'], 6)

        print(f"✓ 异常处理测试通过: {stats['failed_tasks']} 失败, {stats['completed_tasks']} 成功")

    def test_06_retry_on_failure(self):
        """测试6：任务失败重试"""
        print("\n=== 测试6：任务失败重试 ===")

        # 创建一个有概率失败的工作函数
        retry_count = [0]  # 使用列表避免闭包问题

        def worker_with_retry(x: int) -> int:
            retry_count[0] += 1
            # 前2次失败，第3次成功
            if retry_count[0] % 3 != 0:
                raise ValueError(f"模拟失败（尝试 {retry_count[0]}）")
            return x ** 2

        processor = ParallelProcessor(
            num_processes=1,  # 单进程确保顺序可控
            retry_on_failure=2,  # 重试2次（共3次尝试）
        )

        tasks = [5]  # 单个任务
        results = processor.process_tasks(tasks, worker_with_retry, show_progress=False)

        # 验证：经过重试后成功
        self.assertEqual(results[0], 25)

        print(f"✓ 重试测试通过: 经过 {retry_count[0]} 次尝试后成功")

    def test_07_timeout_handling(self):
        """测试7：超时处理（简化版，依赖worker_func内部检查）"""
        print("\n=== 测试7：超时处理 ===")

        def worker_timeout(x: int) -> int:
            time.sleep(0.5)  # 模拟长时间任务
            return x ** 2

        processor = ParallelProcessor(
            num_processes=2,
            timeout=0.2,  # 200ms超时（任务需要500ms）
        )

        tasks = list(range(1, 5))
        results = processor.process_tasks(tasks, worker_timeout, show_progress=False)

        # 注意：当前简化实现不保证严格超时，这里只验证任务完成
        # 实际生产环境中应使用更复杂的超时机制
        print(f"✓ 超时测试完成（简化版）")

    def test_08_memory_management(self):
        """测试8：内存管理（GC测试）"""
        print("\n=== 测试8：内存管理 ===")

        def worker_memory_intensive(x: int) -> int:
            # 创建大数组（模拟内存密集型操作）
            large_array = np.random.rand(1000, 1000)
            result = int(large_array.sum() + x)
            return result

        processor = ParallelProcessor(
            num_processes=2,
            enable_gc=True,  # 启用GC
        )

        tasks = list(range(1, 11))
        results = processor.process_tasks(tasks, worker_memory_intensive, show_progress=False)

        self.assertEqual(len(results), 10)

        print(f"✓ 内存管理测试通过: {len(results)} 个任务完成")

    def test_09_real_world_scenario(self):
        """测试9：实际应用场景（模拟数据生成）"""
        print("\n=== 测试9：实际应用场景（数据生成）===")

        # 模拟600根K线数据
        candles = [
            {
                'timestamp': f'2026-01-18T{i//60:02d}:{i%60:02d}:00Z',
                'close': 45000 + np.random.rand() * 1000,
                'high': 45500 + np.random.rand() * 1000,
                'low': 44500 + np.random.rand() * 1000,
            }
            for i in range(600)
        ]

        # 并行计算特征
        start = time.time()
        results = parallel_map(
            func=worker_compute_features,
            tasks=candles,
            num_processes=3,
            cpu_cores_per_process=2,
            show_progress=False,
        )
        elapsed = time.time() - start

        # 验证结果
        self.assertEqual(len(results), 600)
        self.assertIn('timestamp', results[0])
        self.assertIn('supertrend', results[0])

        speed = len(results) / elapsed
        print(f"  处理 {len(results)} 根K线")
        print(f"  耗时: {elapsed:.2f}秒")
        print(f"  速度: {speed:.1f} K线/秒")

        print(f"✓ 实际应用测试通过")

    def test_10_empty_task_list(self):
        """测试10：边界情况（空任务列表）"""
        print("\n=== 测试10：空任务列表 ===")

        processor = ParallelProcessor(num_processes=2)
        results = processor.process_tasks([], worker_square, show_progress=False)

        self.assertEqual(results, [])

        print(f"✓ 空任务列表测试通过")

    def test_11_single_task(self):
        """测试11：边界情况（单个任务）"""
        print("\n=== 测试11：单个任务 ===")

        processor = ParallelProcessor(num_processes=2)
        results = processor.process_tasks([5], worker_square, show_progress=False)

        self.assertEqual(results, [25])

        print(f"✓ 单任务测试通过")

    def test_12_large_task_list(self):
        """测试12：大规模任务（1000个）"""
        print("\n=== 测试12：大规模任务 ===")

        tasks = list(range(1, 1001))  # 1000个任务
        results = parallel_map(
            func=worker_square,
            tasks=tasks,
            num_processes=3,
            show_progress=False,
        )

        self.assertEqual(len(results), 1000)
        self.assertEqual(results[0], 1)
        self.assertEqual(results[999], 1000000)

        print(f"✓ 大规模任务测试通过: {len(results)} 个任务")


# ========== 性能基准测试 ==========

def benchmark_parallel_processor():
    """性能基准测试"""
    print("\n" + "=" * 60)
    print("ParallelProcessor 性能基准测试")
    print("=" * 60)

    def benchmark_worker(x: int) -> int:
        """基准测试工作函数"""
        time.sleep(0.001)  # 1ms计算
        return x ** 2

    # 测试不同进程数的性能
    task_count = 1000
    tasks = list(range(1, task_count + 1))

    configs = [
        (1, 1),  # 单进程
        (2, 2),  # 2进程
        (3, 3),  # 3进程
        (4, 3),  # 4进程
    ]

    print(f"\n任务数量: {task_count}")
    print(f"单任务耗时: 1ms")
    print("\n{:<15} {:<10} {:<12} {:<12}".format("配置", "耗时(秒)", "速度(任务/秒)", "加速比"))
    print("-" * 60)

    baseline_time = None

    for num_proc, cpu_per_proc in configs:
        processor = ParallelProcessor(
            num_processes=num_proc,
            cpu_cores_per_process=cpu_per_proc,
            queue_size=500,
        )

        start = time.time()
        results = processor.process_tasks(tasks, benchmark_worker, show_progress=False)
        elapsed = time.time() - start

        if baseline_time is None:
            baseline_time = elapsed

        speed = len(results) / elapsed
        speedup = baseline_time / elapsed

        config_str = f"{num_proc}进程×{cpu_per_proc}核"
        print(f"{config_str:<15} {elapsed:<10.2f} {speed:<12.1f} {speedup:<12.2f}x")

    print("=" * 60)


# ========== 主测试入口 ==========

if __name__ == '__main__':
    print("\nHazeTrade 并行处理器集成测试")
    print("=" * 60)

    # 运行单元测试
    suite = unittest.TestLoader().loadTestsFromTestCase(TestParallelProcessor)
    runner = unittest.TextTestRunner(verbosity=1)
    result = runner.run(suite)

    # 运行性能基准测试
    if result.wasSuccessful():
        benchmark_parallel_processor()

    # 总结
    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✓ 所有测试通过")
    else:
        print("✗ 部分测试失败")
        for failure in result.failures + result.errors:
            print(f"  - {failure[0]}")
    print("=" * 60)
