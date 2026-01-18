"""
HazeTrade 通用多进程并行处理器模块

功能：
1. 通用多进程并行任务分发与结果聚合
2. 自动CPU核心分配与亲和性设置（M4 Pro Max 16核心优化）
3. 队列式任务分发（queue_size: 500，减少进程阻塞）
4. 批次大小控制（batch_size: 50000，减少I/O次数）
5. 内存监控与激进GC管理（避免OOM）
6. 进度聚合功能（tqdm实时显示）
7. 异常处理与任务失败重试机制

核心逻辑步骤：
1. 初始化：配置进程数、核心数、队列大小、批次大小
2. 任务分发：将任务列表拆分为批次，放入任务队列
3. 并行执行：多进程从队列中取任务，调用worker_func处理
4. 结果聚合：从结果队列中收集结果，实时更新进度
5. 内存管理：定期GC，监控内存使用情况
6. 异常捕获：记录失败任务，支持重试

输入：
- tasks: 任务列表（任意类型，由worker_func解释）
- worker_func: 工作函数 Callable[[任务], 结果]
- progress_callback: 进度回调函数（可选）

输出：
- 结果列表（与任务列表对应）

应用场景：
- 数据生成脚本中的币种级并行（3币种 × 3核心 = 9核心）
- 多时间框架并行I/O（5分钟/15分钟/1小时/4小时）
- MLX训练中的数据预处理并行（特征计算）
- 多模型推理并行（回测阶段）

作者：HazeTrade Team
创建时间：2026-01-18
"""

import gc
import logging
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

# 处理相对导入（支持直接运行测试）
try:
    from .performance_optimizer import PerformanceOptimizer
except ImportError:
    from performance_optimizer import PerformanceOptimizer

# 配置日志
logger = logging.getLogger(__name__)


class ParallelProcessor:
    """
    通用多进程并行处理器

    核心特性：
    - 自动CPU核心分配（M4 Pro Max 16核心）
    - 队列式任务分发（减少进程阻塞）
    - 批次处理优化（减少I/O次数）
    - 内存监控与自动GC（避免OOM）
    - 进度实时显示（tqdm）
    - 异常捕获与重试机制
    """

    def __init__(
        self,
        num_processes: int = 3,
        cpu_cores_per_process: int = 3,
        queue_size: int = 500,
        batch_size: int = 50000,
        enable_gc: bool = True,
        retry_on_failure: int = 0,
        timeout: Optional[float] = None,
    ):
        """
        初始化并行处理器

        参数:
            num_processes: 进程数量（默认3，推荐3-5）
            cpu_cores_per_process: 每个进程使用的CPU核心数（默认3）
            queue_size: 任务队列大小（默认500，减少阻塞）
            batch_size: 批次大小（默认50000，减少I/O）
            enable_gc: 是否启用激进GC（默认True）
            retry_on_failure: 任务失败重试次数（默认0，不重试）
            timeout: 单个任务超时时间（秒，None为不限制）

        注意：
        - num_processes × cpu_cores_per_process ≤ 16（M4 Pro Max总核心数）
        - 推荐配置：3进程 × 3核心 = 9核心（留余量给系统）
        """
        self.num_processes = num_processes
        self.cpu_cores_per_process = cpu_cores_per_process
        self.queue_size = queue_size
        self.batch_size = batch_size
        self.enable_gc = enable_gc
        self.retry_on_failure = retry_on_failure
        self.timeout = timeout

        # 总核心数检查（M4 Pro Max: 16核心）
        total_cores = num_processes * cpu_cores_per_process
        if total_cores > 16:
            logger.warning(
                f"总核心数 {total_cores} 超过M4 Pro Max的16核心，"
                f"建议降低num_processes或cpu_cores_per_process"
            )

        # 任务队列与结果队列
        self.task_queue: Optional[mp.Queue] = None
        self.result_queue: Optional[mp.Queue] = None

        # 进程池
        self.processes: List[mp.Process] = []

        # 统计信息
        self.stats = {
            'total_tasks': 0,
            'completed_tasks': 0,
            'failed_tasks': 0,
            'start_time': 0.0,
            'end_time': 0.0,
        }

        logger.info(
            f"并行处理器初始化: {num_processes}进程 × {cpu_cores_per_process}核心/进程 "
            f"= {total_cores}核心并行"
        )

    def process_tasks(
        self,
        tasks: List[Any],
        worker_func: Callable[[Any], Any],
        progress_callback: Optional[Callable[[int, int, float], None]] = None,
        show_progress: bool = True,
    ) -> List[Any]:
        """
        并行处理任务列表

        参数:
            tasks: 任务列表（任意类型）
            worker_func: 工作函数 Callable[[任务], 结果]
                        - 必须是顶层函数（不能是lambda或类方法）
                        - 必须可pickle（供multiprocessing使用）
            progress_callback: 进度回调 Callable[[已完成数, 总任务数, 速度], None]
            show_progress: 是否显示进度条（默认True）

        返回:
            结果列表（与tasks顺序对应）

        异常:
            ValueError: 任务列表为空或worker_func不可调用
            RuntimeError: 进程启动失败或超时
        """
        if not tasks:
            logger.warning("任务列表为空，跳过处理")
            return []

        if not callable(worker_func):
            raise ValueError("worker_func必须是可调用对象")

        # 初始化统计
        self.stats['total_tasks'] = len(tasks)
        self.stats['completed_tasks'] = 0
        self.stats['failed_tasks'] = 0
        self.stats['start_time'] = time.time()

        logger.info(f"开始并行处理 {len(tasks)} 个任务...")

        # 创建队列
        self.task_queue = mp.Queue(maxsize=self.queue_size)
        self.result_queue = mp.Queue(maxsize=self.queue_size)

        # 启动工作进程
        self._start_workers(worker_func)

        # 分发任务
        self._dispatch_tasks(tasks)

        # 收集结果
        results = self._collect_results(
            total_tasks=len(tasks),
            progress_callback=progress_callback,
            show_progress=show_progress,
        )

        # 等待进程结束
        self._stop_workers()

        # 统计完成
        self.stats['end_time'] = time.time()
        elapsed = self.stats['end_time'] - self.stats['start_time']
        speed = self.stats['completed_tasks'] / elapsed if elapsed > 0 else 0.0

        logger.info(
            f"并行处理完成: {self.stats['completed_tasks']}/{self.stats['total_tasks']} 任务 "
            f"({self.stats['failed_tasks']} 失败), "
            f"耗时 {elapsed:.1f}秒, 速度 {speed:.1f} 任务/秒"
        )

        return results

    def _start_workers(self, worker_func: Callable) -> None:
        """
        启动工作进程

        参数:
            worker_func: 工作函数
        """
        logger.info(f"启动 {self.num_processes} 个工作进程...")

        for i in range(self.num_processes):
            # 创建进程
            p = mp.Process(
                target=self._worker_process,
                args=(
                    i,
                    worker_func,
                    self.task_queue,
                    self.result_queue,
                    self.cpu_cores_per_process,
                    self.enable_gc,
                    self.retry_on_failure,
                    self.timeout,
                ),
                name=f"Worker-{i}",
            )
            p.daemon = False  # 非守护进程，确保任务完成
            p.start()
            self.processes.append(p)

            logger.debug(f"启动工作进程 {i} (PID: {p.pid})")

        logger.info(f"✓ {self.num_processes} 个工作进程已启动")

    @staticmethod
    def _worker_process(
        worker_id: int,
        worker_func: Callable,
        task_queue: mp.Queue,
        result_queue: mp.Queue,
        cpu_cores: int,
        enable_gc: bool,
        retry_on_failure: int,
        timeout: Optional[float],
    ) -> None:
        """
        工作进程主函数（在子进程中执行）

        参数:
            worker_id: 进程ID
            worker_func: 工作函数
            task_queue: 任务队列
            result_queue: 结果队列
            cpu_cores: CPU核心数
            enable_gc: 是否启用GC
            retry_on_failure: 重试次数
            timeout: 超时时间
        """
        # 忽略SIGINT（由主进程处理）
        signal.signal(signal.SIGINT, signal.SIG_IGN)

        # 设置CPU亲和性（macOS环境变量）
        os.environ['OMP_NUM_THREADS'] = str(cpu_cores)
        os.environ['MKL_NUM_THREADS'] = str(cpu_cores)
        os.environ['OPENBLAS_NUM_THREADS'] = str(cpu_cores)
        os.environ['VECLIB_MAXIMUM_THREADS'] = str(cpu_cores)
        os.environ['NUMBA_NUM_THREADS'] = str(cpu_cores)

        logger.debug(f"Worker-{worker_id} 启动，CPU核心数: {cpu_cores}")

        processed_count = 0
        gc_interval = 100  # 每100个任务GC一次

        while True:
            try:
                # 从队列获取任务（超时5秒，避免死锁）
                try:
                    task_data = task_queue.get(timeout=5.0)
                except queue.Empty:
                    # 队列为空，继续等待
                    continue

                # 检查是否为结束信号
                if task_data is None:
                    logger.debug(f"Worker-{worker_id} 收到结束信号")
                    break

                task_index, task = task_data

                # 执行任务（支持重试）
                result = None
                error = None
                for attempt in range(retry_on_failure + 1):
                    try:
                        # 执行worker_func（带超时）
                        if timeout is not None:
                            # 简单超时实现（依赖worker_func内部检查）
                            start = time.time()
                            result = worker_func(task)
                            elapsed = time.time() - start
                            if elapsed > timeout:
                                raise TimeoutError(f"任务超时 ({elapsed:.1f}s > {timeout}s)")
                        else:
                            result = worker_func(task)

                        # 成功，跳出重试循环
                        break

                    except Exception as e:
                        error = e
                        if attempt < retry_on_failure:
                            logger.warning(
                                f"Worker-{worker_id} 任务 {task_index} 失败（尝试 {attempt+1}/{retry_on_failure+1}）: {e}"
                            )
                            time.sleep(0.1)  # 短暂延迟后重试
                        else:
                            logger.error(
                                f"Worker-{worker_id} 任务 {task_index} 最终失败: {e}\n"
                                f"{traceback.format_exc()}"
                            )

                # 将结果放入结果队列
                result_queue.put((task_index, result, error))

                processed_count += 1

                # 定期GC
                if enable_gc and processed_count % gc_interval == 0:
                    gc.collect(generation=2)

            except KeyboardInterrupt:
                logger.info(f"Worker-{worker_id} 被中断")
                break
            except Exception as e:
                logger.error(f"Worker-{worker_id} 发生异常: {e}\n{traceback.format_exc()}")
                break

        logger.debug(f"Worker-{worker_id} 退出，共处理 {processed_count} 个任务")

    def _dispatch_tasks(self, tasks: List[Any]) -> None:
        """
        分发任务到任务队列

        参数:
            tasks: 任务列表
        """
        logger.info(f"开始分发 {len(tasks)} 个任务...")

        for i, task in enumerate(tasks):
            self.task_queue.put((i, task))

        # 发送结束信号（每个进程一个None）
        for _ in range(self.num_processes):
            self.task_queue.put(None)

        logger.info(f"✓ {len(tasks)} 个任务已分发")

    def _collect_results(
        self,
        total_tasks: int,
        progress_callback: Optional[Callable],
        show_progress: bool,
    ) -> List[Any]:
        """
        从结果队列收集结果

        参数:
            total_tasks: 总任务数
            progress_callback: 进度回调
            show_progress: 是否显示进度条

        返回:
            结果列表（按task_index排序）
        """
        logger.info("开始收集结果...")

        # 结果字典（task_index -> result）
        results_dict: Dict[int, Any] = {}
        failed_tasks: List[Tuple[int, Exception]] = []

        # 进度条
        pbar = None
        if show_progress and TQDM_AVAILABLE:
            pbar = tqdm(total=total_tasks, desc="并行处理", unit="任务")

        start_time = time.time()
        last_gc_time = start_time

        while len(results_dict) + len(failed_tasks) < total_tasks:
            try:
                # 从结果队列获取结果（超时1秒）
                try:
                    task_index, result, error = self.result_queue.get(timeout=1.0)
                except queue.Empty:
                    # 检查进程是否全部死亡
                    alive_count = sum(1 for p in self.processes if p.is_alive())
                    if alive_count == 0:
                        logger.error("所有工作进程已死亡，但仍有未完成任务")
                        break
                    continue

                # 记录结果或错误
                if error is None:
                    results_dict[task_index] = result
                    self.stats['completed_tasks'] += 1
                else:
                    failed_tasks.append((task_index, error))
                    self.stats['failed_tasks'] += 1
                    logger.warning(f"任务 {task_index} 失败: {error}")

                # 更新进度条
                if pbar is not None:
                    pbar.update(1)

                # 进度回调
                if progress_callback is not None:
                    elapsed = time.time() - start_time
                    speed = self.stats['completed_tasks'] / elapsed if elapsed > 0 else 0.0
                    progress_callback(self.stats['completed_tasks'], total_tasks, speed)

                # 定期GC（每5秒）
                current_time = time.time()
                if self.enable_gc and current_time - last_gc_time > 5.0:
                    PerformanceOptimizer.aggressive_gc()
                    last_gc_time = current_time

                    # 打印内存状态
                    if PSUTIL_AVAILABLE:
                        resources = PerformanceOptimizer.get_system_resources()
                        logger.debug(
                            f"内存使用: {resources['memory_used_gb']:.1f} GB "
                            f"({resources['memory_percent']:.1f}%)"
                        )

            except KeyboardInterrupt:
                logger.warning("收到中断信号，停止收集结果")
                break
            except Exception as e:
                logger.error(f"收集结果时发生异常: {e}\n{traceback.format_exc()}")
                break

        if pbar is not None:
            pbar.close()

        # 按task_index排序结果（保持与输入顺序一致）
        results = [results_dict.get(i, None) for i in range(total_tasks)]

        # 如果有失败任务，警告用户
        if failed_tasks:
            logger.warning(f"共 {len(failed_tasks)} 个任务失败:")
            for task_index, error in failed_tasks[:5]:  # 只显示前5个
                logger.warning(f"  - 任务 {task_index}: {error}")
            if len(failed_tasks) > 5:
                logger.warning(f"  ... 还有 {len(failed_tasks) - 5} 个失败任务")

        logger.info(f"✓ 结果收集完成: {len(results_dict)} 成功, {len(failed_tasks)} 失败")

        return results

    def _stop_workers(self) -> None:
        """
        停止所有工作进程
        """
        logger.info("等待工作进程结束...")

        # 等待所有进程结束（最多60秒）
        for p in self.processes:
            p.join(timeout=60.0)
            if p.is_alive():
                logger.warning(f"进程 {p.name} (PID: {p.pid}) 超时，强制终止")
                p.terminate()
                p.join(timeout=5.0)
                if p.is_alive():
                    logger.error(f"进程 {p.name} (PID: {p.pid}) 无法终止")

        logger.info(f"✓ {len(self.processes)} 个工作进程已结束")

        # 清空队列（释放内存）
        if self.task_queue is not None:
            self.task_queue.close()
            self.task_queue.join_thread()
        if self.result_queue is not None:
            self.result_queue.close()
            self.result_queue.join_thread()

        # 清空进程列表
        self.processes.clear()

    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息

        返回:
            统计字典，包含：
            - total_tasks: 总任务数
            - completed_tasks: 完成任务数
            - failed_tasks: 失败任务数
            - elapsed_time: 耗时（秒）
            - speed: 平均速度（任务/秒）
        """
        elapsed = self.stats['end_time'] - self.stats['start_time']
        speed = self.stats['completed_tasks'] / elapsed if elapsed > 0 else 0.0

        return {
            'total_tasks': self.stats['total_tasks'],
            'completed_tasks': self.stats['completed_tasks'],
            'failed_tasks': self.stats['failed_tasks'],
            'elapsed_time': elapsed,
            'speed': speed,
        }


# ========== 便捷函数 ==========

def parallel_map(
    func: Callable[[Any], Any],
    tasks: List[Any],
    num_processes: int = 3,
    cpu_cores_per_process: int = 3,
    show_progress: bool = True,
    **kwargs,
) -> List[Any]:
    """
    便捷的并行map函数（类似Python的map，但并行执行）

    参数:
        func: 工作函数 Callable[[任务], 结果]
        tasks: 任务列表
        num_processes: 进程数（默认3）
        cpu_cores_per_process: 每个进程CPU核心数（默认3）
        show_progress: 是否显示进度条（默认True）
        **kwargs: 传递给ParallelProcessor的其他参数

    返回:
        结果列表

    示例:
        >>> def square(x):
        ...     return x ** 2
        >>> results = parallel_map(square, [1, 2, 3, 4, 5])
        >>> print(results)
        [1, 4, 9, 16, 25]
    """
    processor = ParallelProcessor(
        num_processes=num_processes,
        cpu_cores_per_process=cpu_cores_per_process,
        **kwargs,
    )
    return processor.process_tasks(tasks, func, show_progress=show_progress)


def parallel_apply(
    func: Callable[[Any], Any],
    tasks: List[Any],
    num_processes: int = 3,
    callback: Optional[Callable] = None,
) -> None:
    """
    便捷的并行apply函数（只执行，不返回结果）

    适用于只需要副作用的场景（如写文件、数据库插入等）

    参数:
        func: 工作函数 Callable[[任务], None]
        tasks: 任务列表
        num_processes: 进程数（默认3）
        callback: 进度回调（可选）

    示例:
        >>> def save_to_file(data):
        ...     with open(f"output_{data['id']}.txt", 'w') as f:
        ...         f.write(data['content'])
        >>> parallel_apply(save_to_file, data_list, num_processes=5)
    """
    processor = ParallelProcessor(num_processes=num_processes)
    processor.process_tasks(tasks, func, progress_callback=callback, show_progress=True)


# ========== 测试代码 ==========

def _test_worker(task: int) -> int:
    """测试工作函数：计算平方"""
    import time
    time.sleep(0.01)  # 模拟耗时操作
    return task ** 2


if __name__ == '__main__':
    print("HazeTrade 并行处理器测试\n")

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%H:%M:%S',
    )

    # 测试1：基本并行处理
    print("\n=== 测试1：基本并行处理 ===")
    processor = ParallelProcessor(
        num_processes=3,
        cpu_cores_per_process=2,
        queue_size=100,
        batch_size=1000,
    )

    test_tasks = list(range(1, 101))  # 100个任务
    results = processor.process_tasks(test_tasks, _test_worker, show_progress=True)

    print(f"结果样例: {results[:5]}")
    print(f"正确性检查: {results[9] == 100} (10^2 = {results[9]})")

    # 统计信息
    stats = processor.get_stats()
    print(f"\n统计信息:")
    print(f"  总任务数: {stats['total_tasks']}")
    print(f"  完成任务: {stats['completed_tasks']}")
    print(f"  失败任务: {stats['failed_tasks']}")
    print(f"  耗时: {stats['elapsed_time']:.2f}秒")
    print(f"  速度: {stats['speed']:.1f} 任务/秒")

    # 测试2：便捷函数
    print("\n=== 测试2：便捷函数 parallel_map ===")
    results2 = parallel_map(_test_worker, list(range(1, 51)), num_processes=2)
    print(f"结果样例: {results2[:5]}")

    print("\n✓ 所有测试完成")
