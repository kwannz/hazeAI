"""
HazeTrade 性能优化工具模块

功能：
1. CPU核心亲和性设置（macOS环境变量控制）
2. 内存监控与激进GC管理
3. orjson序列化加速
4. Numba JIT缓存管理
5. 系统资源监控

作者：HazeTrade Team
创建时间：2026-01-18
"""

import atexit
import gc
import os
import subprocess
import sys
from typing import Any, Dict, Optional

try:
    import orjson
    ORJSON_AVAILABLE = True
except ImportError:
    ORJSON_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


class PerformanceOptimizer:
    """
    性能优化工具集

    提供系统级性能优化功能：
    - CPU多核并行优化
    - 内存管理与GC优化
    - 快速JSON序列化
    - 系统资源监控
    """

    # 类级别的caffeinate进程引用（防止macOS睡眠）
    _caffeinate_process: Optional[subprocess.Popen] = None

    @staticmethod
    def optimize_cpu_settings(cpu_cores: int = 10) -> None:
        """
        设置CPU优化环境变量

        针对M4 Pro Max优化：
        - 16核心CPU（高性能核心 + 高效核心）
        - 设置并行线程数
        - 防止macOS睡眠（保持高性能状态）

        参数:
            cpu_cores: 使用的CPU核心数，默认10
                      - 数据生成推荐：10
                      - 模型训练推荐：16
        """
        # 设置多线程库的并行度
        os.environ['OMP_NUM_THREADS'] = str(cpu_cores)
        os.environ['MKL_NUM_THREADS'] = str(cpu_cores)
        os.environ['OPENBLAS_NUM_THREADS'] = str(cpu_cores)
        os.environ['VECLIB_MAXIMUM_THREADS'] = str(cpu_cores)  # macOS特有
        os.environ['NUMBA_NUM_THREADS'] = str(cpu_cores)

        # MLX特定优化
        os.environ['MLX_NUM_THREADS'] = str(cpu_cores)

        print(f"✓ CPU优化设置完成：{cpu_cores}核心并行")

        # macOS: 防止系统睡眠（保持CPU高性能状态）
        if sys.platform == 'darwin':
            PerformanceOptimizer._prevent_sleep()

    @staticmethod
    def _prevent_sleep() -> None:
        """
        防止macOS睡眠（保持高性能状态）

        使用caffeinate命令防止系统进入睡眠，
        确保训练/数据生成过程中CPU保持满载运行。
        """
        try:
            # 检查是否已经运行了caffeinate
            if PerformanceOptimizer._caffeinate_process is not None:
                return

            # 启动caffeinate进程（跟随当前进程）
            PerformanceOptimizer._caffeinate_process = subprocess.Popen(
                ['caffeinate', '-i', '-w', str(os.getpid())],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print("✓ 已启动caffeinate防止系统睡眠（高性能模式）")
        except FileNotFoundError:
            # 非macOS系统或caffeinate不可用
            pass
        except Exception as e:
            print(f"⚠ caffeinate启动失败: {e}")

    @staticmethod
    def enable_max_performance_mode() -> None:
        """
        启用macOS最大性能模式（风扇最大化）

        ⚠️ 注意：此功能需要sudo权限，会提示用户手动执行命令。

        功能说明：
        1. 禁用低功耗模式（Low Power Mode）
        2. 设置处理器为最大性能
        3. 禁用自动睡眠
        4. 系统会自动提升风扇转速以散热

        使用场景：
        - 长时间高负载计算（数据生成、模型训练）
        - 需要最大CPU性能时
        - 不在意电池续航时
        """
        if sys.platform != 'darwin':
            print("⚠️ 非macOS系统，跳过性能模式设置")
            return

        print("\n" + "=" * 60)
        print("🔥 启用macOS最大性能模式（风扇最大化）")
        print("=" * 60)

        # 检查当前电源设置
        try:
            result = subprocess.run(
                ['pmset', '-g'],
                capture_output=True,
                text=True,
                timeout=5
            )
            print("\n📊 当前电源设置：")
            print(result.stdout)
        except Exception as e:
            print(f"⚠️ 无法读取电源设置: {e}")

        # 提供手动命令说明（需要sudo）
        print("\n🛠️ 要启用最大性能模式，请在终端中运行以下命令：")
        print("─" * 60)
        print("# 1. 禁用低功耗模式（Low Power Mode）")
        print("sudo pmset -a lowpowermode 0")
        print()
        print("# 2. 禁用自动睡眠（保持满载运行）")
        print("sudo pmset -a sleep 0")
        print("sudo pmset -a disksleep 0")
        print("sudo pmset -a displaysleep 0")
        print()
        print("# 3. 禁用PowerNap（防止性能波动）")
        print("sudo pmset -a powernap 0")
        print()
        print("# 4. 设置为最大性能（仅对某些Mac有效）")
        print("sudo pmset -a processorspeed a")
        print("─" * 60)
        print()
        print("💡 提示：")
        print("   - 执行后系统会保持高性能状态，风扇转速会提升")
        print("   - 完成任务后建议恢复默认设置：sudo pmset -a restoredefaults")
        print("   - 笔记本电脑建议连接电源适配器")
        print("=" * 60 + "\n")

        # 尝试自动检测是否已启用高性能模式
        try:
            result = subprocess.run(
                ['pmset', '-g', 'custom'],
                capture_output=True,
                text=True,
                timeout=5
            )
            if 'lowpowermode 0' in result.stdout:
                print("✅ 低功耗模式已禁用（高性能模式已启用）")
            else:
                print("⚠️ 检测到低功耗模式可能仍启用，建议手动执行上述命令")
        except Exception:
            pass

    @staticmethod
    def aggressive_gc(generation: int = 2) -> None:
        """
        激进垃圾回收

        在数据生成/训练的关键节点执行GC，
        及时释放内存，避免OOM。

        参数:
            generation: GC代数
                       - 0: 年轻代（最快）
                       - 1: 中年代
                       - 2: 老年代（最彻底，推荐）
        """
        # 执行多次GC确保彻底清理
        for _ in range(3):
            gc.collect(generation=generation)

    @staticmethod
    def serialize_json(data: Dict[str, Any], use_orjson: bool = True) -> str:
        """
        快速JSON序列化

        优先使用orjson（2-3倍加速），
        降级到标准json库。

        参数:
            data: 要序列化的字典
            use_orjson: 是否使用orjson（默认True）

        返回:
            JSON字符串
        """
        if use_orjson and ORJSON_AVAILABLE:
            # orjson返回bytes，需要decode
            return orjson.dumps(data).decode('utf-8')
        else:
            import json
            return json.dumps(data)

    @staticmethod
    def deserialize_json(json_str: str, use_orjson: bool = True) -> Dict[str, Any]:
        """
        快速JSON反序列化

        参数:
            json_str: JSON字符串
            use_orjson: 是否使用orjson（默认True）

        返回:
            Python字典
        """
        if use_orjson and ORJSON_AVAILABLE:
            return orjson.loads(json_str)
        else:
            import json
            return json.loads(json_str)

    @staticmethod
    def get_system_resources() -> Dict[str, Any]:
        """
        获取系统资源使用情况

        返回:
            资源使用字典，包含：
            - cpu_percent: CPU使用率（%）
            - memory_used_gb: 内存使用量（GB）
            - memory_percent: 内存使用率（%）
            - available_memory_gb: 可用内存（GB）
        """
        if not PSUTIL_AVAILABLE:
            return {
                'cpu_percent': 0.0,
                'memory_used_gb': 0.0,
                'memory_percent': 0.0,
                'available_memory_gb': 0.0,
                'error': 'psutil not available',
            }

        # CPU使用率
        cpu_percent = psutil.cpu_percent(interval=0.1)

        # 内存使用情况
        mem = psutil.virtual_memory()
        memory_used_gb = mem.used / 1e9
        memory_percent = mem.percent
        available_memory_gb = mem.available / 1e9

        return {
            'cpu_percent': cpu_percent,
            'memory_used_gb': memory_used_gb,
            'memory_percent': memory_percent,
            'available_memory_gb': available_memory_gb,
        }

    @staticmethod
    def check_orjson_available() -> bool:
        """
        检查orjson是否可用

        返回:
            True if orjson可用，否则False
        """
        return ORJSON_AVAILABLE

    @staticmethod
    def check_psutil_available() -> bool:
        """
        检查psutil是否可用

        返回:
            True if psutil可用，否则False
        """
        return PSUTIL_AVAILABLE

    @staticmethod
    def print_optimization_status() -> None:
        """
        打印优化状态摘要
        """
        print("\n=== 性能优化状态 ===")
        print(f"orjson加速: {'✓ 已启用' if ORJSON_AVAILABLE else '✗ 未安装（降级到json）'}")
        print(f"psutil监控: {'✓ 已启用' if PSUTIL_AVAILABLE else '✗ 未安装（无系统监控）'}")

        if PSUTIL_AVAILABLE:
            resources = PerformanceOptimizer.get_system_resources()
            print(f"\n当前资源状态:")
            print(f"  CPU使用率:  {resources['cpu_percent']:.1f}%")
            print(f"  内存使用:   {resources['memory_used_gb']:.1f} GB "
                  f"({resources['memory_percent']:.1f}%)")
            print(f"  可用内存:   {resources['available_memory_gb']:.1f} GB")

        print("=" * 30 + "\n")

    @staticmethod
    def cleanup() -> None:
        """
        清理资源（程序退出时自动调用）

        通过atexit自动注册，无需手动调用。
        支持正常退出、异常退出、Ctrl+C等场景。

        清理内容：
        - 停止caffeinate进程（防止资源泄漏）
        - 执行最终GC
        """
        # 停止caffeinate
        if PerformanceOptimizer._caffeinate_process is not None:
            try:
                PerformanceOptimizer._caffeinate_process.terminate()
                PerformanceOptimizer._caffeinate_process.wait(timeout=5)
                print("✓ caffeinate进程已停止")
            except Exception as e:
                print(f"⚠ caffeinate停止失败: {e}")
            finally:
                PerformanceOptimizer._caffeinate_process = None

        # 最终GC
        PerformanceOptimizer.aggressive_gc()


# 模块级便捷函数
def optimize_for_datagen(cpu_cores: int = 10) -> None:
    """
    数据生成专用优化配置

    参数:
        cpu_cores: CPU核心数，默认10
    """
    PerformanceOptimizer.optimize_cpu_settings(cpu_cores=cpu_cores)
    PerformanceOptimizer.print_optimization_status()


def optimize_for_training(cpu_cores: int = 16) -> None:
    """
    模型训练专用优化配置

    参数:
        cpu_cores: CPU核心数，默认16（M4 Pro Max全核心）
    """
    PerformanceOptimizer.optimize_cpu_settings(cpu_cores=cpu_cores)
    PerformanceOptimizer.print_optimization_status()


if __name__ == '__main__':
    # 测试模块功能
    print("HazeTrade 性能优化工具测试\n")

    # 测试CPU优化
    optimize_for_training(cpu_cores=16)

    # 测试序列化
    test_data = {
        'timestamp': '2026-01-18T14:30:00Z',
        'symbol': 'BTC/USDT:USDT',
        'close': 45123.45,
        'features': [1.23, 4.56, 7.89],
    }

    json_str = PerformanceOptimizer.serialize_json(test_data)
    print(f"序列化测试: {json_str[:50]}...")

    # 测试反序列化
    parsed = PerformanceOptimizer.deserialize_json(json_str)
    print(f"反序列化测试: {parsed['symbol']}")

    # 测试GC
    print("\n执行激进GC...")
    PerformanceOptimizer.aggressive_gc()
    print("✓ GC完成")

    # 清理
    PerformanceOptimizer.cleanup()


# ========================================
# 自动资源清理注册
# ========================================
# 使用atexit确保程序退出时自动清理caffeinate进程
# 无论是正常退出、异常退出还是Ctrl+C，都会执行cleanup
atexit.register(PerformanceOptimizer.cleanup)
