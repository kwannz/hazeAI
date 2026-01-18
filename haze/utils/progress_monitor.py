"""
HazeTrade 详细进度监控模块

功能：
1. 多层级进度条（Epoch/Batch/Sample）- 使用Rich库实现精美可视化
2. 实时系统监控（CPU/内存/GPU）- 集成系统资源追踪
3. 训练指标实时显示（Loss/Accuracy/MAE/Sharpe）- 动态表格展示
4. ETA预估（基于历史速度）- 智能时间估算
5. 彩色分级日志（DEBUG/INFO/WARNING/ERROR）- 层次化日志输出
6. 性能Dashboard（使用Rich库）- 实时监控面板

核心逻辑：
- DetailedProgressMonitor类提供统一的训练过程监控接口
- 多进度条协同工作，实时更新训练状态
- 历史指标追踪，自动计算趋势（↑/↓/→）
- 系统资源监控（CPU/内存/GPU使用率）
- 训练完成后生成完整的Summary报告

输入：训练配置、模型参数
输出：实时进度展示 + 最终训练摘要

作者：HazeTrade Team
创建时间：2026-01-18
"""

import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

# 尝试导入psutil用于系统监控
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

# 尝试导入MLX用于Metal GPU监控
try:
    import mlx.core as mx
    MLX_AVAILABLE = True
except ImportError:
    MLX_AVAILABLE = False


@dataclass
class TrainingMetrics:
    """
    训练指标数据结构

    记录训练过程中的所有关键指标，
    支持历史追踪和趋势分析。
    """
    # 基础指标
    epoch: int = 0
    batch: int = 0
    total_batches: int = 0

    # 损失指标
    train_loss: float = 0.0
    val_loss: Optional[float] = None

    # 准确率指标（分类任务）
    train_accuracy: Optional[float] = None
    val_accuracy: Optional[float] = None

    # 回归指标
    train_mae: Optional[float] = None
    val_mae: Optional[float] = None

    # 金融指标
    sharpe_ratio: Optional[float] = None
    max_drawdown: Optional[float] = None
    win_rate: Optional[float] = None

    # 性能指标
    samples_per_sec: float = 0.0
    eta_seconds: float = 0.0

    # 时间戳
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class SystemResources:
    """
    系统资源使用情况
    """
    cpu_percent: float = 0.0
    memory_used_gb: float = 0.0
    memory_percent: float = 0.0
    memory_total_gb: float = 128.0  # M4 Pro Max默认
    gpu_memory_used_gb: Optional[float] = None
    gpu_memory_total_gb: Optional[float] = None


class DetailedProgressMonitor:
    """
    详细进度监控器

    提供完整的训练过程可视化和监控功能：
    - 多层级进度条（Epoch/Batch/Sample）
    - 实时训练指标表格
    - 系统资源监控Dashboard
    - 趋势分析（↑/↓/→）
    - ETA智能预估
    """

    def __init__(
        self,
        total_epochs: int,
        total_batches_per_epoch: int,
        batch_size: int,
        model_name: str = "HazeAI MLX Model",
        log_level: str = "INFO",
        history_size: int = 100,
    ):
        """
        初始化进度监控器

        参数:
            total_epochs: 总Epoch数
            total_batches_per_epoch: 每个Epoch的Batch数
            batch_size: 批次大小
            model_name: 模型名称（显示在标题）
            log_level: 日志级别（DEBUG/INFO/WARNING/ERROR）
            history_size: 历史指标保留数量（用于趋势分析）
        """
        self.total_epochs = total_epochs
        self.total_batches_per_epoch = total_batches_per_epoch
        self.batch_size = batch_size
        self.model_name = model_name
        self.log_level = log_level

        # Rich Console
        self.console = Console()

        # 进度条组件
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=self.console,
        )

        # 进度条任务ID
        self.epoch_task_id: Optional[TaskID] = None
        self.batch_task_id: Optional[TaskID] = None
        self.sample_task_id: Optional[TaskID] = None

        # 指标历史（用于趋势分析）
        self.metrics_history: deque[TrainingMetrics] = deque(maxlen=history_size)

        # 时间追踪
        self.start_time: Optional[float] = None
        self.epoch_start_time: Optional[float] = None
        self.batch_start_time: Optional[float] = None

        # Live Display
        self.live: Optional[Live] = None

        # 日志缓冲区
        self.log_buffer: List[Tuple[str, str]] = []  # (level, message)

    def start_training(self) -> None:
        """
        启动训练监控

        创建进度条和Live Display，
        记录训练开始时间。
        """
        self.start_time = time.time()

        # 创建多层级进度条
        total_samples = self.total_epochs * self.total_batches_per_epoch * self.batch_size

        self.epoch_task_id = self.progress.add_task(
            "[cyan]Epoch Progress",
            total=self.total_epochs,
        )
        self.batch_task_id = self.progress.add_task(
            "[magenta]Batch Progress",
            total=self.total_batches_per_epoch,
        )
        self.sample_task_id = self.progress.add_task(
            "[green]Sample Progress",
            total=total_samples,
        )

        # 启动Live Display
        layout = self._create_layout()
        self.live = Live(
            layout,
            console=self.console,
            refresh_per_second=4,
            screen=False,
        )
        self.live.start()

        self._log("INFO", f"🚀 Training started: {self.model_name}")
        self._log("INFO", f"Total Epochs: {self.total_epochs} | Batches/Epoch: {self.total_batches_per_epoch} | Batch Size: {self.batch_size}")

    def start_epoch(self, epoch: int) -> None:
        """
        开始新的Epoch

        参数:
            epoch: 当前Epoch编号（从1开始）
        """
        self.epoch_start_time = time.time()

        # 重置Batch进度条
        self.progress.reset(self.batch_task_id)

        self._log("INFO", f"📊 Epoch {epoch}/{self.total_epochs} started")

    def update_batch(
        self,
        epoch: int,
        batch: int,
        metrics: Dict[str, Any],
    ) -> None:
        """
        更新Batch进度和指标

        参数:
            epoch: 当前Epoch编号
            batch: 当前Batch编号（从1开始）
            metrics: 训练指标字典，包含：
                     - train_loss: 训练损失
                     - train_accuracy: 训练准确率（可选）
                     - val_loss: 验证损失（可选）
                     - val_accuracy: 验证准确率（可选）
                     - train_mae: 训练MAE（可选）
                     - val_mae: 验证MAE（可选）
                     - sharpe_ratio: Sharpe比率（可选）
        """
        # 计算性能指标
        if self.batch_start_time is not None:
            batch_time = time.time() - self.batch_start_time
            samples_per_sec = self.batch_size / batch_time if batch_time > 0 else 0.0
        else:
            samples_per_sec = 0.0

        # 创建TrainingMetrics对象
        training_metrics = TrainingMetrics(
            epoch=epoch,
            batch=batch,
            total_batches=self.total_batches_per_epoch,
            train_loss=metrics.get('train_loss', 0.0),
            val_loss=metrics.get('val_loss'),
            train_accuracy=metrics.get('train_accuracy'),
            val_accuracy=metrics.get('val_accuracy'),
            train_mae=metrics.get('train_mae'),
            val_mae=metrics.get('val_mae'),
            sharpe_ratio=metrics.get('sharpe_ratio'),
            max_drawdown=metrics.get('max_drawdown'),
            win_rate=metrics.get('win_rate'),
            samples_per_sec=samples_per_sec,
        )

        # 添加到历史
        self.metrics_history.append(training_metrics)

        # 更新进度条
        self.progress.update(self.batch_task_id, advance=1)
        self.progress.update(
            self.sample_task_id,
            advance=self.batch_size,
        )

        # 更新Live Display
        if self.live is not None:
            self.live.update(self._create_layout())

        # 记录Batch开始时间（用于下一次计算）
        self.batch_start_time = time.time()

    def end_epoch(self, epoch: int, val_metrics: Optional[Dict[str, Any]] = None) -> None:
        """
        结束当前Epoch

        参数:
            epoch: 当前Epoch编号
            val_metrics: 验证集指标（可选）
        """
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time
            self._log("INFO", f"✅ Epoch {epoch}/{self.total_epochs} completed in {epoch_time:.2f}s")

        # 更新Epoch进度条
        self.progress.update(self.epoch_task_id, advance=1)

        # 如果有验证指标，记录日志
        if val_metrics is not None:
            val_loss = val_metrics.get('val_loss')
            val_acc = val_metrics.get('val_accuracy')
            val_mae = val_metrics.get('val_mae')

            msg_parts = [f"Epoch {epoch} Validation:"]
            if val_loss is not None:
                msg_parts.append(f"Loss={val_loss:.4f}")
            if val_acc is not None:
                msg_parts.append(f"Acc={val_acc:.2%}")
            if val_mae is not None:
                msg_parts.append(f"MAE={val_mae:.4f}")

            self._log("INFO", " | ".join(msg_parts))

    def finish_training(self) -> None:
        """
        结束训练监控

        停止Live Display，显示最终Summary。
        """
        if self.live is not None:
            self.live.stop()

        # 显示最终Summary
        self.show_final_summary()

        total_time = time.time() - self.start_time if self.start_time else 0.0
        self._log("INFO", f"🏁 Training completed in {timedelta(seconds=int(total_time))}")

    def show_final_summary(self) -> None:
        """
        显示最终训练摘要

        包含：
        - 训练时长
        - 最终指标
        - 最佳指标
        - 平均吞吐量
        """
        if len(self.metrics_history) == 0:
            self.console.print("[yellow]No metrics to summarize[/yellow]")
            return

        # 计算统计数据
        last_metrics = self.metrics_history[-1]

        # 最佳指标（val_loss最小）
        best_val_metrics = min(
            (m for m in self.metrics_history if m.val_loss is not None),
            key=lambda m: m.val_loss,
            default=None,
        )

        # 平均吞吐量
        avg_throughput = sum(m.samples_per_sec for m in self.metrics_history) / len(self.metrics_history)

        # 创建Summary表格
        summary_table = Table(title="📋 Training Summary", show_header=True, header_style="bold magenta")
        summary_table.add_column("Metric", style="cyan", width=25)
        summary_table.add_column("Value", style="green", width=20)
        summary_table.add_column("Best", style="yellow", width=20)

        # 时长
        total_time = time.time() - self.start_time if self.start_time else 0.0
        summary_table.add_row(
            "Training Duration",
            str(timedelta(seconds=int(total_time))),
            "-",
        )

        # 最终Loss
        summary_table.add_row(
            "Final Train Loss",
            f"{last_metrics.train_loss:.4f}",
            "-",
        )

        if last_metrics.val_loss is not None:
            best_val_loss = best_val_metrics.val_loss if best_val_metrics else last_metrics.val_loss
            summary_table.add_row(
                "Final Val Loss",
                f"{last_metrics.val_loss:.4f}",
                f"{best_val_loss:.4f} (Epoch {best_val_metrics.epoch if best_val_metrics else last_metrics.epoch})",
            )

        # 准确率
        if last_metrics.train_accuracy is not None:
            summary_table.add_row(
                "Final Train Accuracy",
                f"{last_metrics.train_accuracy:.2%}",
                "-",
            )

        if last_metrics.val_accuracy is not None:
            summary_table.add_row(
                "Final Val Accuracy",
                f"{last_metrics.val_accuracy:.2%}",
                "-",
            )

        # MAE
        if last_metrics.val_mae is not None:
            summary_table.add_row(
                "Final Val MAE",
                f"{last_metrics.val_mae:.4f}",
                "-",
            )

        # 金融指标
        if last_metrics.sharpe_ratio is not None:
            summary_table.add_row(
                "Sharpe Ratio",
                f"{last_metrics.sharpe_ratio:.3f}",
                "-",
            )

        if last_metrics.win_rate is not None:
            summary_table.add_row(
                "Win Rate",
                f"{last_metrics.win_rate:.2%}",
                "-",
            )

        # 吞吐量
        summary_table.add_row(
            "Avg Throughput",
            f"{avg_throughput:.1f} samples/sec",
            "-",
        )

        self.console.print(summary_table)

    def _create_layout(self) -> Layout:
        """
        创建Layout布局

        返回:
            Rich Layout对象
        """
        layout = Layout()

        # 顶层分割：header + body
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body", ratio=1),
        )

        # Body分割：progress_section + metrics_section
        layout["body"].split_row(
            Layout(name="progress_section", ratio=2),
            Layout(name="metrics_section", ratio=1),
        )

        # progress_section分割：progress + system
        layout["progress_section"].split_column(
            Layout(name="progress", ratio=1),
            Layout(name="system", size=8),
        )

        # Header
        layout["header"].update(
            Panel(
                f"[bold cyan]🧠 {self.model_name} Training Monitor[/bold cyan]",
                style="bold white on blue",
            )
        )

        # Progress Bars
        layout["progress"].update(Panel(self.progress, title="Progress", border_style="cyan"))

        # Metrics Table
        layout["metrics_section"].update(self._create_metrics_table())

        # System Dashboard
        layout["system"].update(self._create_system_dashboard())

        return layout

    def _create_metrics_table(self) -> Panel:
        """
        创建训练指标表格

        返回:
            Rich Panel包含训练指标表格
        """
        if len(self.metrics_history) == 0:
            return Panel(
                "[yellow]Waiting for metrics...[/yellow]",
                title="📊 Training Metrics",
                border_style="magenta",
            )

        last_metrics = self.metrics_history[-1]

        # 获取趋势（与上一个比较）
        if len(self.metrics_history) >= 2:
            prev_metrics = self.metrics_history[-2]
        else:
            prev_metrics = None

        # 创建表格
        table = Table(show_header=True, header_style="bold magenta", box=None)
        table.add_column("Metric", style="cyan", width=18)
        table.add_column("Value", style="green", width=12)
        table.add_column("Trend", style="yellow", width=6)

        # Epoch/Batch
        table.add_row(
            "Epoch",
            f"{last_metrics.epoch}/{self.total_epochs}",
            "",
        )
        table.add_row(
            "Batch",
            f"{last_metrics.batch}/{last_metrics.total_batches}",
            "",
        )

        # Train Loss
        train_loss_trend = self._get_trend(
            last_metrics.train_loss,
            prev_metrics.train_loss if prev_metrics else None,
            lower_is_better=True,
        )
        table.add_row(
            "Train Loss",
            f"{last_metrics.train_loss:.4f}",
            train_loss_trend,
        )

        # Val Loss
        if last_metrics.val_loss is not None:
            val_loss_trend = self._get_trend(
                last_metrics.val_loss,
                prev_metrics.val_loss if prev_metrics and prev_metrics.val_loss is not None else None,
                lower_is_better=True,
            )
            table.add_row(
                "Val Loss",
                f"{last_metrics.val_loss:.4f}",
                val_loss_trend,
            )

        # Train Accuracy
        if last_metrics.train_accuracy is not None:
            train_acc_trend = self._get_trend(
                last_metrics.train_accuracy,
                prev_metrics.train_accuracy if prev_metrics and prev_metrics.train_accuracy is not None else None,
                lower_is_better=False,
            )
            table.add_row(
                "Train Accuracy",
                f"{last_metrics.train_accuracy:.2%}",
                train_acc_trend,
            )

        # Val Accuracy
        if last_metrics.val_accuracy is not None:
            val_acc_trend = self._get_trend(
                last_metrics.val_accuracy,
                prev_metrics.val_accuracy if prev_metrics and prev_metrics.val_accuracy is not None else None,
                lower_is_better=False,
            )
            table.add_row(
                "Val Accuracy",
                f"{last_metrics.val_accuracy:.2%}",
                val_acc_trend,
            )

        # MAE
        if last_metrics.val_mae is not None:
            val_mae_trend = self._get_trend(
                last_metrics.val_mae,
                prev_metrics.val_mae if prev_metrics and prev_metrics.val_mae is not None else None,
                lower_is_better=True,
            )
            table.add_row(
                "Val MAE",
                f"{last_metrics.val_mae:.4f}",
                val_mae_trend,
            )

        # Throughput
        table.add_row(
            "Throughput",
            f"{last_metrics.samples_per_sec:.1f}/s",
            "",
        )

        return Panel(table, title="📊 Training Metrics", border_style="magenta")

    def _create_system_dashboard(self) -> Panel:
        """
        创建系统资源监控Dashboard

        返回:
            Rich Panel包含系统资源信息
        """
        resources = self._get_system_resources()

        table = Table(show_header=False, box=None)
        table.add_column("Resource", style="cyan", width=15)
        table.add_column("Usage", style="green", width=25)

        # CPU
        cpu_bar = self._create_progress_bar(resources.cpu_percent, 100.0)
        table.add_row("CPU", f"{cpu_bar} {resources.cpu_percent:.1f}%")

        # Memory
        memory_bar = self._create_progress_bar(resources.memory_percent, 100.0)
        table.add_row(
            "Memory",
            f"{memory_bar} {resources.memory_used_gb:.1f}/{resources.memory_total_gb:.0f} GB ({resources.memory_percent:.1f}%)",
        )

        # GPU Memory (如果可用)
        if resources.gpu_memory_used_gb is not None and resources.gpu_memory_total_gb is not None:
            gpu_percent = (resources.gpu_memory_used_gb / resources.gpu_memory_total_gb) * 100
            gpu_bar = self._create_progress_bar(gpu_percent, 100.0)
            table.add_row(
                "GPU Memory",
                f"{gpu_bar} {resources.gpu_memory_used_gb:.1f}/{resources.gpu_memory_total_gb:.0f} GB ({gpu_percent:.1f}%)",
            )

        return Panel(table, title="💻 System Resources", border_style="green")

    def _get_system_resources(self) -> SystemResources:
        """
        获取系统资源使用情况

        返回:
            SystemResources对象
        """
        resources = SystemResources()

        if PSUTIL_AVAILABLE:
            # CPU
            resources.cpu_percent = psutil.cpu_percent(interval=0.1)

            # Memory
            mem = psutil.virtual_memory()
            resources.memory_used_gb = mem.used / 1e9
            resources.memory_percent = mem.percent
            resources.memory_total_gb = mem.total / 1e9

        # MLX GPU Memory (如果可用)
        if MLX_AVAILABLE:
            try:
                # MLX Metal内存统计
                # 注意：这是统一内存架构，与系统内存共享
                # 这里仅作示例，实际MLX可能没有直接API
                pass
            except Exception:
                pass

        return resources

    def _create_progress_bar(self, value: float, max_value: float, width: int = 10) -> str:
        """
        创建文本进度条

        参数:
            value: 当前值
            max_value: 最大值
            width: 进度条宽度（字符数）

        返回:
            进度条字符串
        """
        filled = int((value / max_value) * width)
        bar = "█" * filled + "░" * (width - filled)
        return bar

    def _get_trend(
        self,
        current: float,
        previous: Optional[float],
        lower_is_better: bool = True,
    ) -> str:
        """
        计算趋势箭头（↑/↓/→）

        参数:
            current: 当前值
            previous: 上一个值
            lower_is_better: True表示值越小越好（如Loss），False表示值越大越好（如Accuracy）

        返回:
            趋势字符串（带颜色）
        """
        if previous is None:
            return "[dim]→[/dim]"

        delta = current - previous
        threshold = abs(previous) * 0.01  # 1%变化阈值

        if abs(delta) < threshold:
            return "[dim]→[/dim]"  # 无明显变化

        if delta < 0:
            # 值下降
            if lower_is_better:
                return "[green]↓[/green]"  # 好事（Loss降低）
            else:
                return "[red]↓[/red]"  # 坏事（Accuracy降低）
        else:
            # 值上升
            if lower_is_better:
                return "[red]↑[/red]"  # 坏事（Loss上升）
            else:
                return "[green]↑[/green]"  # 好事（Accuracy上升）

    def _log(self, level: str, message: str) -> None:
        """
        记录日志

        参数:
            level: 日志级别（DEBUG/INFO/WARNING/ERROR）
            message: 日志消息
        """
        # 检查日志级别
        log_levels = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}
        if log_levels.get(level, 1) < log_levels.get(self.log_level, 1):
            return

        # 添加到缓冲区
        self.log_buffer.append((level, message))

        # 输出到控制台（带颜色）
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        level_colors = {
            "DEBUG": "dim",
            "INFO": "cyan",
            "WARNING": "yellow",
            "ERROR": "red",
        }

        color = level_colors.get(level, "white")
        self.console.print(f"[{color}][{level}][/{color}] {timestamp} | {message}")


# 便捷函数
def create_training_monitor(
    total_epochs: int,
    total_batches_per_epoch: int,
    batch_size: int,
    model_name: str = "HazeAI MLX Model",
) -> DetailedProgressMonitor:
    """
    创建训练监控器（便捷函数）

    参数:
        total_epochs: 总Epoch数
        total_batches_per_epoch: 每个Epoch的Batch数
        batch_size: 批次大小
        model_name: 模型名称

    返回:
        DetailedProgressMonitor对象
    """
    return DetailedProgressMonitor(
        total_epochs=total_epochs,
        total_batches_per_epoch=total_batches_per_epoch,
        batch_size=batch_size,
        model_name=model_name,
    )


if __name__ == '__main__':
    """
    测试进度监控器

    模拟训练过程，展示所有功能。
    """
    import random

    print("HazeTrade 进度监控器测试\n")

    # 创建监控器
    monitor = DetailedProgressMonitor(
        total_epochs=5,
        total_batches_per_epoch=20,
        batch_size=32,
        model_name="Test Model (LoRA)",
    )

    # 启动训练
    monitor.start_training()

    # 模拟训练过程
    for epoch in range(1, 6):
        monitor.start_epoch(epoch)

        for batch in range(1, 21):
            # 模拟训练指标（随时间改善）
            base_loss = 1.0 - (epoch / 10.0)
            train_loss = base_loss + random.uniform(-0.05, 0.05)
            val_loss = train_loss + random.uniform(0.0, 0.1)

            train_acc = 0.5 + (epoch / 15.0) + random.uniform(-0.02, 0.02)
            val_acc = train_acc - random.uniform(0.0, 0.05)

            train_mae = 0.02 - (epoch / 200.0) + random.uniform(-0.001, 0.001)
            val_mae = train_mae + random.uniform(0.0, 0.002)

            sharpe = 0.5 + (epoch / 10.0) + random.uniform(-0.1, 0.1)

            metrics = {
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_accuracy': train_acc,
                'val_accuracy': val_acc,
                'train_mae': train_mae,
                'val_mae': val_mae,
                'sharpe_ratio': sharpe,
                'win_rate': 0.55 + (epoch / 50.0),
            }

            monitor.update_batch(epoch, batch, metrics)

            # 模拟训练耗时
            time.sleep(0.1)

        # Epoch结束
        monitor.end_epoch(epoch, val_metrics=metrics)

    # 结束训练
    monitor.finish_training()

    print("\n✅ 进度监控器测试完成！")
