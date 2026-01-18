# HazeTrade 详细进度监控模块

## 概述

`progress_monitor.py` 是 HazeTrade 系统的核心可视化监控模块，提供**企业级训练过程可视化**，满足用户"非常清晰细节的日志和进度条，真实反馈"的核心需求。

## 核心功能

### 1. 多层级进度条
- **Epoch Progress**：总体训练进度（1-100 epochs）
- **Batch Progress**：当前Epoch内的Batch进度
- **Sample Progress**：总体样本处理进度（实时统计）

每个进度条包含：
- 旋转动画（表示系统运行中）
- 百分比显示
- 已用时间（Time Elapsed）
- 预估剩余时间（ETA）

### 2. 实时训练指标表格
动态显示：
- Train Loss / Val Loss
- Train Accuracy / Val Accuracy（分类任务）
- Train MAE / Val MAE（回归任务）
- Sharpe Ratio / Win Rate（金融指标）
- Throughput（样本/秒）

**趋势分析**：自动计算与上一个Batch的对比
- 🟢 ↓ - Loss下降（好）
- 🔴 ↑ - Loss上升（差）
- ⚪ → - 无明显变化

### 3. 系统资源监控Dashboard
实时监控：
- CPU使用率（%）+ 可视化进度条
- 内存使用（GB + %）+ 可视化进度条
- GPU内存使用（MLX Metal统一内存）

针对**M4 Pro Max**优化：
- 16核心CPU监控
- 128GB统一内存追踪
- Metal加速监控（MLX集成）

### 4. 彩色分级日志
- 🔵 DEBUG - 调试信息（开发模式）
- 🔷 INFO - 常规信息（默认）
- 🟡 WARNING - 警告信息
- 🔴 ERROR - 错误信息

每条日志包含：
- 时间戳（精确到秒）
- 日志级别
- 详细消息

### 5. 最终训练摘要
训练结束后自动生成详细报告：
- 总训练时长
- 最终Loss / Accuracy / MAE
- 最佳验证指标（Epoch编号）
- 平均吞吐量
- 金融指标（Sharpe / Win Rate）

## 使用方法

### 基础使用

```python
from haze.utils.progress_monitor import DetailedProgressMonitor

# 1. 创建监控器
monitor = DetailedProgressMonitor(
    total_epochs=100,
    total_batches_per_epoch=200,
    batch_size=32,
    model_name="HazeAI Crypto Predictor (LoRA)",
    log_level="INFO",
)

# 2. 启动训练
monitor.start_training()

# 3. 训练循环
for epoch in range(1, 101):
    monitor.start_epoch(epoch)
    
    for batch in range(1, 201):
        # 执行训练...
        
        # 更新监控器
        metrics = {
            'train_loss': 0.4523,
            'val_loss': 0.5012,
            'train_accuracy': 0.642,
            'val_accuracy': 0.628,
            'train_mae': 0.0118,
            'val_mae': 0.0125,
            'sharpe_ratio': 1.45,
            'win_rate': 0.62,
        }
        monitor.update_batch(epoch, batch, metrics)
    
    # Epoch结束
    val_metrics = {'val_loss': 0.5012, 'val_accuracy': 0.628}
    monitor.end_epoch(epoch, val_metrics=val_metrics)

# 4. 结束训练
monitor.finish_training()
```

### 便捷函数

```python
from haze.utils.progress_monitor import create_training_monitor

# 快速创建标准监控器
monitor = create_training_monitor(
    total_epochs=100,
    total_batches_per_epoch=200,
    batch_size=32,
    model_name="My Model",
)
```

## 核心类与方法

### DetailedProgressMonitor

#### 初始化参数
- `total_epochs: int` - 总Epoch数
- `total_batches_per_epoch: int` - 每个Epoch的Batch数
- `batch_size: int` - 批次大小
- `model_name: str` - 模型名称（显示在标题）
- `log_level: str` - 日志级别（DEBUG/INFO/WARNING/ERROR）
- `history_size: int` - 历史指标保留数量（默认100，用于趋势分析）

#### 核心方法
- `start_training()` - 启动训练监控
- `start_epoch(epoch: int)` - 开始新Epoch
- `update_batch(epoch: int, batch: int, metrics: Dict)` - 更新Batch进度和指标
- `end_epoch(epoch: int, val_metrics: Optional[Dict])` - 结束Epoch
- `finish_training()` - 结束训练，显示Summary
- `show_final_summary()` - 显示最终摘要

#### 私有方法（内部使用）
- `_create_layout()` - 创建Rich Layout布局
- `_create_metrics_table()` - 创建训练指标表格
- `_create_system_dashboard()` - 创建系统资源监控
- `_get_system_resources()` - 获取系统资源
- `_get_trend()` - 计算指标趋势
- `_log()` - 记录日志

### TrainingMetrics (数据类)
存储单次训练步骤的指标：
- Epoch/Batch信息
- Loss指标（train/val）
- 准确率指标（train/val）
- MAE指标（train/val）
- 金融指标（Sharpe/Win Rate/Max Drawdown）
- 性能指标（samples_per_sec）

### SystemResources (数据类)
存储系统资源使用情况：
- CPU使用率（%）
- 内存使用（GB + %）
- GPU内存使用（MLX Metal）

## 依赖项

### 必需依赖
- `rich` >= 14.0 - 终端可视化库
- `psutil` - 系统资源监控（可选，但强烈推荐）
- `mlx` - Apple Silicon GPU监控（可选）

### 安装依赖
```bash
pip install rich psutil
pip install mlx mlx-lm  # 如果使用MLX训练
```

## 性能特性

### 低开销设计
- 进度更新频率：4 FPS（避免过度刷新）
- 历史指标缓冲：最近100条（deque自动管理）
- 非阻塞更新：异步刷新，不影响训练速度

### 内存优化
- 使用 `deque(maxlen=100)` 自动限制历史大小
- 实时指标即用即更新，不累积

### Apple Silicon优化
- 原生支持MLX Metal监控
- 统一内存架构感知
- M4 Pro Max 16核心+128GB内存配置优化

## 输出示例

```
╭──────────────────────────────────────────────────────────────────────────────╮
│ 🧠 HazeAI Crypto Predictor (LoRA) Training Monitor                           │
╰──────────────────────────────────────────────────────────────────────────────╯
╭──────────────────── Progress ─────────────────────╮╭── 📊 Training Metrics ──╮
│ ⠋ Epoch Progress  ━━━━━━━━╸░ 15% 0:03:25 0:05:30  ││  Epoch         15/100   │
│ ⠋ Batch Progress  ━━━━━━╸░░░ 45% 0:00:08 0:00:12  ││  Batch         45/200   │
│ ⠋ Sample Progress ━━━━╸░░░░░ 22% 0:03:25 0:12:15  ││  Train Loss    0.4523 ↓ │
│                                                   ││  Val Loss      0.5012 ↓ │
│                                                   ││  Train Acc     64.2% ↑  │
│                                                   ││  Val Accuracy  62.8% ↑  │
│                                                   ││  Val MAE       0.0118 ↓ │
│                                                   ││  Throughput    245.0/s  │
╰───────────────────────────────────────────────────╯╰─────────────────────────╯
╭─────────────── 💻 System Resources ───────────────╮
│  CPU              ████████░░ 85.2%                │
│  Memory           █████░░░░░ 58.3/128 GB (45.5%)  │
│  GPU Memory       ████░░░░░░ 32.1/128 GB (25.1%)  │
╰───────────────────────────────────────────────────╯

[INFO] 2026-01-18 14:23:45 | Epoch 15/100 | Batch 45/200
[INFO] 2026-01-18 14:23:45 | Train Loss: 0.4523 (↓0.012) | Val Loss: 0.5012
[INFO] 2026-01-18 14:23:45 | Throughput: 245 samples/sec | ETA: 0:05:30
```

## 注意事项

1. **进度更新频率**：`update_batch()` 应在每个Batch结束后调用一次
2. **验证指标**：`val_loss/val_accuracy` 可以为 `None`（仅训练时）
3. **日志级别**：生产环境推荐使用 `INFO`，开发调试使用 `DEBUG`
4. **资源监控**：如果 `psutil` 未安装，系统监控将显示 0%（但不影响训练）
5. **清理资源**：始终在 `try...finally` 中调用 `finish_training()` 确保清理

## 常见问题

### Q: 进度条不更新？
A: 确保在每个Batch后调用 `update_batch()`，且传入正确的 epoch/batch 编号。

### Q: 趋势箭头不显示？
A: 需要至少2个Batch的历史数据，第一个Batch会显示 `→`（无趋势）。

### Q: 系统监控显示0%？
A: 安装 `psutil`：`pip install psutil`

### Q: 如何自定义日志级别？
A: 在初始化时设置 `log_level="DEBUG"` 或 `"WARNING"` 等。

### Q: 能否只显示进度条，不显示指标？
A: 当前版本不支持，但可以修改 `_create_layout()` 方法自定义布局。

## 文件结构

```
haze/utils/
├── progress_monitor.py              # 核心模块（847行）
├── progress_monitor_example.py      # 使用示例
└── PROGRESS_MONITOR_README.md       # 本文档
```

## 作者与维护

- **作者**：HazeTrade Team
- **创建时间**：2026-01-18
- **版本**：1.0.0
- **Python版本**：3.14+
- **Apple Silicon优化**：M4 Pro Max

---

**HazeTrade** - 专业的加密货币量化预测系统
