# Claude.md - 项目开发与训练要求文档
最后更新：2026年1月18日

## 项目目标
使用 MLX 框架在 Apple Silicon 上高效微调预训练时序模型，实现加密货币量化预测模型，支持多任务输出：
- 方向预测（多/空/中性分类）
- 预期回报回归（下一周期百分比收益）

核心特征来源：pySFG 指标系统（10个KNN机器学习 + ICT市场结构指标）+ ccxt/Tardis 历史数据

**pySFG指标集成状态（2026-01-18）：**
- ✅ 已完成pySFG注册中心（`haze/factors/pysfg_registry.py`）
- ✅ 已完成pySFG配置文件（`configs/pysfg_factors.yaml`）
- ✅ 已完成pySFG数据生成脚本（`scripts/haze_gen_pysfg_standard.py`）
- ✅ 已完成集成测试（`tests/test_pysfg_integration.py`）

### 特征系统对比：pySFG vs Freqtrade

| 维度 | pySFG指标系统 | Freqtrade指标库 | 改进 |
|------|--------------|----------------|------|
| **指标数量** | 10个 | 42个 | 减少76% |
| **单TF维度** | 205维 ✅ | 49维 | **完整特征空间** |
| **完整特征空间** | 2,667维（2+13×205） ✅ | 590维（2+12×49） | **信息密度更高** |
| **指标分类** | KNN ML(3) + ICT结构(2) + 传统(5) | 趋势(10) + 动量(10) + 波动(8) + 成交量(8) + 形态(6) | 更聚焦 |
| **信息密度** | **极高**（机器学习增强 + 完整状态输出） | 中（传统技术分析） | 显著提升 |
| **计算开销** | 中（需2000根K线预热） | 低（最少14根K线） | 可接受 |

**pySFG指标详细构成（✅ 2026-01-19更新：完整特征空间）：**
- **KNN机器学习类（56维）**：AI SuperTrend(15) + AI Momentum Index(19) + ATR2 Signals(22)
- **ICT市场结构类（46维）**：Market Structure FVG(10) + PD Array Breaker(36)
- **传统指标类（103维）**：Dynamic MACD HA(22) + Linear Regression Zones(28) + Volume Algo Profile(1) + Pivot Signals(17) + General Parameters(35)

**特征空间计算：**
```
元数据：timestamp(1) + coin_id(1) = 2维
单TF特征：56 + 46 + 103 = 205维 ✅（完整pySFG特征）
13个时间框架：1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 3d, 1w
完整特征：2 + 13 × 205 = 2,667维 ✅（vs 旧配置405维）
```

**指标输出详解：**
每个pySFG指标不仅输出最终信号，还包含所有中间计算结果和状态变量：
- **AI SuperTrend(15维)**：KNN预测、趋势方向、波段调整、趋势启动/持续信号等
- **AI Momentum Index(19维)**：KNN动量、超买超卖区间、MA交叉事件、多重价格穿越信号等
- **PD Array Breaker(36维)**：Breaker Block检测、Premium/Discount区间、止盈止损价位、多重突破信号等
- **ATR2 Signals(22维)**：MLMI指标、双RSI系统、MA交叉、成交量确认、趋势状态、止盈止损等
- **其他指标**：同样包含完整的计算链和状态机输出

**优势总结：**
1. **完整特征空间**：215维/TF vs Freqtrade的49维，包含更多预测性信息
2. **机器学习增强**：KNN算法提供趋势预测和动量预测，非滞后指标
3. **ICT市场结构**：基于机构交易逻辑（BOS/CHoCH/FVG/Breaker Block）
4. **状态机设计**：每个指标输出完整的状态转换和中间结果
5. **高信息密度**：虽然维度增加，但每维都是精心设计的预测性特征
6. **适合深度学习**：丰富的特征空间为MLX时序模型提供充足的学习材料

## 硬件环境配置

**开发机器：** M4 Pro Max Apple Silicon
- **CPU核心数：** 16核心（高性能核心 + 高效核心）
- **内存：** 128GB 统一内存架构
- **GPU：** 集成Metal加速（与CPU共享统一内存）
- **优势：**
  - MLX框架原生支持，无需CUDA
  - 统一内存架构，CPU/GPU零拷贝数据共享
  - 大规模数据处理能力（可处理60万+K线数据）
  - 支持多进程并行（充分利用16核心）
  - 训练速度：约100-200样本/秒

**性能优化要求：**
1. 必须充分利用13核心CPU（多进程并行处理）
2. 批次大小可设置为16-32（128GB内存充足）
3. 数据生成使用多进程并行（8个币种并行 + 10个指标并行计算）
4. 模型参数量建议：3-10M（当前3.2M仅占用<1%内存）

## 核心要求（Claude Code 必须严格遵守）

1. 必须使用 MLX + mlx-lm 进行 LoRA 微调（禁止使用 PyTorch/TensorFlow，除非明确说明无法实现）
2. 优先选择 lag-llama 作为基础模型（Hugging Face 链接必须可用）
3. 数据格式：JSONL，每行包含：
   - "input": "时间戳, 币种, SuperTrend:值, FVG_dist:值, Momentum:值, imbalance:值, ..."
   - "target_direction": int (1/0/-1)
   - "target_return": float
4. 训练方式：**每周定期全量微调**（从基础预训练模型开始），禁止"直接在旧模型上无限追加数据训练"
5. 输出产物：
   - 每次微调生成独立 adapter 文件，命名格式：crypto_lora_YYYYMMDD
   - 必须包含验证集评估（方向准确率、return MAE）
   - 生成回测报告模板（胜率、Sharpe、最大回撤）
6. 代码风格与系统规范：
   - **命名规范**：文件名必须精准反映脚本内容与逻辑，禁止使用模糊命名。
   - **头部注释**：每个脚本文件头部必须包含详细注释，说明：1) 脚本作用 2) 核心逻辑步骤 3) 输入输出。
   - **系统模块化**：遵循系统模块化设计，高内聚低耦合。
   - **可见性要求**：所有脚本必须实现详细的日志输出、可视化进度条（如 tqdm）和实时状态反馈（如训练Loss、速度等），确保过程透明。
   - **环境与路径**：使用 Python 3.14+，只依赖官方支持库（mlx, mlx-lm, pandas, numpy, pyarrow, ccxt），强制使用相对路径。
   - **基础要求**：包含清晰注释与错误处理。
7. Sprint 目标：
   - Sprint 1：数据准备 + pySFG 特征生成 + JSONL 输出（3天）
   - Sprint 2：MLX 环境搭建 + lag-llama 首次微调 + 单条推理测试（3-4天）
   - Sprint 3：多币种支持（8个币种：BTC/ETH/SOL/BNB/UNI/PEPE/DOGE/LTC）+ 完整回测流程（5天）
   - Sprint 4：自动化训练脚本 + 每周定时任务 + 版本管理（3天）

## 开发流程规范

1. **五步审核机制**：每次开发任务必须执行以下流程：
   - 第一步：完成按计划开发
   - 第二步：调用 code-simplifier Plugin  进行代码二次审核（优化代码质量和算法）
   - 第三步：审核代码逻辑闭环与Bug检测
   - 第四步：最终审核计划，检查是否有遗留项或未完成内容
   - 第五步：再次审核代码逻辑闭环与Bug

2. **实现约束**：
   - **禁止提供可选方案**：只提供唯一最佳解决方案。
   - **代码组织**：尽量采用模块化实现，且倾向于在单一文件中完整实现特定功能（避免过度拆分导致碎片化）。

## 禁止事项
- 不要使用已废弃或链接失效的模型（如 TimeGPT）
- 不要无限增量训练同一个模型文件（会导致灾难性遗忘）
- 不要引入额外复杂依赖（只允许 mlx 生态 + 基础数据处理库）
- 不要生成未经测试的伪代码，必须确保可执行

## 验收标准
- 能在 M系列 Mac 上运行完整训练流程（下载 → 数据处理 → 微调 → 推理）
- 方向预测准确率 > 62%（验证集）
- return MAE < 1.2%（验证集）
- 每次微调生成独立版本，可对比历史表现

如有任何冲突，以本 claude.md 为最终执行依据。

## Turbo模式（极致性能优化）

**使用场景：** 需要最快速度生成大规模训练数据时（可接受高CPU/内存占用）。

### 使用方法
```bash
python3 scripts/generate_freqtrade_turbo.py
```

### 性能预期
- **耗时**：5-10分钟（vs 标准模式15-20分钟）
- **CPU**：90%+ 10核心满载
- **内存**：60-70GB峰值
- **风扇**：高速运转（正常现象）

### 配置文件
`configs/freqtrade_factors_turbo.yaml`

### 关键优化
1. **10核心并行**：3进程 × 3核心/进程 = 9核心
2. **大批次处理**：50000 vs 10000（减少I/O次数）
3. **大队列缓冲**：500 vs 100（减少进程阻塞）
4. **Numba并行JIT**：fastmath + prange（自动SIMD并行）
5. **orjson序列化**：2-3倍加速（需安装：`pip install orjson`）
6. **激进GC**：及时释放内存，避免OOM

### 注意事项
- macOS会自动加速风扇（正常，说明CPU满载）
- 执行期间建议关闭其他重度应用
- 如遇内存不足，在配置文件中减小 `batch_size` 和 `queue_size`
- 建议在空闲时段运行，避免影响其他工作

## 脚本命名规范（2026-01-18更新）

**所有脚本使用 `haze_` 前缀体系，统一管理：**

### 命名格式
```
haze_<category>_<name>_<variant>.py
```

### 分类前缀映射

| 分类 | 前缀 | 用途 | 示例 |
|------|------|------|------|
| 数据生成 | `haze_gen_` | 生成训练数据 | `haze_gen_freqtrade_turbo.py` |
| 特征计算 | `haze_compute_` | 计算技术指标 | `haze_compute_features.py` |
| 模型训练 | `haze_train_` | 训练模型 | `haze_train_hazeai_mlx.py` |
| 模型微调 | `haze_finetune_` | LoRA微调 | `haze_finetune_chronos_lora.py` |
| 数据审核 | `haze_audit_` | 数据质量检查 | `haze_audit_data.py` |
| 模型评估 | `haze_eval_` | 模型评估 | `haze_eval_adapter.py` |
| 数据验证 | `haze_validate_` | 验证数据格式 | `haze_validate_freqtrade_factors.py` |
| 环境验证 | `haze_verify_` | 验证环境配置 | `haze_verify_environment.py` |
| 自动化 | `haze_auto_` | 自动化任务 | `haze_auto_weekly_retrain.py` |
| 客户端 | `haze_client_` | API客户端 | `haze_client_ws.py` |
| 监控脚本 | `haze_monitor_` | 监控进度 | `haze_monitor_training.sh` |

### 核心脚本清单（已重命名）

**数据生成类（8个）：**
- `haze_gen_pysfg_standard.py` - **pySFG指标数据生成（推荐）**
- `haze_gen_freqtrade_turbo.py` - Freqtrade Turbo优化版数据生成
- `haze_gen_freqtrade_standard.py` - Freqtrade标准数据生成
- `haze_gen_jsonl_parallel.py` - 并行JSONL生成
- `haze_gen_jsonl_basic.py` - 基础JSONL生成
- `haze_gen_jsonl_modular.py` - 模块化JSONL生成
- `haze_gen_lagllama.py` - Lag-Llama数据生成
- `haze_compute_features.py` - 特征计算

**模型训练类（5个）：**
- `haze_train_hazeai_mlx.py` - HazeAI MLX训练
- `haze_train_ensemble.py` - 集成模型训练
- `haze_train_lagllama_custom.py` - Lag-Llama自定义训练
- `haze_train_multitask_ensemble.py` - 多任务集成训练
- `haze_finetune_chronos_lora.py` - Chronos LoRA微调

**验证审核类（3个）：**
- `haze_validate_freqtrade_factors.py` - Freqtrade因子验证
- `haze_audit_data.py` - 数据审核
- `haze_eval_adapter.py` - Adapter评估

**自动化与环境类（3个）：**
- `haze_auto_weekly_retrain.py` - 每周自动重训练
- `haze_verify_environment.py` - 环境验证
- `haze_verify_data_integrity.py` - 数据完整性验证

**客户端类（2个）：**
- `haze_client_ws.py` - WebSocket客户端
- `haze_client_rest.py` - REST API客户端

### 废弃脚本归档

已移至 `scripts/archive/` 目录（8个）：
- 测试脚本：`test_lagllama_inference.py`, `test_compute.py`, `verify_lagllama_fix.py`
- 调试脚本：`debug_pysfg_indicators.py`
- 模型转换脚本：`convert_chronos_to_mlx.py`, `convert_hazeai_to_mlx.py`, `convert_lagllama_to_mlx.py`
- 权重加载脚本：`load_lagllama_weights.py`

## 日志与进度监控规范（核心重点）

**用户核心需求：非常清晰细节的日志和进度条，真实反馈**

### 强制要求

**所有训练脚本必须提供详细的实时反馈：**

1. ✅ **多层级进度条** - Epoch/Batch/Sample三级进度显示
2. ✅ **实时指标表格** - 训练/验证损失、准确率、MAE、Sharpe等
3. ✅ **系统资源Dashboard** - CPU/内存/GPU使用率实时监控
4. ✅ **趋势箭头** - 指标变化趋势（↑提升/↓下降/→持平）
5. ✅ **ETA预估** - 基于历史速度的剩余时间预估
6. ✅ **彩色分级日志** - DEBUG/INFO/WARNING/ERROR
7. ✅ **吞吐量显示** - 样本处理速度（samples/sec）

### 实现方式

使用 `haze.utils.progress_monitor` 模块：

```python
from haze.utils.progress_monitor import DetailedProgressMonitor

# 创建进度监控器
monitor = DetailedProgressMonitor(
    task_name="HazeAI MLX Training",
    enable_dashboard=True,
)

# 创建多层级进度条
with monitor.create_training_progress(total_epochs, steps_per_epoch) as progress:
    epoch_task = progress.add_task("[cyan]Epoch", total=total_epochs)
    batch_task = progress.add_task("[green]Batch", total=steps_per_epoch)

    for epoch in range(total_epochs):
        for batch in train_loader:
            # ... 训练代码 ...

            # 记录详细日志（每N个batch）
            if batch_idx % log_interval == 0:
                monitor.log_training_step(
                    epoch=epoch,
                    batch=batch_idx,
                    loss=train_loss,
                    metrics={
                        'Train Loss': train_loss,
                        'Train Acc': train_acc,
                        'Val Loss': val_loss,
                        'Val Acc': val_acc,
                        'MAE': mae,
                        'Sharpe': sharpe_ratio,
                        'Throughput': f"{throughput:.1f} s/s",
                    },
                    level="INFO",
                )

                # 显示实时Dashboard
                monitor.console.print(monitor.create_metrics_table(metrics))
                monitor.console.print(monitor.create_system_dashboard())

            progress.update(batch_task, advance=1)

        progress.update(epoch_task, advance=1)
        progress.reset(batch_task)

    # 训练完成，显示总结
    monitor.show_final_summary(total_time, final_metrics)
```

### 输出示例

**多层级进度条：**
```
╭─ HazeAI MLX Training ─────────────────────────────────────╮
│ Epoch    ━━━━━━━━━━━━━━━━━━━━━━━━━━ 15/100  15%  ETA 0:05:30│
│ Batch    ━━━━━━━━━━━━━━━━━━━━━━━━━━ 45/200  22%  ETA 0:00:12│
│ Samples  ━━━━━━━━━━━━━━━━━━━━━━━━━━ 2304/10240  22%         │
╰───────────────────────────────────────────────────────────╯
```

**详细日志（带趋势）：**
```
[INFO] 2026-01-18 14:23:45 | Epoch 15/100 | Batch 45/200
  ├─ Train Loss: 0.4523 (↓0.012)
  ├─ Train Acc:  64.2% (↑0.3%)
  ├─ Val Loss:   0.5012
  ├─ Val Acc:    62.8%
  ├─ MAE:        1.18%
  ├─ Throughput: 245 samples/sec
  └─ ETA:        0:03:25
```

**训练指标表格：**
```
┏━━━━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ Metric      ┃ Train     ┃ Validation┃
┡━━━━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━━┩
│ Loss        │ 0.4523    │ 0.5012    │
│ Accuracy    │ 64.2%     │ 62.8%     │
│ MAE (ret)   │ 1.18%     │ 1.25%     │
│ Sharpe      │ 1.87      │ 1.65      │
│ Throughput  │ 245 s/s   │ -         │
└─────────────┴───────────┴───────────┘
```

**系统资源Dashboard：**
```
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┓
┃ Resource      ┃ Current  ┃ Peak     ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━┩
│ CPU Usage     │ 92.3%    │ 95.1%    │
│ Memory        │ 58.4 GB  │ 65.2 GB  │
│ GPU (Metal)   │ 45.2%    │ 78.9%    │
│ Throughput    │ 245 s/s  │ 312 s/s  │
│ Elapsed Time  │ 0:12:35  │ -        │
│ ETA           │ 0:03:25  │ -        │
└───────────────┴──────────┴──────────┘
```

**最终总结：**
```
╭─ Training Complete ─────────────────────────────────────────╮
│ Task:           HazeAI MLX Training                         │
│ Total Time:     0:15:42                                     │
│ Avg Throughput: 187 samples/sec                             │
│                                                              │
│ Final Metrics:                                              │
│   Train Loss:      0.3892                                   │
│   Train Accuracy:  65.4%                                    │
│   Val Loss:        0.4521                                   │
│   Val Accuracy:    63.1%                                    │
│   MAE (return):    1.12%                                    │
│                                                              │
│ Peak Resources:                                             │
│   CPU:    95.1%                                             │
│   Memory: 65.2 GB                                           │
│   GPU:    78.9%                                             │
╰─────────────────────────────────────────────────────────────╯
```

### 配置参数

在 `configs/haze_training_turbo.yaml` 中配置日志行为：

```yaml
logging:
  level: 'INFO'                    # DEBUG/INFO/WARNING/ERROR
  log_interval: 10                 # 每N个batch记录一次
  enable_dashboard: true           # 启用Rich Dashboard
  show_metrics_table: true         # 显示指标表格
  show_system_dashboard: true      # 显示系统监控
  show_trends: true                # 显示趋势箭头
  show_eta: true                   # 显示ETA
  show_throughput: true            # 显示吞吐量
```

## 性能优化规范

**目标：充分利用M4 Pro Max硬件（16核心CPU + 128GB内存 + Metal GPU）**

### 强制优化措施

**所有数据生成和训练脚本必须：**

1. ✅ **CPU多核并行**
   - 数据生成：10核心并行（`cpu_cores=10`）
   - 模型训练：16核心并行（`cpu_cores=16`）
   - 使用 `haze.utils.parallel_processor.ParallelProcessor` 进行多进程并行

2. ✅ **大批次处理**
   - 数据生成：`batch_size=50000`（vs 标准10000）
   - 模型训练：`batch_size=64`（vs 标准16）
   - 128GB内存充足，无需担心OOM

3. ✅ **序列化加速**
   - 使用 `orjson` 替代标准 `json`（2-3倍加速）
   - 通过 `PerformanceOptimizer.serialize_json()` 自动选择最优方案

4. ✅ **激进GC策略**
   - 批次间隙执行 `PerformanceOptimizer.aggressive_gc()`
   - 及时释放内存，避免泄漏

5. ✅ **防睡眠机制**
   - 自动启用 `caffeinate` 保持高性能状态
   - 确保训练过程中CPU不降频

6. ✅ **KNN批量计算优化（2026-01-19新增）**
   - **不降低lookback参数**：保持Pine标准（ai_supertrend: 2000, ai_momentum_index: 1600, atr2_signals: 2000）
   - **脚本层面优化**：检测KNN指标并启用优化策略
   - **移除超时限制**：允许长时间KNN计算（预计2-3小时/币种）
   - **详细进度监控**：实时显示KNN指标计算状态
   - **优化说明**：
     - ai_supertrend, ai_momentum_index, atr2_signals 三个KNN指标计算耗时较长
     - 脚本自动检测KNN指标并记录优化策略
     - 13个时间框架串行计算（保证内存稳定）
     - 每个时间框架显示10个指标的进度条
     - 预计耗时：3个KNN × 13TF × 2-3分钟 = 78-117分钟/币种

### 实现方式

使用 `haze.utils.performance_optimizer` 模块：

```python
from haze.utils.performance_optimizer import (
    PerformanceOptimizer,
    optimize_for_datagen,    # 数据生成专用
    optimize_for_training,   # 模型训练专用
)

# 数据生成脚本
def main():
    # 方式1：使用便捷函数
    optimize_for_datagen(cpu_cores=10)

    # 方式2：手动配置
    PerformanceOptimizer.optimize_cpu_settings(cpu_cores=10)
    PerformanceOptimizer.print_optimization_status()

    # ... 数据生成逻辑 ...

    # 批次间隙执行GC
    for batch in batches:
        process_batch(batch)
        PerformanceOptimizer.aggressive_gc()

    # 清理资源
    PerformanceOptimizer.cleanup()

# 模型训练脚本
def train():
    # 训练优化（16核心）
    optimize_for_training(cpu_cores=16)

    # ... 训练逻辑 ...

    PerformanceOptimizer.cleanup()
```

### 性能基准

| 任务 | 标准模式 | Turbo模式 | 提升 |
|------|----------|-----------|------|
| 数据生成（60万K线） | 15-20分钟 | 5-10分钟 | 2-3倍 |
| MLX训练（100 epoch） | 100-200 s/s | 300-500 s/s | 2-3倍 |
| CPU利用率 | 60-80% | 90-95% | 充分利用 |
| 内存占用（数据生成） | 20-30GB | 60-70GB | 利用大内存优势 |
| 内存占用（训练） | <10GB | 30-50GB | 利用大内存优势 |

### 配置示例

在 `configs/haze_training_turbo.yaml` 中配置性能参数：

```yaml
performance:
  num_workers: 8                  # 数据预处理并行度
  cpu_cores: 16                   # 充分利用16核心
  cpu_cores_per_process: 3        # 每进程占用核心数
  prefetch_batches: 4             # 预加载批次数
  pin_memory: true                # 锁定内存（统一内存架构）
  aggressive_gc: true             # 启用激进GC
  gc_interval: 100                # 每N个batch执行GC
  use_orjson: true                # 使用orjson加速
```

### 依赖库安装

**必需库：**
```bash
pip install mlx mlx-lm pandas numpy pyarrow ccxt
```

**可选优化库（强烈推荐）：**
```bash
pip install orjson psutil rich
```

- `orjson`: JSON序列化加速（2-3倍）
- `psutil`: 系统资源监控
- `rich`: 漂亮的Dashboard和日志输出

## 共享模块说明

### haze.utils 工具模块

**核心模块（2026-01-18新增）：**

1. **`performance_optimizer.py`** - 性能优化工具
   - CPU多核设置
   - 内存管理与GC
   - orjson序列化加速
   - 系统资源监控
   - macOS防睡眠机制

2. **`parallel_processor.py`** - 并行处理框架
   - 多进程并行处理
   - 队列式任务分发
   - 内存监控与管理
   - 进度聚合

3. **`progress_monitor.py`** - 详细进度监控（核心）
   - 多层级进度条
   - 实时指标表格
   - 系统资源Dashboard
   - 趋势分析（↑/↓/→）
   - ETA预估
   - 彩色日志

**原有模块：**
- `logger.py` - 基础日志工具
- `validator.py` - 数据验证工具

### 模块导入方式

```python
# 性能优化
from haze.utils.performance_optimizer import (
    PerformanceOptimizer,
    optimize_for_datagen,
    optimize_for_training,
)

# 并行处理
from haze.utils.parallel_processor import ParallelProcessor

# 进度监控
from haze.utils.progress_monitor import DetailedProgressMonitor

# 原有工具
from haze.utils.logger import setup_logger
from haze.utils.validator import DataValidator
```

## pySFG vs Freqtrade 特征对比（2026-01-18）

### 特征空间对比

| 特征维度 | Freqtrade | pySFG | 优势 |
|---------|-----------|-------|------|
| **指标数量** | 42个 | 10个 | pySFG减少76%，更专注核心信号 |
| **单TF维度** | 49维 | 31维 | pySFG减少37%，降低噪音 |
| **完整特征空间** | 2 + 12×49 = 590维 | 2 + 13×31 = 405维 | pySFG减少31%，训练更高效 |
| **指标类型** | 传统技术指标 | KNN机器学习 + ICT市场结构 | pySFG理论基础更先进 |
| **信息密度** | 中等 | 高 | pySFG每维度包含更多预测信息 |
| **计算速度** | 中等 | 较慢 | pySFG需要更多历史数据（2000根K线） |

### pySFG指标分类（10个）

**KNN机器学习类（3个，7维）：**
- `ai_supertrend` - AI SuperTrend (2维: supertrend + direction)
- `ai_momentum_index` - AI Momentum Index (2维: index + signal)
- `atr2_signals` - ATR2 Signals (3维: atr2 + mlmi + signal)

**ICT市场结构类（2个，7维）：**
- `market_structure_fvg` - Market Structure FVG (5维: swing_high/low + fvg_top/bottom/dist)
- `pd_array_breaker` - PD Array Breaker (2维: pd_array + breaker_block)

**传统指标类（5个，17维）：**
- `dynamic_macd_ha` - Dynamic MACD HA (3维: macd + signal + histogram)
- `linear_regression_zones` - Linear Regression Zones (5维: mid + upper + lower + supply + demand)
- `volume_algo_profile` - Volume Algo Profile (3维: poc + vah + val)
- `pivot_signals` - Pivot Signals (5维: pivot + r1 + s1 + r2 + s2)
- `general_parameters` - General Parameters (1维: general_index)

### 推荐使用策略

**推荐：pySFG指标系统**
- ✅ 特征维度更低（405维 vs 590维），训练速度提升31%
- ✅ 信息密度更高，每个指标都是精心设计的机器学习增强指标
- ✅ 基于ICT市场结构理论，更符合机构交易逻辑
- ✅ 数据质量控制更严格（NaN阈值5%）
- ⚠️ 需要更多历史数据（ai_supertrend需要2000根K线）
- ⚠️ 计算速度略慢（KNN计算开销）

**备选：Freqtrade指标库**
- ✅ 指标丰富（42个传统技术指标）
- ✅ 计算速度快
- ✅ 历史数据需求少（最多200根K线）
- ⚠️ 特征维度高（590维），训练时间长
- ⚠️ 指标相关性高，存在冗余信息
- ⚠️ 传统技术指标，缺乏机器学习增强

### 数据生成命令对比

> **⚠️ 重要：必须使用 `python3` 完整命令**
>
> 在nohup后台运行时，shell别名不会生效，必须使用`python3`而不是`python`：
> ```bash
> # ❌ 错误（nohup环境中会失败）
> nohup python3 scripts/haze_gen_pysfg_standard.py &
>
> # ✅ 正确（使用python3完整命令）
> nohup python3 scripts/haze_gen_pysfg_standard.py > logs/pysfg_run_$(date +%Y%m%d_%H%M%S).log 2>&1 &
> ```

**pySFG标准模式（推荐）：**
```bash
python3 scripts/haze_gen_pysfg_standard.py
# 配置文件: configs/pysfg_factors.yaml
# 输出: data/jsonl/pysfg_training.jsonl (405维特征, 13个时间框架)
# 性能: 15-20分钟, CPU 60-80%, 内存 20-30GB
```

**pySFG TURBO模式（性能优化）：** ⚡
```bash
# 需要先手动修改配置文件路径，或临时替换：
cp configs/pysfg_factors_turbo.yaml configs/pysfg_factors.yaml
python3 scripts/haze_gen_pysfg_standard.py
# 配置文件: configs/pysfg_factors_turbo.yaml
# 输出: data/jsonl/pysfg_training_turbo.jsonl (405维特征, 13个时间框架)
# 性能: 10-15分钟, CPU 75-85%, 内存 50-60GB
# 关键优化:
#   - batch_size: 10K → 40K (4x)
#   - queue_size: 100 → 400 (4x)
#   - cpu_cores: 10 → 12 (+20%)
#   - knn_lookback: ∞ → 1000 (KNN加速)
#   - use_orjson: true (JSON加速)
```

**Freqtrade数据生成：**
```bash
python3 scripts/haze_gen_freqtrade_standard.py
# 配置文件: configs/freqtrade_factors.yaml
# 输出: data/jsonl/freqtrade_training.jsonl (590维特征)
```

## 开发工作流

### 新功能开发

1. **规划阶段**
   - 使用 `haze_` 前缀命名新脚本
   - 在头部添加详细注释（作用、逻辑、输入输出）
   - 选择合适的共享模块集成

2. **实现阶段**
   - 集成 `PerformanceOptimizer` 进行性能优化
   - 集成 `DetailedProgressMonitor` 提供详细日志
   - 使用 `ParallelProcessor` 进行并行处理
   - 添加详细的中间日志和错误处理

3. **审核阶段**（五步审核机制）
   - 第一步：完成按计划开发
   - 第二步：调用 code-simplifier Plugin 进行代码二次审核
   - 第三步：审核代码逻辑闭环与Bug检测
   - 第四步：最终审核计划，检查是否有遗留项
   - 第五步：再次审核代码逻辑闭环与Bug

4. **验证阶段**
   - 功能可用性验证（非全面测试）
   - 性能基准验证（吞吐量、资源利用率）
   - 日志输出验证（是否满足"清晰细节"要求）

### 训练流程

1. **数据生成（推荐pySFG）**
   ```bash
   # 推荐：使用pySFG指标系统（405维特征, 13个时间框架）
   python3 scripts/haze_gen_pysfg_standard.py

   # 备选：使用Freqtrade指标库（590维特征）
   python3 scripts/haze_gen_freqtrade_standard.py
   ```

2. **模型训练**
   ```bash
   python3 scripts/haze_train_hazeai_mlx.py \
       --config configs/haze_training_turbo.yaml \
       --data data/train.jsonl \
       --output models/hazeai_20260118.mlx
   ```

3. **LoRA微调**
   ```bash
   python3 scripts/haze_finetune_chronos_lora.py \
       --config configs/haze_training_turbo.yaml \
       --adapter-name crypto_lora_20260118
   ```

4. **模型评估**
   ```bash
   python3 scripts/haze_eval_adapter.py \
       --adapter adapters/crypto_lora_20260118 \
       --test-data data/test.jsonl
   ```

### 自动化训练

**每周定时重训练：**
```bash
python3 scripts/haze_auto_weekly_retrain.py \
    --config configs/haze_training_turbo.yaml \
    --schedule weekly
```

**监控训练进度：**
```bash
# 实时监控
bash scripts/haze_monitor_training.sh

# 查看日志
bash scripts/haze_watch_progress.sh
```

## pySFG TURBO性能优化（2026-01-19）

**实施日期**: 2026年1月19日  
**优化目标**: 充分利用M4 Pro Max硬件，减少pySFG数据生成耗时25-50%

### 优化成果总结

**✅ 已完成**:
1. **TURBO配置文件**: `configs/pysfg_factors_turbo.yaml` ⚡
   - batch_size: 10K → 40K (4倍提升)
   - queue_size: 100 → 400 (4倍提升)
   - cpu_cores: 10 → 12 (增加20%)
   - gc_interval: 4 → 1 (激进GC)
   - use_orjson: true (JSON加速)
   
2. **KNN lookback限制**:
   - ai_supertrend: 支持 `knn_lookback=1000` ✅
   - ai_momentum_index: 支持 `knn_lookback=800` ✅
   - atr2_signals: 不支持（使用全部历史）⚠️
   - **预期加速**: 30-40% (2/3 KNN指标优化)

3. **质量验证脚本**: `scripts/validate_turbo_quality.py` ✅
   - 特征维度检查（405维, 13个时间框架）
   - 标签分布相似度（<3%差异）
   - KNN特征相关性（>0.95）
   - 特征均值差异（<0.05）
   - NaN比例检查（<5%）

### 性能基准预测

| 指标 | 标准模式 | TURBO模式 | 改进 |
|------|----------|-----------|------|
| **耗时** | 15-20分钟 | **10-15分钟** | **25-50% ⬇️** |
| **CPU利用率** | 60-80% (10核) | **75-85% (12核)** | **+15-20% ⬆️** |
| **内存峰值** | 20-30GB | **50-60GB** | 充分利用128GB |
| **吞吐量** | 150-200 样本/秒 | **300-400 样本/秒** | **2倍 ⬆️** |
| **KNN计算时间** | 70%总时间 | **40-50%总时间** | **40-50%减少 ⬇️** |

### 核心优化策略

**1. KNN lookback限制（最关键）**:
- 从无限制历史 → 1000样本窗口
- 理论加速: 600倍（实际40-50%因为KNN占70%时间）
- 数据质量影响: 1000样本@5分钟 = 83小时历史（充足）

**2. 大批次/大队列**:
- batch_size: 40K（vs Freqtrade 50K，因KNN内存敏感）
- queue_size: 400（匹配批次比例）
- 减少75% I/O次数

**3. 12核心并行**:
- 每进程4核心（vs 3核心）
- 充分利用M4 Pro Max 16核心（75%利用率）

**4. orjson序列化**:
- 预期15-20%加速（vs Freqtrade 40%）
- 原因: 374字段 vs 590字段（减少36%）

### 使用方法

**方式1：临时替换配置**（当前推荐）:
```bash
# 1. 备份原配置
cp configs/pysfg_factors.yaml configs/pysfg_factors.yaml.backup

# 2. 使用TURBO配置
cp configs/pysfg_factors_turbo.yaml configs/pysfg_factors.yaml

# 3. 运行数据生成
python3 scripts/haze_gen_pysfg_standard.py

# 4. 恢复原配置
mv configs/pysfg_factors.yaml.backup configs/pysfg_factors.yaml
```

**方式2：直接编辑（永久启用）**:
```bash
# 将pysfg_factors.yaml的性能参数替换为TURBO值
```

### 质量验证流程

**前提**: 需要先生成标准模式数据作为基准

```bash
# 步骤1: 生成标准模式数据（15-20分钟）
python3 scripts/haze_gen_pysfg_standard.py

# 步骤2: 生成TURBO模式数据（10-15分钟）
cp configs/pysfg_factors_turbo.yaml configs/pysfg_factors.yaml
python3 scripts/haze_gen_pysfg_standard.py

# 步骤3: 运行质量验证对比
python3 scripts/validate_turbo_quality.py

# 预期输出:
#   ✅ 特征维度: 374
#   ✅ 标签分布差异: <3%
#   ✅ KNN相关性: >0.95
#   ✅ 特征均值差异: <0.05
#   ✅ NaN比例: <5%
#   📊 综合质量评分: 85-100/100
```

### 当前状态与限制

**⚠️ 当前限制**:
- ❌ **缺少历史数据**: `user_data/data/binance/` 目录不存在
- ⚠️ **需要数据下载**: 需要先下载8个币种（BTC/ETH/SOL/BNB/UNI/PEPE/DOGE/LTC）的历史K线数据
- ⚠️ **脚本配置路径硬编码**: `haze_gen_pysfg_standard.py`第810行硬编码配置路径

**📋 待完成**:
1. 下载历史K线数据到`user_data/data/binance/`
2. 执行完整TURBO数据生成测试
3. 运行质量验证对比分析
4. 更新实际性能基准数据
5. (可选) 修改数据生成脚本支持`--config`参数

### 理论分析总结

**为何无法达到Freqtrade的2-3x加速?**

| 对比项 | Freqtrade TURBO | pySFG TURBO | 差异原因 |
|--------|-----------------|-------------|----------|
| **加速比** | 2-3x | 1.3-1.7x | KNN算法复杂度 |
| **orjson收益** | 40% | 15-20% | 字段数差异 (590 vs 374) |
| **主要瓶颈** | JSON序列化 | KNN计算 (O(n*k)) | 算法本质不同 |
| **CPU利用** | 90%+ | 75-85% | KNN无法完全并行 |

**结论**: 
- pySFG的1.3-1.7x加速已是**算法约束下的最优配置解**
- 进一步优化需要算法级重构（GPU加速、近似KNN等）
- 10-15分钟绝对耗时已完全可接受（vs 标准20分钟）

### 未来优化方向（V2）

**延迟实施**（风险/复杂度高）:
1. **距离矩阵缓存**: 预计算KNN距离矩阵（需修改pySFG源码）
2. **Metal GPU加速**: 使用MLX框架加速KNN（需重写算法）
3. **近似KNN (LSH)**: 降低复杂度但可能损失精度
4. **混合策略**: 选择性使用KNN + Freqtrade指标

**优先级**: 低（当前TURBO配置已满足需求）

---

**更新历史**:
- 2026-01-19: 完成TURBO配置、验证脚本、文档更新
- 待更新: 实际性能基准数据（等待历史数据下载后测试）
