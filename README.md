# HazeAI - 加密货币量化预测系统

[![Python](https://img.shields.io/badge/Python-3.14+-blue.svg)](https://www.python.org/)
[![MLX](https://img.shields.io/badge/MLX-Framework-orange.svg)](https://github.com/ml-explore/mlx)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 **Apple MLX** 框架的加密货币量化预测系统，使用 **pySFG 指标系统**进行多任务预测（方向分类 + 回报回归）。

## 🎯 核心特性

### 1. MLX 原生训练框架
- ✅ **Apple Silicon 优化**：充分利用 M4 Pro Max 硬件（16核心 + 128GB统一内存）
- ✅ **零拷贝数据共享**：CPU/GPU 统一内存架构，无需数据迁移
- ✅ **LoRA 微调支持**：高效参数微调，支持 lag-llama 时序模型
- ✅ **多任务输出**：同时预测价格方向（1/0/-1）和预期回报（百分比）

### 2. pySFG 指标系统（推荐）
**特征空间**：374维（2元数据 + 12时间框架 × 31维）

#### 指标分类（10个）
- **KNN机器学习类（3个，7维）**
  - AI SuperTrend (2维: supertrend + direction)
  - AI Momentum Index (2维: index + signal)
  - ATR2 Signals (3维: atr2 + mlmi + signal)

- **ICT市场结构类（2个，7维）**
  - Market Structure FVG (5维: swing_high/low + fvg_top/bottom/dist)
  - PD Array Breaker (2维: pd_array + breaker_block)

- **传统指标类（5个，17维）**
  - Dynamic MACD HA (3维)
  - Linear Regression Zones (5维)
  - Volume Algo Profile (3维)
  - Pivot Signals (5维)
  - General Parameters (1维)

**优势对比 Freqtrade**：
- 特征维度减少 **37%**（374维 vs 590维）
- 信息密度提升（机器学习增强）
- 引入 ICT 市场结构理论（机构交易逻辑）

## 🚀 快速开始

### 环境要求
- **硬件**：Apple Silicon Mac（M1/M2/M3/M4系列）
- **Python**：3.14+
- **内存**：建议 16GB+（训练大模型需要 64GB+）

### 安装依赖
```bash
# 核心依赖
pip install mlx mlx-lm pandas numpy pyarrow ccxt pyyaml

# 性能优化（推荐）
pip install orjson psutil rich tqdm

# pySFG指标系统（子模块）
git submodule update --init --recursive
```

### 数据下载
```bash
# 下载8个币种 × 12个时间框架的历史数据（365天）
python scripts/haze_download_data_with_1w.py

# 预期文件数：8 × 12 = 96个 .feather 文件
# 存储位置：user_data/data/binance/futures/
```

### 数据生成（pySFG）
```bash
# 标准模式（15-20分钟）
python scripts/haze_gen_pysfg_standard.py

# TURBO模式（10-15分钟）- 性能优化
cp configs/pysfg_factors_turbo.yaml configs/pysfg_factors.yaml
python scripts/haze_gen_pysfg_standard.py

# 输出：data/jsonl/pysfg_training.jsonl（374维特征）
```

### 模型训练
```bash
# HazeAI MLX 训练
python scripts/haze_train_hazeai_mlx.py \
    --config configs/haze_training_turbo.yaml \
    --data data/jsonl/pysfg_training.jsonl \
    --output models/hazeai_20260119.mlx

# LoRA 微调（基于 lag-llama）
python scripts/haze_finetune_chronos_lora.py \
    --config configs/haze_training_turbo.yaml \
    --adapter-name crypto_lora_20260119
```

## 📊 系统架构

### 数据流程
```
历史数据下载 → pySFG指标计算 → JSONL数据生成 → MLX模型训练 → LoRA微调 → 推理预测
    ↓              ↓                  ↓               ↓            ↓          ↓
  ccxt/        10个指标          374维特征        HazeAI模型    Adapter    方向+回报
 Binance       12时间框架      标准化[0,1]       3.2M参数      增量权重    多任务输出
```

### 核心模块

#### 1. 数据生成模块（`scripts/haze_gen_*`）
- `haze_gen_pysfg_standard.py` - **pySFG指标数据生成**（推荐）
- `haze_gen_freqtrade_turbo.py` - Freqtrade Turbo优化版
- `haze_gen_jsonl_parallel.py` - 并行JSONL生成

#### 2. 模型训练模块（`scripts/haze_train_*`）
- `haze_train_hazeai_mlx.py` - **HazeAI MLX训练**（主力）
- `haze_finetune_chronos_lora.py` - Chronos LoRA微调
- `haze_train_ensemble.py` - 集成模型训练

#### 3. 验证审核模块（`scripts/haze_validate_*`）
- `haze_validate_freqtrade_factors.py` - Freqtrade因子验证
- `haze_audit_data.py` - 数据质量审核
- `haze_eval_adapter.py` - Adapter性能评估

#### 4. 工具模块（`haze/utils/`）
- `performance_optimizer.py` - 性能优化（CPU多核、内存管理、orjson加速）
- `parallel_processor.py` - 并行处理框架
- `progress_monitor.py` - 详细进度监控（多层级进度条、系统Dashboard）

#### 5. 因子库模块（`haze/factors/`）
- `pysfg_registry.py` - pySFG指标注册中心
- `freqtrade_registry.py` - Freqtrade指标注册中心

## ⚡ 性能优化

### TURBO模式配置
**目标**：充分利用M4 Pro Max硬件（16核心 + 128GB内存）

**关键优化**：
- ✅ **CPU多核并行**：12核心（数据生成）/ 16核心（训练）
- ✅ **大批次处理**：batch_size=70K（vs 标准10K）
- ✅ **大队列缓冲**：queue_size=700（vs 标准100）
- ✅ **orjson序列化**：2-3倍JSON加速
- ✅ **激进GC策略**：及时释放内存，避免OOM
- ✅ **KNN lookback限制**：2000样本（保持Pine Script标准）

**性能基准**（8币种×12时间框架）：
- **耗时**：8-12分钟（vs 标准15-20分钟）
- **CPU利用率**：95%+（12核心满载）
- **内存峰值**：75-80GB（充分利用128GB）
- **吞吐量**：600-800样本/秒（vs 标准150-200）

### 进度监控
所有脚本提供详细的实时反馈：
- ✅ 多层级进度条（Epoch/Batch/Sample）
- ✅ 实时指标表格（Loss、Acc、MAE、Sharpe）
- ✅ 系统资源Dashboard（CPU/内存/GPU使用率）
- ✅ 趋势箭头（↑提升/↓下降/→持平）
- ✅ ETA预估（基于历史速度）

## 📈 模型性能

### 验收标准
- ✅ 方向预测准确率：**> 62%**（验证集）
- ✅ 回报MAE：**< 1.2%**（验证集）
- ✅ Sharpe比率：**> 1.5**（回测）

### 训练策略
**每周定期全量微调**（从基础预训练模型开始）：
- 禁止"直接在旧模型上无限追加数据训练"（避免灾难性遗忘）
- 每次微调生成独立adapter文件，命名格式：`crypto_lora_YYYYMMDD`
- 包含验证集评估和回测报告

## 🛠️ 脚本命名规范

所有脚本使用 `haze_` 前缀体系：

| 分类 | 前缀 | 示例 |
|------|------|------|
| 数据生成 | `haze_gen_` | `haze_gen_pysfg_standard.py` |
| 模型训练 | `haze_train_` | `haze_train_hazeai_mlx.py` |
| 模型微调 | `haze_finetune_` | `haze_finetune_chronos_lora.py` |
| 数据验证 | `haze_validate_` | `haze_validate_freqtrade_factors.py` |
| 数据审核 | `haze_audit_` | `haze_audit_data.py` |
| 进程管理 | `haze_kill_` | `haze_kill_processes.py` |

## 📦 项目结构

```
hazetrade/
├── configs/                    # 配置文件
│   ├── pysfg_factors.yaml     # pySFG指标配置（标准）
│   ├── pysfg_factors_turbo.yaml # pySFG TURBO配置
│   └── haze_training_turbo.yaml # 训练配置
├── scripts/                    # 可执行脚本
│   ├── haze_gen_pysfg_standard.py  # pySFG数据生成
│   ├── haze_train_hazeai_mlx.py    # MLX训练
│   ├── haze_download_data_*.py     # 数据下载
│   └── haze_kill_processes.py      # 进程管理
├── haze/                       # 核心模块
│   ├── utils/                  # 工具模块
│   │   ├── performance_optimizer.py
│   │   ├── parallel_processor.py
│   │   └── progress_monitor.py
│   └── factors/                # 因子库
│       ├── pysfg_registry.py
│       └── freqtrade_registry.py
├── pySFG/                      # pySFG指标库（子模块）
├── data/                       # 数据目录
│   ├── jsonl/                  # 训练数据
│   └── intermediate/           # 中间文件
├── models/                     # 模型文件
├── logs/                       # 日志文件
└── user_data/                  # 历史K线数据
    └── data/binance/futures/
```

## 🔧 配置文件

### pySFG因子配置（`configs/pysfg_factors.yaml`）
```yaml
# 8个币种：BTC/ETH/SOL/BNB/UNI/PEPE/DOGE/LTC
pairs: ['BTC/USDT:USDT', 'ETH/USDT:USDT', ...]

# 12个时间框架
timeframes: ['1m', '3m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '3d']

# 10个pySFG指标
factors:
  knn_ml:          # KNN机器学习类（3个）
  ict_structure:   # ICT市场结构类（2个）
  traditional:     # 传统指标类（5个）

# 性能配置
performance:
  batch_size: 70000        # 大批次处理
  queue_size: 700          # 大队列缓冲
  cpu_cores: 12            # 12核心并行
  use_orjson: true         # JSON加速
```

### 训练配置（`configs/haze_training_turbo.yaml`）
```yaml
# 模型配置
model:
  name: 'HazeAI'
  input_dim: 374           # pySFG特征维度
  hidden_dim: 256
  num_layers: 4
  num_heads: 8

# 训练配置
training:
  batch_size: 64           # 充分利用128GB内存
  num_epochs: 100
  learning_rate: 1e-4
  optimizer: 'adamw'

# 性能配置
performance:
  num_workers: 8
  cpu_cores: 16            # 充分利用16核心
  prefetch_batches: 4
  use_orjson: true
```

## 📝 使用示例

### 完整训练流程
```bash
# 1. 下载历史数据（30-50分钟）
python scripts/haze_download_data_with_1w.py

# 2. 生成pySFG训练数据（8-12分钟 TURBO模式）
python scripts/haze_gen_pysfg_standard.py

# 3. 训练HazeAI模型（1-2小时，100 epochs）
python scripts/haze_train_hazeai_mlx.py \
    --config configs/haze_training_turbo.yaml \
    --data data/jsonl/pysfg_training.jsonl \
    --output models/hazeai_$(date +%Y%m%d).mlx

# 4. 评估模型性能
python scripts/haze_eval_adapter.py \
    --model models/hazeai_20260119.mlx \
    --test-data data/jsonl/test.jsonl
```

### 进程管理
```bash
# 列出所有运行中的Python脚本进程
python scripts/haze_kill_processes.py --list

# 交互式终止进程
python scripts/haze_kill_processes.py

# 终止特定PID
python scripts/haze_kill_processes.py --kill 12345 12346

# 终止所有脚本进程
python scripts/haze_kill_processes.py --kill-all
```

## 🎓 开发规范

### 五步审核机制
每次开发任务必须执行：
1. ✅ 完成按计划开发
2. ✅ 调用 code-simplifier 进行代码二次审核
3. ✅ 审核代码逻辑闭环与Bug检测
4. ✅ 最终审核计划，检查遗留项
5. ✅ 再次审核代码逻辑闭环与Bug

### 代码规范
- ✅ **命名规范**：文件名精准反映脚本内容与逻辑
- ✅ **头部注释**：每个脚本包含详细注释（作用、逻辑、输入输出）
- ✅ **模块化设计**：高内聚低耦合
- ✅ **可见性要求**：详细日志、进度条、实时状态反馈
- ✅ **相对路径**：强制使用相对路径
- ✅ **错误处理**：包含清晰注释与错误处理

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📧 联系方式

- GitHub: [@kwannz](https://github.com/kwannz)

---

**HazeAI** - Powered by Apple MLX 🚀
