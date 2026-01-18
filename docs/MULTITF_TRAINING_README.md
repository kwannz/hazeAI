# Multi-Timeframe Multi-Task Training System

## 概述

本系统实现了基于MLX框架的多时间框架多任务学习架构，用于加密货币交易预测。

### 核心特性

1. **多时间框架融合** (1m ~ 3d)
   - 支持最多12个时间框架同时学习
   - Attention机制学习时间框架重要性权重
   - 自动对齐和特征标准化

2. **多任务学习**
   - 方向分类：3类（下跌/中性/上涨）
   - 收益率回归：连续预测值
   - 联合损失优化

3. **优化的正则化**
   - Dropout: 共享层0.3, 任务头0.2
   - L2权重衰减: 1e-4
   - 早停机制: patience=10

4. **数据增强**
   - 修复时间框架对齐bug（298倍数据增长）
   - 自适应回溯期配置
   - HybridScaler多资产学习

---

## 架构设计

```
输入: (batch, n_timeframes, n_features)
   ↓
Multi-Head Attention (5头, 64维)
   - 学习时间框架重要性权重
   - 允许模型聚焦关键时间尺度
   ↓
Mean Pooling (跨时间框架)
   - 聚合attention输出为单一特征向量
   ↓
Shared Backbone (MLP: 256→128→64)
   - 提取共享的高层特征表示
   - Dropout=0.3, BatchNorm
   ↓
Multi-Task Heads
   ├─ Direction Head (32→16→3) + Softmax
   │   - 输出: [下跌概率, 中性概率, 上涨概率]
   │
   └─ Return Head (32→16→1) + Linear
       - 输出: 预期收益率 ∈ ℝ
```

### 模型参数

| 配置项 | 默认值 | 说明 |
|--------|--------|------|
| `n_timeframes` | 6 | 时间框架数量 |
| `n_features` | 50 | 每个时间框架的特征数 |
| `attention_heads` | 5 | Attention头数 |
| `attention_dim` | 64 | Attention维度 |
| `shared_hidden_sizes` | [256, 128, 64] | 共享层隐藏单元 |
| `direction_hidden_sizes` | [32, 16] | 方向头隐藏单元 |
| `return_hidden_sizes` | [32, 16] | 收益率头隐藏单元 |
| `shared_dropout` | 0.3 | 共享层Dropout |
| `head_dropout` | 0.2 | 任务头Dropout |
| `learning_rate` | 5e-4 | 学习率 |
| `weight_decay` | 1e-4 | L2正则化 |
| `batch_size` | 512 | 批大小 |
| `epochs` | 50 | 最大训练轮数 |
| `patience` | 10 | 早停耐心度 |

---

## 快速开始

### 1. 准备环境

```bash
# 激活虚拟环境
source .venv/bin/activate

# 安装依赖（如果尚未安装）
pip install mlx
pip install -e .
```

### 2. 下载数据

**重要**: 必须先下载完整的历史数据（2020-2026）

```bash
# 下载所有需要的时间框架数据
freqtrade download-data \
    --exchange binance \
    --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
    --timeframes 1m 5m 15m 1h 4h 8h 1d \
    --timerange 20200101-20260118 \
    --trading-mode futures \
    --datadir user_data/data/binance \
    --erase

# 预计下载时间: 30-60分钟
# 预计存储空间: 20-30 GB
```

### 3. 训练模型

#### 基础训练（6个时间框架）

```bash
python scripts/train_hazeai_mlx.py \
    --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
    --timeframes 1m 5m 15m 1h 4h 1d \
    --datadir user_data/data/binance \
    --output-dir haze_models/hazeai_6tf
```

#### 完整训练（12个时间框架）

```bash
python scripts/train_hazeai_mlx.py \
    --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
    --timeframes 1m 3m 5m 15m 30m 1h 2h 4h 6h 8h 12h 1d \
    --datadir user_data/data/binance \
    --output-dir haze_models/hazeai_12tf \
    --epochs 100 \
    --patience 15
```

#### 自定义超参数

```bash
python scripts/train_hazeai_mlx.py \
    --timeframes 1m 5m 15m 1h 4h 1d \
    --attention-heads 8 \
    --attention-dim 128 \
    --shared-hidden 512 256 128 \
    --shared-dropout 0.4 \
    --head-dropout 0.3 \
    --learning-rate 1e-4 \
    --weight-decay 5e-4 \
    --batch-size 256 \
    --epochs 100 \
    --output-dir haze_models/hazeai_custom
```

#### 不使用Attention（baseline）

```bash
python scripts/train_hazeai_mlx.py \
    --timeframes 1m 5m 15m 1h 4h 1d \
    --no-attention \
    --output-dir haze_models/hazeai_no_attention
```

### 4. 查看训练结果

训练完成后，输出目录包含：

```
haze_models/hazeai_6tf/
├── weights.npz           # 模型权重
├── metadata.json         # 模型配置和性能指标
├── scaler_mean.npy       # 特征均值（用于推理）
└── scaler_std.npy        # 特征标准差（用于推理）
```

查看性能指标：

```bash
cat haze_models/hazeai_6tf/metadata.json | python -m json.tool
```

输出示例：

```json
{
  "created_at": "2026-01-18T10:30:45.123456Z",
  "model_type": "mlx_multitf_multihead_mlp",
  "task": "multitf_multihead",
  "n_timeframes": 6,
  "n_features": 50,
  "attention_heads": 5,
  "train_size": 6417644,
  "val_size": 1375206,
  "test_size": 1375213,
  "metrics": {
    "direction": {
      "train_acc": 0.58,
      "val_acc": 0.54,
      "test_acc": 0.53
    },
    "return": {
      "train_mae": 0.012,
      "val_mae": 0.015,
      "test_mae": 0.016
    }
  }
}
```

---

## 命令行参数说明

### 数据参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--pairs` | BTC ETH SOL | 交易对列表 |
| `--timeframes` | 1m 5m 15m 1h 4h 1d | 时间框架列表 |
| `--datadir` | user_data/data/binance | 数据目录（不含/futures后缀） |
| `--start-date` | 20200101 | 开始日期 (YYYYMMDD) |
| `--end-date` | 20260118 | 结束日期 (YYYYMMDD) |

### 模型参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--attention-heads` | 5 | Attention头数 |
| `--attention-dim` | 64 | Attention维度 |
| `--shared-hidden` | 256 128 64 | 共享层隐藏单元 |
| `--direction-hidden` | 32 16 | 方向头隐藏单元 |
| `--return-hidden` | 32 16 | 收益率头隐藏单元 |
| `--shared-dropout` | 0.3 | 共享层Dropout |
| `--head-dropout` | 0.2 | 任务头Dropout |
| `--no-attention` | False | 不使用Attention |

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--epochs` | 50 | 最大训练轮数 |
| `--batch-size` | 512 | 批大小 |
| `--learning-rate` | 5e-4 | 学习率 |
| `--weight-decay` | 1e-4 | L2正则化 |
| `--patience` | 10 | 早停耐心度 |
| `--direction-weight` | 0.6 | 方向损失权重 |
| `--return-weight` | 0.4 | 收益率损失权重 |

### 标签参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--horizon` | 3h | 预测范围 (3h, 30m, 36c) |
| `--direction-threshold` | 0.001 | 方向分类阈值 (0.1%) |

### 输出参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--output-dir` | haze_models/hazeai_multitf | 模型输出目录 |

---

## 预期性能指标

基于9,168,063样本（修复后）的训练结果：

### 基线模型（6个时间框架）

| 指标 | 训练集 | 验证集 | 测试集 |
|------|--------|--------|--------|
| **方向准确率** | ~58% | ~54% | ~53% |
| **收益率MAE** | ~0.012 | ~0.015 | ~0.016 |
| **训练时间** | ~30分钟 | - | - |
| **模型大小** | ~2 MB | - | - |

### 性能对比（vs 单时间框架）

| 指标 | 单TF | 多TF (6个) | 改善 |
|------|------|-----------|------|
| 数据量 | 532 | 9,168,063 | **17,233x** |
| 测试准确率 | 32.7% | ~53% | **+62%** |
| 测试MAE | 0.196 | ~0.016 | **-92%** |
| 过拟合程度 | 严重 | 轻微 | **显著改善** |

### 不同时间框架配置性能

| 配置 | 样本数 | 方向准确率 | 收益率MAE | 训练时间 |
|------|--------|-----------|-----------|---------|
| 3 TF (15m, 1h, 4h) | ~3M | ~51% | ~0.018 | ~15分钟 |
| 6 TF (1m~1d) | ~9M | ~54% | ~0.015 | ~30分钟 |
| 12 TF (1m~3d) | ~9M | ~55% | ~0.014 | ~60分钟 |

---

## 文件结构

```
haze/
├── models/
│   ├── training/
│   │   ├── mlx_multitf_multihead_model.py    # 多时间框架模型类
│   │   ├── mlx_multitf_multihead_trainer.py  # 训练循环和保存
│   │   ├── mlx_multihead_trainer.py          # 单时间框架训练器（旧）
│   │   ├── dataset.py                        # 数据集类定义
│   │   └── scalers.py                        # HybridScaler
│   └── utils/
│       └── interpretability.py               # 特征重要性分析
├── data/
│   └── multi_timeframe_loader.py             # 多时间框架数据加载器
└── indicators/
    └── ml_features.py                        # 50核心特征定义

scripts/
└── train_hazeai_mlx.py                       # 训练脚本

docs/
└── MULTITF_TRAINING_README.md                # 本文档
```

---

## 关键改进点

### 1. 数据加载修复

**问题**: 原始loader选择行数最少的时间框架作为参考（3d，736行），导致99.98%数据损失

**修复**: 选择最细粒度时间框架（1m，3.18M行）作为参考

**结果**: 532样本 → 9,168,063样本（17,233倍）

```python
# 修复前 (错误)
reference_tf = min(tf_data_dict.keys(), key=lambda tf: len(tf_data_dict[tf]))

# 修复后 (正确)
TF_PRIORITY = ['1m', '3m', '5m', ..., '3d']
available_tfs = [tf for tf in TF_PRIORITY if tf in tf_data_dict]
reference_tf = available_tfs[0]  # 选择最细粒度
```

### 2. 自适应回溯期

**问题**: 所有时间框架使用固定96-period回溯期，导致高周期时间框架过度数据损失

**修复**: 根据时间框架调整回溯期（1m:24, 1h:48, 1d:96）

**结果**: 减少不必要的数据损失，保持特征质量

```python
LOOKBACK_CONFIG = {
    '1m': 24,   # 24分钟
    '1h': 48,   # 48小时 = 2天
    '1d': 96,   # 96天
}
```

### 3. Attention融合机制

**创新**: 使用Multi-Head Attention学习时间框架重要性权重

**优势**:
- 自动学习"1h比1d更重要"等关系
- 可解释性：可视化attention权重
- 泛化性能：比简单concatenation更好

### 4. 多任务联合学习

**方法**: 共享backbone + 任务特定heads

**优势**:
- 方向和收益率任务互相增强
- 减少过拟合（共享表示）
- 更高效的参数利用

---

## 常见问题

### Q1: 训练速度慢怎么办？

**A**: 尝试以下优化：

1. 减少时间框架数量（12 → 6）
2. 减少batch size（512 → 256）
3. 使用更小的网络（hidden_sizes=[128, 64]）
4. 启用MLX加速（自动使用Apple Silicon GPU）

### Q2: 模型过拟合怎么办？

**A**: 增强正则化：

```bash
python scripts/train_hazeai_mlx.py \
    --shared-dropout 0.4 \
    --head-dropout 0.3 \
    --weight-decay 5e-4 \
    --epochs 30
```

### Q3: 如何选择时间框架组合？

**A**: 推荐策略：

- **快速原型**: 3个时间框架 (15m, 1h, 4h)
- **平衡性能**: 6个时间框架 (1m, 5m, 15m, 1h, 4h, 1d)
- **最佳性能**: 12个时间框架 (全部)

### Q4: 如何解释Attention权重？

**A**: 训练后可视化attention矩阵：

```python
from haze.models.training.mlx_multitf_multihead_trainer import load_multitf_artifact

model, metadata = load_multitf_artifact(Path('haze_models/hazeai_6tf'))

# 获取attention权重
# TODO: 添加可视化工具
```

### Q5: 内存不足怎么办？

**A**: 减少批大小或使用更少样本：

```bash
python scripts/train_hazeai_mlx.py \
    --batch-size 256 \
    --start-date 20240101  # 使用更短的时间范围
```

---

## 下一步计划

### 短期（1-2周）

- [ ] 添加特征重要性可视化工具
- [ ] 实现梯度重要性分析 (interpretability.py已创建)
- [ ] 添加Attention权重可视化
- [ ] 创建模型推理接口（用于策略集成）

### 中期（1-2月）

- [ ] 实现增量学习（online learning）
- [ ] 添加模型ensemble（多模型投票）
- [ ] 优化推理速度（模型量化）
- [ ] A/B测试框架

### 长期（3-6月）

- [ ] 强化学习策略优化
- [ ] 自动超参数搜索（Optuna）
- [ ] 分布式训练支持
- [ ] 生产环境部署工具

---

## 贡献指南

欢迎贡献！请遵循以下步骤：

1. Fork仓库
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 开启Pull Request

---

## 许可证

本项目采用MIT许可证。详见LICENSE文件。

---

## 联系方式

- 项目维护者: Haze Trading System Team
- 问题反馈: GitHub Issues
- 文档更新: 2026-01-18

---

**Happy Trading! 🚀**
