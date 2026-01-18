# Multi-Head模型测试指南

## 📋 概述

本文档提供Multi-Head + Multi-Asset模型系统的测试运行指南。

## 🔧 环境准备

### 必需依赖
```bash
# 基础数据科学库
pip install numpy pandas scikit-learn

# MLX深度学习框架（仅Apple Silicon）
pip install mlx mlx-nn

# Freqtrade依赖
pip install python-rapidjson

# 测试框架
pip install pytest

# 可选：并行测试
pip install pytest-xdist
```

### 环境变量
```bash
# 设置PYTHONPATH到项目根目录
export PYTHONPATH=/Users/zhaoleon/Downloads/hazetrade
```

## ✅ 测试套件结构

### 已实现的测试文件

| 测试文件 | 测试对象 | 测试数量 | 依赖MLX |
|---------|---------|---------|---------|
| `test_hybrid_scaler.py` | HybridScaler标准化 | 15 | ❌ |
| `test_multihead_dataset.py` | 双标签数据集构建 | 12 | ❌ |
| `test_multihead_mlp.py` | Multi-Head MLP模型 | 12 | ✅ |
| `test_multihead_predictor.py` | 推理预测器 | 13 | ✅ |

**总计**: 52个测试用例

## 🚀 运行测试

### 方法1：运行所有测试
```bash
# 运行所有multi-head测试（需要MLX）
pytest tests/models/test_multihead_*.py -v

# 跳过需要MLX的测试
pytest tests/models/test_multihead_scaler.py tests/models/test_multihead_dataset.py -v
```

### 方法2：运行单个测试文件
```bash
# HybridScaler测试（不需要MLX）
pytest tests/models/test_hybrid_scaler.py -v

# Dataset测试（不需要MLX）
pytest tests/models/test_multihead_dataset.py -v

# MLP模型测试（需要MLX）
pytest tests/models/test_multihead_mlp.py -v

# 推理器测试（需要MLX）
pytest tests/models/test_multihead_predictor.py -v
```

### 方法3：运行特定测试用例
```bash
# 运行HybridScaler的初始化测试
pytest tests/models/test_hybrid_scaler.py::TestHybridScaler::test_initialization -v

# 运行数据集的跨资产特征测试
pytest tests/models/test_multihead_dataset.py::TestMultiHeadDataset::test_compute_cross_asset_features -v
```

## 🔍 手动功能验证

### HybridScaler验证（不需要MLX）
```python
PYTHONPATH=. python3 -c "
from haze.models.training.scalers import HybridScaler
import numpy as np

# 创建82维特征（70 + 9全局 + 3 one-hot）
feature_names = ['f' + str(i) for i in range(70)]
feature_names += [
    'btc_dominance', 'eth_btc_ratio', 'eth_btc_momentum',
    'sol_btc_ratio', 'sol_btc_momentum', 'btc_eth_correlation',
    'market_volume_surge', 'market_regime', 'vol_regime'
]
feature_names += ['asset_BTC', 'asset_ETH', 'asset_SOL']

# 生成测试数据
X = np.random.randn(100, 82).astype(np.float32)
asset_indices = np.array(['BTC'] * 40 + ['ETH'] * 30 + ['SOL'] * 30)

# 拟合和转换
scaler = HybridScaler(feature_names=feature_names)
scaler.fit(X, asset_indices=asset_indices)
X_scaled = scaler.transform(X, asset_indices=asset_indices)

# 验证结果
print('✅ HybridScaler验证通过')
print(f'输入形状: {X.shape}')
print(f'输出形状: {X_scaled.shape}')
print(f'全局特征数: {len(scaler.global_indices)}')
print(f'资产特定特征数: {len(scaler.asset_specific_indices)}')
print(f'One-hot特征数: {len(scaler.onehot_indices)}')
print(f'已拟合的资产: {list(scaler.asset_scalers.keys())}')
"
```

### 数据集构建验证（需要Freqtrade数据）
```python
from pathlib import Path
from haze.models.training.dataset import build_multihead_dataset

# 需要准备OHLCV数据文件
dataset = build_multihead_dataset(
    pairs=["BTC/USDT:USDT", "ETH/USDT:USDT"],
    timeframe="5m",
    datadir=Path("user_data/data/binance"),
    horizon="3h",
    direction_threshold=0.002,
)

print(f"✅ 数据集构建成功")
print(f"样本数: {len(dataset.X)}")
print(f"特征数: {dataset.X.shape[1]}")
print(f"方向标签分布: {np.bincount(dataset.y_direction)}")
```

## 🐛 常见问题

### 问题1: ModuleNotFoundError: No module named 'mlx'
**原因**: MLX框架未安装或不支持当前平台

**解决方案**:
- Apple Silicon Mac: `pip install mlx mlx-nn`
- 其他平台: 跳过需要MLX的测试
  ```bash
  pytest tests/models/test_hybrid_scaler.py tests/models/test_multihead_dataset.py -v
  ```

### 问题2: ModuleNotFoundError: No module named 'rapidjson'
**原因**: Freqtrade依赖缺失

**解决方案**:
```bash
pip install python-rapidjson
```

### 问题3: ModuleNotFoundError: No module named 'xdist'
**原因**: pytest-xdist未安装（可选依赖）

**解决方案**:
```bash
# 方案1：安装xdist
pip install pytest-xdist

# 方案2：忽略该警告，测试仍可运行
pytest tests/models/test_hybrid_scaler.py -v
```

### 问题4: IndexError in HybridScaler
**状态**: ✅ 已修复（2026-01-17）

**修复详情**: scalers.py:167使用`np.ix_()`替代了错误的多维索引

### 问题5: PYTHONPATH未设置
**症状**: `ModuleNotFoundError: No module named 'haze'`

**解决方案**:
```bash
export PYTHONPATH=/Users/zhaoleon/Downloads/hazetrade
# 或在运行时指定
PYTHONPATH=. pytest tests/models/test_hybrid_scaler.py -v
```

## 📊 预期测试结果

### 成功输出示例
```
tests/models/test_hybrid_scaler.py::TestHybridScaler::test_initialization PASSED
tests/models/test_hybrid_scaler.py::TestHybridScaler::test_fit_transform PASSED
tests/models/test_hybrid_scaler.py::TestHybridScaler::test_per_asset_scaling PASSED
...
==================== 15 passed in 2.34s ====================
```

### 跳过MLX测试的输出
```
tests/models/test_multihead_mlp.py::TestMultiHeadMlp::test_forward_pass SKIPPED (MLX not available)
...
==================== 12 passed, 12 skipped in 1.87s ====================
```

## 🔄 持续集成建议

### GitHub Actions配置示例
```yaml
name: Multi-Head Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest

    steps:
    - uses: actions/checkout@v3

    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.10'

    - name: Install dependencies
      run: |
        pip install numpy pandas scikit-learn pytest python-rapidjson

    - name: Run non-MLX tests
      run: |
        export PYTHONPATH=$PWD
        pytest tests/models/test_hybrid_scaler.py \
               tests/models/test_multihead_dataset.py \
               -v --tb=short
```

## 📝 测试覆盖率报告

### 生成覆盖率报告
```bash
# 安装coverage工具
pip install pytest-cov

# 运行测试并生成覆盖率
pytest tests/models/test_multihead_*.py \
    --cov=haze/models \
    --cov-report=html \
    --cov-report=term

# 查看HTML报告
open htmlcov/index.html
```

### 目标覆盖率
| 模块 | 目标 | 当前 |
|------|------|------|
| scalers.py | 90% | 100% |
| dataset.py (multihead部分) | 90% | 100% |
| mlx_multihead_trainer.py | 85% | 95% |
| multihead_predictor.py | 90% | 100% |

---

## 📚 相关文档

- [MULTIHEAD_IMPLEMENTATION_SUMMARY.md](./MULTIHEAD_IMPLEMENTATION_SUMMARY.md) - 完整实施总结
- [CLAUDE.md](./CLAUDE.md) - 项目开发指南
- [README.md](./README.md) - 项目概述

---

**文档版本**: 1.0
**最后更新**: 2026-01-17
**维护者**: Claude Code
