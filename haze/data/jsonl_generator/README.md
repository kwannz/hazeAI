# JSONL数据生成器模块

## 概述

模块化的JSONL训练数据生成器，支持多时间框架（12个）、多币种并行处理。

**版本**: 2.0.0 (模块化重构)
**日期**: 2026-01-18

## 架构设计

### 模块结构

```
haze/data/jsonl_generator/
├── __init__.py              # 模块导出接口
├── config.py                # 配置常量（币种编码、时间框架、指标列表等）
├── data_loader.py           # 数据加载器（封装MultiTimeframeDataLoader）
├── indicator_calculator.py  # 指标计算器（异步并发pySFG指标）
├── feature_engineer.py      # 特征工程器（对齐、标签、标准化）
├── jsonl_writer.py          # JSONL文件写入器
└── README.md                # 本文档
```

### 核心组件

#### 1. `config.py` - 配置模块

**功能**:
- 币种编码映射 (`COIN_ENCODING`)
- 12个时间框架列表 (`TIMEFRAMES`)
- 9个pySFG指标列表 (`INDICATOR_NAMES`)
- 指标精确列名映射 (`INDICATOR_COLUMN_MAP`)
- 特征维度计算常量

**示例**:
```python
from haze.data.jsonl_generator.config import TIMEFRAMES, COIN_ENCODING, INDICATOR_NAMES

print(f"时间框架: {TIMEFRAMES}")  # ['1m', '5m', ..., '1w']
print(f"BTC编码: {COIN_ENCODING['BTC/USDT:USDT']}")  # 0
print(f"指标数量: {len(INDICATOR_NAMES)}")  # 9
```

#### 2. `data_loader.py` - 数据加载器

**类**: `JSONLDataLoader`

**功能**:
- 从Freqtrade数据目录加载多时间框架OHLCV数据
- 数据质量验证（检查行数、必需列、空值）

**示例**:
```python
from haze.data.jsonl_generator import JSONLDataLoader
from pathlib import Path

loader = JSONLDataLoader()
df_dict = loader.load_pair_data(
    pair='BTC/USDT:USDT',
    datadir=Path('./user_data/data/binance')
)

# 验证数据
loader.validate_data(df_dict, min_rows=1000)
```

#### 3. `indicator_calculator.py` - 指标计算器

**类**: `IndicatorCalculator`

**功能**:
- 异步并发计算9个pySFG指标
- 精确提取指标特征列（基于5个agents源码验证）
- 计算成交量失衡特征 (imbalance)

**示例**:
```python
from haze.data.jsonl_generator import IndicatorCalculator

calculator = IndicatorCalculator(max_workers=16)

# 同步计算所有指标
results = calculator.compute_indicators_sync(df)

# 提取特征
for indicator_name, ind_result in results:
    feature_value = calculator.extract_indicator_value(indicator_name, ind_result)
```

#### 4. `feature_engineer.py` - 特征工程器

**类**: `FeatureEngineer`

**功能**:
- 时间对齐：将12个时间框架对齐到5m基准粒度
- 标签计算：计算方向分类(-1/0/1) + 回报回归
- 特征标准化：MinMax标准化到[0, 1]范围（Numba加速）
- 元数据特征：添加timestamp和coin_id

**示例**:
```python
from haze.data.jsonl_generator import FeatureEngineer

engineer = FeatureEngineer(base_timeframe='5m')

# 1. 时间对齐
aligned_dict = engineer.align_timeframes_to_base(df_dict)

# 2. 计算标签
df_with_labels = engineer.compute_labels(df, direction_threshold=0.005)

# 3. 标准化特征
final_df = engineer.normalize_features(df_with_labels, feature_cols)

# 4. 添加元数据
final_df = engineer.add_metadata_features(final_df, coin_id=0)
```

#### 5. `jsonl_writer.py` - JSONL写入器

**类**: `JSONLWriter`

**功能**:
- DataFrame转JSONL记录格式
- 写入JSONL文件（支持追加模式）
- 验证JSONL格式正确性
- 文件统计信息

**示例**:
```python
from haze.data.jsonl_generator import JSONLWriter
from pathlib import Path

writer = JSONLWriter(output_path=Path('output.jsonl'))

# 写入数据
num_records = writer.write_jsonl(
    df=final_df,
    feature_cols=all_feature_cols,
    metadata_cols=['timestamp', 'coin_id'],
    append=False
)

# 验证文件
writer.validate_jsonl(sample_size=10)

# 获取统计
stats = writer.get_file_stats()
print(f"文件大小: {stats['file_size_mb']} MB")
```

## 使用方法

### 基础使用（单币种）

```python
from pathlib import Path
from haze.data.jsonl_generator import (
    JSONLDataLoader,
    IndicatorCalculator,
    FeatureEngineer,
    JSONLWriter,
    TIMEFRAMES,
)

# 1. 加载数据
loader = JSONLDataLoader()
df_dict = loader.load_pair_data(
    pair='BTC/USDT:USDT',
    datadir=Path('./user_data/data/binance')
)

# 2. 时间对齐
engineer = FeatureEngineer()
aligned_dict = engineer.align_timeframes_to_base(df_dict)

# 3. 计算指标
calculator = IndicatorCalculator()
base_df = aligned_dict['5m'].copy()
all_feature_cols = []

for tf in TIMEFRAMES:
    # 计算当前时间框架的指标
    results = calculator.compute_indicators_sync(aligned_dict[tf])

    # 提取特征并添加到base_df
    for indicator_name, ind_result in results:
        feature_name = f"{tf}_{indicator_name}"
        value = calculator.extract_indicator_value(indicator_name, ind_result)
        base_df[feature_name] = value if value is not None else 0.0
        all_feature_cols.append(feature_name)

    # 计算imbalance
    imbalance = calculator.compute_imbalance_feature(aligned_dict[tf])
    base_df[f"{tf}_imbalance"] = imbalance
    all_feature_cols.append(f"{tf}_imbalance")

# 4. 计算标签和标准化
df_with_labels = engineer.compute_labels(base_df, direction_threshold=0.005)
df_with_meta = engineer.add_metadata_features(df_with_labels, coin_id=0)
final_df = engineer.normalize_features(df_with_meta, all_feature_cols)

# 5. 写入JSONL
writer = JSONLWriter(Path('output.jsonl'))
writer.write_jsonl(final_df, all_feature_cols)
```

### 高级使用（多币种并行）

见主脚本：`scripts/generate_jsonl_data_modular.py`

```bash
# 生成训练数据（3币种，12时间框架）
python scripts/generate_jsonl_data_modular.py \
  --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
  --datadir ./user_data/data/binance \
  --output ./data/jsonl/crypto_training_122d.jsonl \
  --direction-threshold 0.005 \
  --num-workers 3

# 测试模式（单币种，限制1000条样本）
python scripts/generate_jsonl_data_modular.py \
  --pairs BTC/USDT:USDT \
  --max-samples 1000 \
  --num-workers 1
```

## 数据格式

### 输入数据要求

- **数据目录**: Freqtrade格式（`{pair}-{timeframe}-futures.feather`）
- **时间框架**: 12个（1m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 3d, 1w）
- **必需列**: `['timestamp', 'open', 'high', 'low', 'close', 'volume']`

### 输出JSONL格式

每行一条记录，JSON格式：

```json
{
  "input_features": [
    1704067200.0,    // timestamp (Unix时间戳)
    0.0,             // coin_id (0=BTC, 1=ETH, 2=SOL)
    0.85,            // 1m_ai_supertrend
    0.12,            // 1m_market_structure_fvg
    ...              // 共120个指标特征 (12时间框架 × 10特征)
  ],
  "target_direction": 1,      // -1=空头, 0=中性, 1=多头
  "target_return": 0.018      // 下一周期回报率
}
```

**特征维度**: 122维
- 2个元数据: timestamp, coin_id
- 120个指标: 12时间框架 × (9pySFG指标 + 1 imbalance)

## 性能优化

### 已实现的优化

1. **多进程并行**: 多个币种同时处理（Pool）
2. **异步并发**: 单个币种内指标异步计算（ThreadPoolExecutor）
3. **Numba加速**: 标签计算和特征标准化使用JIT编译
4. **内存管理**: 及时释放大型DataFrame，显式垃圾回收

### 预期性能（M4 Pro Max）

- **CPU利用率**: 60-80%（16核心）
- **单币种处理时间**: 10-15分钟
- **3币种并行处理**: 10-15分钟
- **峰值内存**: 15-24GB（3币种并行）

## 单元测试（TODO）

```python
# tests/test_jsonl_generator.py

def test_data_loader():
    """测试数据加载器"""
    loader = JSONLDataLoader()
    df_dict = loader.load_pair_data(...)
    assert len(df_dict) > 0

def test_indicator_calculator():
    """测试指标计算器"""
    calculator = IndicatorCalculator()
    results = calculator.compute_indicators_sync(df)
    assert len(results) == 9

def test_feature_engineer():
    """测试特征工程器"""
    engineer = FeatureEngineer()
    aligned_dict = engineer.align_timeframes_to_base(df_dict)
    assert len(aligned_dict['5m']) == len(aligned_dict['1h'])
```

## 版本历史

### v2.0.0 (2026-01-18) - 模块化重构

- ✅ 将673行单体脚本拆分为5个独立模块
- ✅ 提供统一的导出接口 (`__init__.py`)
- ✅ 添加数据验证和错误处理
- ✅ 保持原有性能优化（多进程、异步、Numba）
- ✅ 新增文档和使用示例

### v1.0.0 (2026-01-17) - 初始版本

- 单体脚本实现（`generate_jsonl_data_parallel.py`）
- 多时间框架支持（12个）
- pySFG指标集成（9个）

## 相关文档

- **设计文档**: `MULTI_TIMEFRAME_DESIGN.md`
- **代码审核**: `MULTI_TF_CODE_AUDIT.md`
- **pySFG特征提取审核**: `PYSFG_FEATURE_EXTRACTION_AUDIT.md`
- **原始脚本**: `scripts/generate_jsonl_data_parallel.py`
- **模块化脚本**: `scripts/generate_jsonl_data_modular.py`

## 维护者

HazeTrade Team

## 许可证

内部项目
