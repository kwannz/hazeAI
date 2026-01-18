# Haze 快速入门指南

## 当前进度

**项目完成度：** ~45%（核心基础架构）
**最后更新：** 2026-01-17

---

## 已完成模块 ✅

### 核心架构
- ✅ `haze/` 完整目录结构（15个子目录）
- ✅ `haze/indicators/adapter.py` - pySFG指标适配器（300+行）
- ✅ `haze/utils/logger.py` - 日志和性能监控工具
- ✅ `haze/utils/validator.py` - 数据验证工具
- ✅ `haze/core/worker.py` - Worker骨架（扩展Freqtrade）
- ✅ `haze/core/orchestrator.py` - 任务编排器骨架

### 正在生成中（4个并行Agents）
- 🔄 `haze/haze.py` - CLI入口点
- 🔄 `haze/strategy/haze_strategy.py` - 核心交易策略
- 🔄 `haze/config/*.json` - 配置文件
- 🔄 `haze/indicators/registry.py` - 指标注册表
- 🔄 `haze/indicators/presets.py` - 指标参数预设

---

## 依赖安装

```bash
# 1. 进入项目目录
cd /Users/zhaoleon/Downloads/hazetrade

# 2. 创建虚拟环境（推荐）
python3 -m venv .venv
source .venv/bin/activate

# 3. 安装 Freqtrade 依赖
pip install -e . -r requirements.txt

# 4. 安装 Haze 特定依赖
pip install -r haze/requirements.txt

# 5. 验证安装
python -c "from haze.indicators.adapter import IndicatorAdapter; print('Haze 安装成功')"
python -c "from pySFG.sfg_auto_trading.indicators import AISuperTrend; print('pySFG 可用')"
```

---

## 目录结构

```
haze/
├── __init__.py                 # 包初始化
├── haze.py                     # CLI 入口点（生成中）
├── requirements.txt            # Haze 特定依赖
├── core/                       # 核心模块
│   ├── worker.py               # ✅ Worker 扩展
│   ├── orchestrator.py         # ✅ 任务编排器
│   └── lifecycle.py            # ⏸️ 待实现
├── strategy/                   # 策略模块
│   ├── haze_strategy.py        # 🔄 核心策略（生成中）
│   ├── resolver.py             # ⏸️ 策略解析器
│   ├── hooks.py                # ⏸️ 策略钩子
│   └── templates/              # 策略模板
├── indicators/                 # 指标模块
│   ├── adapter.py              # ✅ pySFG 适配器
│   ├── registry.py             # 🔄 指标注册表（生成中）
│   └── presets.py              # 🔄 参数预设（生成中）
├── models/                     # m4promax 机器学习
│   ├── base_model.py           # ⏸️ 基础模型接口
│   ├── config/                 # 模型配置
│   ├── predictors/             # 预测器
│   ├── features/               # 特征工程
│   ├── training/               # 训练模块
│   └── utils/                  # 工具
├── data/                       # 数据模块
│   ├── feeds.py                # ⏸️ 数据源
│   ├── recorder.py             # ⏸️ 数据记录器
│   └── bitget_adapter.py       # ⏸️ Bitget 适配器
├── config/                     # 配置文件
│   ├── config.haze.json        # 🔄 默认配置（生成中）
│   └── config.bitget.testnet.json  # 🔄 Bitget测试网配置（生成中）
├── utils/                      # 工具模块
│   ├── logger.py               # ✅ 日志工具
│   ├── validator.py            # ✅ 验证工具
│   └── performance.py          # ⏸️ 性能分析
└── tests/                      # 测试
    └── ⏸️ 待补充

图例：
✅ 已完成  🔄 生成中  ⏸️ 待实现
```

---

## 使用示例（Agent完成后可用）

### 1. 验证 pySFG 指标

```bash
# 使用 Haze CLI 验证指标
haze validate-sfg --strategy HazeStrategy
```

### 2. 回测策略

```bash
# 下载历史数据
haze download-data -p BTC/USDT:USDT ETH/USDT:USDT \
  -t 5m --timerange 20250101-20250115 \
  -c haze/config/config.haze.json

# 运行回测
haze backtesting --strategy HazeStrategy \
  -c haze/config/config.haze.json \
  --timerange 20250101-20250115
```

### 3. Dry-run 模式测试

```bash
# Bitget 测试网 dry-run
export BITGET_TESTNET_API_KEY="your_key"
export BITGET_TESTNET_API_SECRET="your_secret"
export BITGET_TESTNET_PASSPHRASE="your_passphrase"

haze trade --strategy HazeStrategy \
  -c haze/config/config.bitget.testnet.json \
  --dry-run
```

### 4. 训练 m4promax 模型（阶段4后可用）

```bash
haze train --model m4promax \
  --pairs BTC/USDT:USDT,ETH/USDT:USDT \
  --timerange 20240801-20241231
```

---

## 代码示例

### 使用指标适配器

```python
from haze.indicators.adapter import IndicatorAdapter
from pySFG.sfg_auto_trading.indicators import AISuperTrend
import pandas as pd

# 准备 Freqtrade DataFrame
df = pd.DataFrame({
    'open': [...],
    'high': [...],
    'low': [...],
    'close': [...],
    'volume': [...]
})

# 创建指标实例
ai_st = AISuperTrend(params={'atr_period': 20, 'knn_lookback': 30})

# 计算并合并指标
adapter = IndicatorAdapter()
df_with_indicators = adapter.compute_indicator(
    df=df,
    indicator_instance=ai_st,
    prefix='ai_st'
)

# 访问指标列
print(df_with_indicators[['ai_st_direction', 'ai_st_value']])
```

### 批量计算多个指标

```python
from haze.indicators.adapter import IndicatorAdapter
from pySFG.sfg_auto_trading.indicators import (
    AISuperTrend,
    MarketStructureFVG,
    PDArrayBreaker
)

# 配置多个指标
indicators = [
    {
        'instance': AISuperTrend(params={'atr_period': 20}),
        'prefix': 'ai_st'
    },
    {
        'instance': MarketStructureFVG(params={'swing_length': 10}),
        'prefix': 'fvg'
    },
    {
        'instance': PDArrayBreaker(params={'lookback': 34}),
        'prefix': 'pd'
    }
]

# 批量计算
adapter = IndicatorAdapter()
df_result = adapter.compute_multiple_indicators(df, indicators)
```

---

## 配置文件示例

### config.haze.json（生成中）

```json
{
  "max_open_trades": 3,
  "stake_currency": "USDT",
  "stake_amount": 50,
  "dry_run": true,
  "timeframe": "5m",
  "exchange": {
    "name": "bitget",
    "key": "${BITGET_API_KEY}",
    "secret": "${BITGET_API_SECRET}",
    "password": "${BITGET_PASSPHRASE}"
  },
  "pair_whitelist": [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT"
  ],
  "haze": {
    "enable_ml": false,
    "indicators": {
      "ai_supertrend": {
        "atr_period": 20,
        "knn_lookback": 30
      }
    }
  }
}
```

---

## 下一步计划

### 立即执行（等Agent完成后）

1. **验证Agent输出**
   - 检查 `haze.py` 是否可执行
   - 检查 `haze_strategy.py` 逻辑正确性
   - 验证配置文件格式

2. **测试 Bitget 连接**
   ```bash
   freqtrade test-pairlist -c haze/config/config.bitget.testnet.json
   ```

3. **首次回测**
   - 下载1个月BTC/USDT数据
   - 运行HazeStrategy回测
   - 验证指标计算

### 本周目标

4. **补充测试**
   - adapter.py 单元测试
   - strategy 集成测试
   - 指标计算验证

5. **m4promax 基础框架**
   - base_model.py
   - feature_engineering.py
   - lgbm_predictor.py

---

## 常见问题

### Q1: 如何检查指标计算是否正确？

```python
# 运行单元测试（测试文件待创建）
pytest haze/tests/test_indicators.py -v

# 或手动验证
python -c "
from haze.indicators.adapter import IndicatorAdapter
from pySFG.sfg_auto_trading.indicators import AISuperTrend
import pandas as pd

# 创建测试数据
df = pd.read_csv('user_data/data/bitget/BTC_USDT-5m.csv')
ai_st = AISuperTrend()
adapter = IndicatorAdapter()
result = adapter.compute_indicator(df, ai_st, 'ai_st')
print(result[['close', 'ai_st_direction', 'ai_st_value']].tail())
"
```

### Q2: 如何切换到真实API（非测试网）？

编辑配置文件，将 `sandbox: true` 改为 `sandbox: false`，并使用主网API密钥。

### Q3: 模型训练失败怎么办？

m4promax 模块尚未实现。预计在阶段4（7-9天）完成。

---

## 参考文档

- [Freqtrade 官方文档](https://www.freqtrade.io/)
- [pySFG 指标说明](/Users/zhaoleon/Downloads/hazetrade/pySFG/README.md)
- [Sprint 计划](/Users/zhaoleon/Downloads/hazetrade/sprint.md)
- [实施审核报告](/Users/zhaoleon/Downloads/hazetrade/IMPLEMENTATION_AUDIT.md)

---

**提示：** 本文档会随着项目进展持续更新。
