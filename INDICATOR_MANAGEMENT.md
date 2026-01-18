# Haze 指标管理系统文档

## 概述

Haze 指标管理系统提供统一的接口来管理、配置和使用所有 10 个 pySFG 核心技术指标。系统包含两个核心模块：

1. **IndicatorRegistry** (`haze/indicators/registry.py`) - 指标注册中心
2. **IndicatorPresets** (`haze/indicators/presets.py`) - 参数预设管理

---

## 快速开始

### 基础用法

```python
from haze.indicators.registry import get_indicator
from haze.indicators.presets import IndicatorPresets

# 方法 1: 使用默认参数
ai_st = get_indicator('ai_supertrend')
df_result = ai_st.compute(df)

# 方法 2: 使用自定义参数
ai_st = get_indicator('ai_supertrend', params={'atr_period': 30, 'atr_factor': 2.0})
df_result = ai_st.compute(df)

# 方法 3: 使用预设参数（针对趋势市场 + 1小时周期）
params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending', timeframe='1h')
ai_st = get_indicator('ai_supertrend', params=params)
df_result = ai_st.compute(df)
```

---

## 模块 1: IndicatorRegistry (指标注册中心)

### 功能特性

- ✅ 集中管理所有 10 个 pySFG 核心指标
- ✅ 统一的指标获取接口
- ✅ 指标元数据查询（最小K线数、分类等）
- ✅ 参数验证与标准化
- ✅ 批量创建指标实例
- ✅ 按关键词搜索指标

### 可用指标列表

| 类别 | 指标名称 | 描述 | 最小K线数 |
|------|---------|------|-----------|
| **TREND** | `ai_supertrend` | AI SuperTrend - KNN增强趋势跟踪 | 91 |
| | `dynamic_macd_ha` | Dynamic MACD HA - 动态MACD + Heikin Ashi | 51 |
| | `linear_regression_zones` | Linear Regression Zones - 线性回归 + 供需区 | 85 |
| **STRUCTURE** | `market_structure_fvg` | Market Structure FVG - 市场结构 + Fair Value Gap | 90 |
| | `pd_array_breaker` | PD Array Breaker - ICT Premium/Discount Arrays | 50 |
| **MOMENTUM** | `ai_momentum_index` | AI Momentum Index - 2D KNN动量指数 | 2000 |
| | `atr2_signals` | ATR2 Signals - 增强型ATR信号系统 | 70 |
| **VOLUME** | `volume_algo_profile` | Volume Algo Profile - 成交量分布 (POC/VAH/VAL) | 200 |
| **REVERSAL** | `pivot_signals` | Pivot Signals - Pivot突破信号 | 70 |
| **UTILITY** | `general_parameters` | General Parameters - 通用参数索引 | 2025 |

### API 参考

#### 1. 获取指标实例

```python
from haze.indicators.registry import get_indicator

# 使用默认参数
indicator = get_indicator('ai_supertrend')

# 使用自定义参数
indicator = get_indicator('ai_supertrend', params={
    'atr_period': 20,
    'atr_factor': 1.5,
    'ma_type': 'EMA'
})

# 计算指标
df_result = indicator.compute(df)
```

#### 2. 列出可用指标

```python
from haze.indicators.registry import list_indicators, get_registry

# 列出所有指标
all_indicators = list_indicators()
# 返回: {'ai_supertrend': 'AI SuperTrend - KNN增强趋势跟踪指标', ...}

# 按类别列出
registry = get_registry()
trend_indicators = registry.list_indicators(category='trend')
# 返回: {'ai_supertrend': ..., 'dynamic_macd_ha': ..., 'linear_regression_zones': ...}
```

#### 3. 查询指标元数据

```python
from haze.indicators.registry import get_metadata

metadata = get_metadata('ai_supertrend')
print(metadata)
# 输出:
# {
#     'name': 'ai_supertrend',
#     'class_name': 'AISuperTrend',
#     'description': 'AI SuperTrend - KNN增强趋势跟踪指标',
#     'min_bars': 91,
#     'category': 'trend',
#     'params': {'atr_period': 20, ...}
# }
```

#### 4. 搜索指标

```python
from haze.indicators.registry import get_registry

registry = get_registry()

# 按关键词搜索
results = registry.search_indicators('trend')
# 返回所有名称或描述包含 'trend' 的指标

results = registry.search_indicators('volume')
# 返回: {'volume_algo_profile': 'Volume Algo Profile - 成交量分布 (POC/VAH/VAL)'}
```

#### 5. 批量创建指标

```python
from haze.indicators.registry import get_registry

registry = get_registry()

# 批量配置
configs = [
    {'name': 'ai_supertrend', 'params': {'atr_period': 20}},
    {'name': 'market_structure_fvg', 'params': {'swing_length': 20}},
    {'name': 'volume_algo_profile'},  # 使用默认参数
]

# 批量创建
instances = registry.create_indicator_batch(configs)
# 返回: {'ai_supertrend': <AISuperTrend实例>, 'market_structure_fvg': <MarketStructureFVG实例>, ...}

# 批量计算
df_result = df.copy()
for name, indicator in instances.items():
    df_result = indicator.compute(df_result)
```

---

## 模块 2: IndicatorPresets (参数预设管理)

### 功能特性

- ✅ 默认参数配置（基于 pySFG 官方默认值）
- ✅ 市场环境预设（trending / ranging / volatile）
- ✅ 时间周期适配（1m / 5m / 15m / 1h / 4h / 1d）
- ✅ 策略组合预设（多指标共振）

### 市场环境预设

#### 1. Trending（趋势市场）

适用于：明确的上升或下降趋势

特点：
- 更长的 ATR 周期（减少噪音）
- 更宽的止损带（容忍正常回调）
- 更长的 Swing 检测周期

```python
params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending')
# 参数: atr_period=30, atr_factor=2.0, ma_period=30, knn_st_len=120
```

#### 2. Ranging（震荡市场）

适用于：横盘整理、区间震荡

特点：
- 标准 ATR 周期
- 更紧的止损带
- 更短的 Swing 检测周期
- 启用 FVG 显示（在震荡市中更重要）

```python
params = IndicatorPresets.get_preset('ai_supertrend', market_env='ranging')
# 参数: atr_period=14, atr_factor=1.0, ma_period=14, knn_st_len=60
```

#### 3. Volatile（波动市场）

适用于：大幅波动、新闻行情

特点：
- 中等周期
- 更宽的止损（适应大波动）
- 接受更多K线形态

```python
params = IndicatorPresets.get_preset('ai_supertrend', market_env='volatile')
# 参数: atr_period=20, atr_factor=2.5, ma_period=20, knn_st_len=90
```

### 时间周期适配

不同时间周期需要不同的参数以适应数据特性：

| 周期 | ATR周期 | KNN点数 | KNN平滑长度 | Swing长度 |
|------|---------|---------|-------------|-----------|
| 1m | 10 | 20 | 30 | 5 |
| 5m | 14 | 30 | 60 | 10 |
| 15m | 20 | 30 | 90 | 20 |
| 1h | 20 | 50 | 120 | 30 |
| 4h | 30 | 60 | 150 | 40 |
| 1d | 40 | 100 | 200 | 50 |

```python
# 获取 1 小时周期参数
params = IndicatorPresets.get_preset('ai_supertrend', timeframe='1h')

# 组合使用（市场环境 + 时间周期）
params = IndicatorPresets.get_preset(
    'ai_supertrend',
    market_env='trending',
    timeframe='1h'
)
```

### 策略组合预设

#### 1. Trend Following（趋势跟踪）

**描述**: AI SuperTrend + MACD + Volume：强趋势跟踪

**指标组合**:
- `ai_supertrend`: ATR周期20, 倍数1.5
- `dynamic_macd_ha`: 快线12, 慢线26
- `volume_algo_profile`: 回望100

**入场规则**:
1. AI SuperTrend 上翻（direction=1）
2. MACD 在零线上方且柱状图增长
3. 价格在 Volume POC 上方

**出场规则**:
1. AI SuperTrend 下翻（direction=-1）
2. MACD 死叉

```python
from haze.indicators.presets import IndicatorPresets
from haze.indicators.registry import get_registry

# 获取策略配置
strategy = IndicatorPresets.get_strategy_combo('trend_following')

# 批量创建指标
registry = get_registry()
instances = registry.create_indicator_batch(strategy['indicators'])

# 计算所有指标
df_result = df.copy()
for name, indicator in instances.items():
    df_result = indicator.compute(df_result)

# 检查入场条件
entry_conditions = [
    df_result['ai_st_direction'] == 1,
    df_result['macd_histogram'] > 0,
    df_result['close'] > df_result['vol_poc']
]
entry_signal = all(entry_conditions)
```

#### 2. Reversal Capture（反转捕捉）

**描述**: Market Structure CHoCH + FVG 回踩 + Momentum：高概率反转

**指标组合**:
- `market_structure_fvg`: Swing长度20, 显示FVG
- `ai_momentum_index`: RSI周期14, KNN邻居8
- `pivot_signals`: Pivot回望5

**入场规则**:
1. CHoCH 形成（趋势反转信号）
2. FVG 回踩未突破（支撑/阻力）
3. Momentum Index < -70（超卖）或 > 70（超买）
4. Pivot 突破确认

**出场规则**:
1. Momentum Index 回归中性区（-50 ~ 50）
2. FVG 被完全缓解

```python
strategy = IndicatorPresets.get_strategy_combo('reversal_capture')
```

#### 3. Breakout Trading（突破交易）

**描述**: Breaker Block + Pivot + ATR2：供需突破

**指标组合**:
- `pd_array_breaker`: 检测长度5, 直到首次突破
- `pivot_signals`: Pivot回望5
- `atr2_signals`: ATR周期14, 倍数1.0

**入场规则**:
1. Breaker Block 被突破
2. Pivot High/Low 突破
3. ATR2 买入/卖出信号
4. 成交量放大（Volume > 1.5x 平均）

**出场规则**:
1. ATR2 信号反转
2. 达到目标位（R:R ≥ 1:2）

```python
strategy = IndicatorPresets.get_strategy_combo('breakout_trading')
```

#### 4. Range Scalping（震荡套利）

**描述**: Linear Regression Zones + Volume Profile：震荡区间交易

**指标组合**:
- `linear_regression_zones`: LR长度50, 标准差倍数2.0
- `volume_algo_profile`: 回望100
- `pd_array_breaker`: 剥头皮模式

**入场规则**:
1. 价格触及 LR 下轨 + 接近 Volume VAL（做多）
2. 价格触及 LR 上轨 + 接近 Volume VAH（做空）
3. PD Array 确认支撑/阻力

**出场规则**:
1. 价格回归 LR 中轨
2. 到达 Volume POC

```python
strategy = IndicatorPresets.get_strategy_combo('range_scalping')
```

---

## 完整示例

### 示例 1: 单指标使用

```python
import pandas as pd
from haze.indicators.registry import get_indicator
from haze.indicators.presets import IndicatorPresets

# 加载数据
df = pd.read_csv('BTC_1h.csv')  # 需包含 OHLCV 列

# 方法 1: 使用默认参数
ai_st = get_indicator('ai_supertrend')
df = ai_st.compute(df)

# 方法 2: 使用预设参数（趋势市场 + 1小时周期）
params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending', timeframe='1h')
ai_st = get_indicator('ai_supertrend', params=params)
df = ai_st.compute(df)

# 查看结果
print(df[['close', 'ai_st_direction', 'ai_st_value']].tail())
```

### 示例 2: 多指标共振策略

```python
from haze.indicators.presets import IndicatorPresets
from haze.indicators.registry import get_registry

# 获取策略配置
strategy = IndicatorPresets.get_strategy_combo('trend_following')

# 批量创建指标
registry = get_registry()
instances = registry.create_indicator_batch(strategy['indicators'])

# 计算所有指标
df_result = df.copy()
for name, indicator in instances.items():
    df_result = indicator.compute(df_result)

# 定义入场信号
def check_entry_signal(row):
    """检查是否满足入场条件"""
    ai_st_long = row.get('ai_st_direction', 0) == 1
    macd_bullish = row.get('macd_histogram', 0) > 0
    above_poc = row['close'] > row.get('vol_poc', row['close'])

    return ai_st_long and macd_bullish and above_poc

# 应用信号
df_result['entry_signal'] = df_result.apply(check_entry_signal, axis=1)

# 查看信号
print(df_result[df_result['entry_signal'] == True][['close', 'ai_st_direction', 'macd_histogram', 'vol_poc']])
```

### 示例 3: 动态参数适配

```python
from haze.indicators.presets import IndicatorPresets
from haze.indicators.registry import get_indicator

def get_market_environment(df):
    """判断当前市场环境"""
    # 简单示例：基于 ATR 判断
    atr = df['close'].rolling(14).std()
    avg_atr = atr.mean()

    if atr.iloc[-1] > avg_atr * 1.5:
        return 'volatile'
    elif atr.iloc[-1] < avg_atr * 0.5:
        return 'ranging'
    else:
        return 'trending'

# 判断市场环境
market_env = get_market_environment(df)
print(f"当前市场环境: {market_env}")

# 使用适配的参数
params = IndicatorPresets.get_preset('ai_supertrend', market_env=market_env, timeframe='1h')
ai_st = get_indicator('ai_supertrend', params=params)
df = ai_st.compute(df)
```

---

## 与 Freqtrade 集成

### 在策略中使用

```python
from freqtrade.strategy import IStrategy
import talib.abstract as ta
import pandas as pd

from haze.indicators.registry import get_indicator
from haze.indicators.presets import IndicatorPresets
from haze.indicators.adapter import IndicatorAdapter


class HazeTrendStrategy(IStrategy):
    """
    Haze 趋势跟踪策略
    使用 AI SuperTrend + MACD + Volume 共振
    """

    timeframe = '1h'

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """计算指标"""

        # 获取策略组合
        strategy = IndicatorPresets.get_strategy_combo('trend_following')

        # 批量创建指标
        from haze.indicators.registry import get_registry
        registry = get_registry()
        instances = registry.create_indicator_batch(strategy['indicators'])

        # 使用适配器计算指标
        adapter = IndicatorAdapter()

        for name, instance in instances.items():
            dataframe = adapter.compute_indicator(
                df=dataframe,
                indicator_instance=instance,
                prefix=name  # 添加前缀避免列名冲突
            )

        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """入场信号"""

        dataframe.loc[
            (
                # AI SuperTrend 做多
                (dataframe['ai_supertrend_direction'] == 1) &
                # MACD 零线上方
                (dataframe['dynamic_macd_ha_macd'] > 0) &
                # 价格在 POC 上方
                (dataframe['close'] > dataframe['volume_algo_profile_poc'])
            ),
            'enter_long'] = 1

        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        """出场信号"""

        dataframe.loc[
            (
                # AI SuperTrend 翻空
                (dataframe['ai_supertrend_direction'] == -1)
            ),
            'exit_long'] = 1

        return dataframe
```

---

## 命令行工具

### 查看可用指标

```bash
# 查看所有指标
python3 haze/indicators/registry.py

# 查看所有预设
python3 haze/indicators/presets.py
```

### 运行测试

```bash
# 运行完整测试套件
python3 test_indicator_management.py
```

---

## 故障排除

### 问题 1: ModuleNotFoundError: No module named 'pySFG'

**原因**: pySFG 路径未正确添加到 sys.path

**解决**:
```python
import sys
from pathlib import Path

# 添加 pySFG 路径
PYSFG_PATH = Path(__file__).parent.parent / "pySFG"
sys.path.insert(0, str(PYSFG_PATH))
```

### 问题 2: ValueError: Insufficient data - need X bars, got Y

**原因**: 数据不足，指标需要更多历史K线

**解决**:
```python
from haze.indicators.registry import get_metadata

# 查询指标最小K线需求
metadata = get_metadata('ai_supertrend')
print(f"最小K线数: {metadata['min_bars']}")

# 确保数据足够
assert len(df) >= metadata['min_bars'], f"数据不足，需要至少 {metadata['min_bars']} 根K线"
```

### 问题 3: 指标计算结果为 NaN

**原因**: 数据质量问题或参数不合理

**解决**:
```python
# 检查数据质量
print(df[['open', 'high', 'low', 'close', 'volume']].isna().sum())

# 填充 NaN
from haze.indicators.adapter import IndicatorAdapter
df = IndicatorAdapter.handle_nan_values(df, strategy='forward_fill')
```

---

## 性能优化建议

1. **缓存指标实例**: 避免重复创建
   ```python
   # 不推荐
   for i in range(100):
       indicator = get_indicator('ai_supertrend')  # 每次都创建新实例

   # 推荐
   indicator = get_indicator('ai_supertrend')
   for i in range(100):
       result = indicator.compute(df)  # 复用实例
   ```

2. **批量计算**: 使用 `create_indicator_batch`
   ```python
   # 批量创建比逐个创建更高效
   instances = registry.create_indicator_batch(configs)
   ```

3. **选择性计算**: 只计算需要的指标
   ```python
   # 不要计算不使用的指标
   needed_indicators = ['ai_supertrend', 'volume_algo_profile']
   configs = [{'name': name} for name in needed_indicators]
   ```

---

## 进阶主题

### 自定义预设

```python
# 在 presets.py 中添加自定义预设
_CUSTOM_PRESETS = {
    'btc_scalping': {
        'ai_supertrend': {
            'atr_period': 10,
            'atr_factor': 1.0,
            'knn_st_len': 30
        }
    }
}
```

### 扩展指标注册表

```python
# 注册自定义指标
from haze.indicators.registry import get_registry

class MyCustomIndicator(BaseIndicator):
    # 实现自定义指标
    pass

registry = get_registry()
registry._INDICATOR_MAP['my_custom'] = MyCustomIndicator
```

---

## 参考资料

- [pySFG 指标文档](../pySFG/README.md)
- [Freqtrade 策略文档](https://www.freqtrade.io/en/stable/strategy-customization/)
- [SFG Trading Indicators Suite](https://www.tradingview.com/u/SFG_Official/)

---

## 更新日志

- **2026-01-17**: 初始版本发布
  - 实现 IndicatorRegistry 和 IndicatorPresets
  - 支持 10 个 pySFG 核心指标
  - 提供 4 种策略组合预设
