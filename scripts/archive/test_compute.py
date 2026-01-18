#!/usr/bin/env python3
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path('.').absolute()))
from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from haze.indicators.registry import IndicatorRegistry

# 加载数据
loader = MultiTimeframeDataLoader()
df = loader.load_single_timeframe(
    pair='BTC/USDT:USDT',
    timeframe='5m',
    datadir=Path('./user_data/data/binance')
)

# 添加 timestamp 列
df['timestamp'] = pd.to_datetime(df.index)

print(f'数据加载: {len(df)} 条K线')
print(f'列: {df.columns.tolist()}')

# 测试正确的方法
registry = IndicatorRegistry()
ai_st = registry.get_indicator('ai_supertrend')

print(f'\n调用 compute() 方法...')
result = ai_st.compute(df)

print(f'✅ 计算成功!')
print(f'返回列: {result.columns.tolist()}')
print(f'\n前5行:\n{result[["supertrend", "direction", "trend"]].head()}')
print(f'\ndirection 唯一值: {result["direction"].unique()}')
print(f'direction 非零数量: {(result["direction"] != 0).sum()}')
