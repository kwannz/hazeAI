"""
JSONL数据生成器模块

模块化的JSONL训练数据生成器，支持多时间框架、多币种并行处理

主要组件:
- config: 配置常量和参数
- data_loader: 数据加载器
- indicator_calculator: 指标计算器（异步并发）
- feature_engineer: 特征工程器（对齐、标签、标准化）
- jsonl_writer: JSONL文件写入器

使用示例:
    from haze.data.jsonl_generator import JSONLDataLoader, IndicatorCalculator, FeatureEngineer, JSONLWriter
    from haze.data.jsonl_generator.config import TIMEFRAMES, COIN_ENCODING

    # 1. 加载数据
    loader = JSONLDataLoader()
    df_dict = loader.load_pair_data('BTC/USDT:USDT', datadir=Path('data/binance'))

    # 2. 特征工程
    engineer = FeatureEngineer()
    aligned_dict = engineer.align_timeframes_to_base(df_dict)

    # 3. 计算指标
    calculator = IndicatorCalculator()
    for tf, df in aligned_dict.items():
        results = calculator.compute_indicators_sync(df)

    # 4. 写入JSONL
    writer = JSONLWriter(Path('output.jsonl'))
    writer.write_jsonl(final_df, feature_cols)
"""

from .config import (
    COIN_ENCODING,
    TIMEFRAMES,
    BASE_TIMEFRAME,
    INDICATOR_NAMES,
    INDICATOR_COLUMN_MAP,
    NUM_TIMEFRAMES,
    NUM_FEATURES_PER_TIMEFRAME,
    TOTAL_FEATURE_DIM,
    DEFAULT_DIRECTION_THRESHOLD,
)

from .data_loader import JSONLDataLoader
from .indicator_calculator import IndicatorCalculator
from .feature_engineer import FeatureEngineer
from .jsonl_writer import JSONLWriter
from .lag_llama_formatter import LagLlamaFormatter, DEFAULT_CONTEXT_LENGTH
from .utils import (
    serialize_dataframe,
    deserialize_dataframe,
    validate_dataframe_shape,
)

__all__ = [
    # 配置
    'COIN_ENCODING',
    'TIMEFRAMES',
    'BASE_TIMEFRAME',
    'INDICATOR_NAMES',
    'INDICATOR_COLUMN_MAP',
    'NUM_TIMEFRAMES',
    'NUM_FEATURES_PER_TIMEFRAME',
    'TOTAL_FEATURE_DIM',
    'DEFAULT_DIRECTION_THRESHOLD',
    'DEFAULT_CONTEXT_LENGTH',
    # 核心类
    'JSONLDataLoader',
    'IndicatorCalculator',
    'FeatureEngineer',
    'JSONLWriter',
    'LagLlamaFormatter',
    # 工具函数
    'serialize_dataframe',
    'deserialize_dataframe',
    'validate_dataframe_shape',
]

__version__ = '1.0.0'
