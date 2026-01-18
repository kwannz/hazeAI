"""
JSONL数据生成器 - 配置模块

包含所有常量定义和配置参数
"""

from typing import Dict

# ========== 币种配置 ==========

# 币种编码映射
COIN_ENCODING: Dict[str, int] = {
    'BTC/USDT:USDT': 0,
    'ETH/USDT:USDT': 1,
    'SOL/USDT:USDT': 2
}

# ========== 时间框架配置 ==========

# 12个时间框架列表（从细到粗）
TIMEFRAMES = [
    '1m',   # 1分钟
    '5m',   # 5分钟（主时间框架，用于对齐）
    '15m',  # 15分钟
    '30m',  # 30分钟
    '1h',   # 1小时
    '2h',   # 2小时
    '4h',   # 4小时
    '6h',   # 6小时
    '12h',  # 12小时
    '1d',   # 1天
    '3d',   # 3天
    '1w'    # 1周
]

# 主时间框架（用于标签计算和时间对齐基准）
BASE_TIMEFRAME = '5m'

# ========== 指标配置 ==========

# 指标名称列表（9个pySFG指标）
INDICATOR_NAMES = [
    'ai_supertrend',
    'market_structure_fvg',
    'ai_momentum_index',
    'pd_array_breaker',
    'dynamic_macd_ha',
    'volume_algo_profile',
    'linear_regression_zones',
    'pivot_signals',
    'atr2_signals'
]

# 精确列名映射表（基于5个agents源码验证）
# 用于从指标计算结果中提取正确的特征列
INDICATOR_COLUMN_MAP = {
    'ai_supertrend': 'ai_st_direction',         # float (-1/1)
    'market_structure_fvg': 'ms_active_fvg_count',  # int (0-N)
    'ai_momentum_index': 'ai_mom_knn',          # float (-200~200)
    'pd_array_breaker': 'pd_equilibrium',       # float
    'dynamic_macd_ha': 'macd_ha_close',         # float (-100~100) ⚠️ 已修正
    'volume_algo_profile': 'vol_prof_poc',      # float
    'linear_regression_zones': 'linreg_slope',  # float (-5~5)
    'pivot_signals': 'pivot_buy_signal',        # bool → int ⚠️ 已修正
    'atr2_signals': 'atr2_mlmi',                # float (-100~100)
}

# 需要编码的分类特征（暂不使用，保留扩展）
CATEGORICAL_ENCODING = {
    'ms_trend': {'bullish': 1, 'bearish': -1, 'unknown': 0},
    'linreg_trend': {'bullish': 1, 'bearish': -1, 'neutral': 0},
}

# ========== 特征工程配置 ==========

# 特征维度
# - 2个元数据特征: timestamp, coin_id
# - 120个指标特征: 12时间框架 × 10特征/框架 (9指标 + 1 imbalance)
NUM_METADATA_FEATURES = 2
NUM_TIMEFRAMES = len(TIMEFRAMES)
NUM_FEATURES_PER_TIMEFRAME = len(INDICATOR_NAMES) + 1  # +1 for imbalance
TOTAL_FEATURE_DIM = NUM_METADATA_FEATURES + NUM_TIMEFRAMES * NUM_FEATURES_PER_TIMEFRAME

# 方向分类阈值（默认0.5%）
DEFAULT_DIRECTION_THRESHOLD = 0.005

# Lag-Llama 历史窗口长度（默认10个时间步）
DEFAULT_CONTEXT_LENGTH = 10

# ========== 性能配置 ==========

# 多进程并行工作进程数（默认：CPU核心数）
DEFAULT_NUM_WORKERS = -1  # -1表示自动检测

# 异步并发线程数（指标计算）
MAX_INDICATOR_WORKERS = 16  # 最大并发计算的指标数量

# 内存监控阈值（GB）
MEMORY_WARNING_THRESHOLD_GB = 100  # 超过100GB时警告
