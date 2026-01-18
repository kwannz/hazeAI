"""
JSONL数据生成器 - 特征工程模块

负责时间对齐、标签计算、特征标准化等数据预处理
"""

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from numba import jit, prange

from .config import BASE_TIMEFRAME


logger = logging.getLogger(__name__)


# ========== Numba 加速函数 ==========

@jit(nopython=True, parallel=True, cache=True)
def compute_labels_numba(close_prices: np.ndarray, threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    使用 numba 加速标签计算

    Args:
        close_prices: numpy array of close prices
        threshold: direction classification threshold (e.g., 0.005 for 0.5%)

    Returns:
        (target_return, target_direction) tuple
            - target_return: float array of returns
            - target_direction: int array (-1/0/1)
    """
    n = len(close_prices)
    target_return = np.zeros(n - 1)
    target_direction = np.zeros(n - 1, dtype=np.int32)

    for i in prange(n - 1):
        ret = (close_prices[i + 1] - close_prices[i]) / close_prices[i]
        target_return[i] = ret

        if ret > threshold:
            target_direction[i] = 1  # 多头
        elif ret < -threshold:
            target_direction[i] = -1  # 空头
        else:
            target_direction[i] = 0  # 中性

    return target_return, target_direction


@jit(nopython=True, parallel=True, cache=True)
def minmax_scale_numba(data: np.ndarray) -> np.ndarray:
    """
    使用 numba 加速 MinMax 标准化

    将特征标准化到 [0, 1] 范围

    Args:
        data: 2D numpy array [n_samples, n_features]

    Returns:
        scaled_data: 标准化后的数据
    """
    n_samples, n_features = data.shape
    scaled = np.zeros_like(data)

    for j in prange(n_features):
        col = data[:, j]
        col_min = col.min()
        col_max = col.max()

        if col_max - col_min > 1e-10:  # 避免除零
            scaled[:, j] = (col - col_min) / (col_max - col_min)
        else:
            # 如果所有值相同，设为0.5
            scaled[:, j] = 0.5

    return scaled


# ========== 特征工程类 ==========

class FeatureEngineer:
    """
    特征工程器

    负责时间对齐、标签计算、特征标准化等数据预处理
    """

    def __init__(self, base_timeframe: str = BASE_TIMEFRAME):
        """
        初始化特征工程器

        Args:
            base_timeframe: 基准时间框架（默认：'5m'）
        """
        self.base_timeframe = base_timeframe

    def align_timeframes_to_base(
        self,
        df_dict: Dict[str, pd.DataFrame]
    ) -> Dict[str, pd.DataFrame]:
        """
        将所有时间框架的数据对齐到基准时间框架

        策略：
        - 基准时间框架（如5m）: 保持不变
        - 其他时间框架: reindex到5m索引，使用forward fill（粗时间框架→细时间框架）

        Args:
            df_dict: {timeframe: DataFrame} 字典

        Returns:
            aligned_dict: 对齐后的 {timeframe: DataFrame} 字典

        Raises:
            ValueError: 如果基准时间框架不存在
        """
        if self.base_timeframe not in df_dict:
            raise ValueError(f"基准时间框架 {self.base_timeframe} 不存在于数据中")

        logger.info(f"🔄 对齐所有时间框架到 {self.base_timeframe}...")

        # 获取基准时间框架的索引
        base_index = df_dict[self.base_timeframe].index

        aligned_dict = {}

        for tf, df in df_dict.items():
            if tf == self.base_timeframe:
                # 基准时间框架不需要对齐
                aligned_dict[tf] = df
            else:
                # 其他时间框架：reindex到基准索引，使用forward fill
                aligned_df = df.reindex(base_index, method='ffill')

                # 填充缺失值（时间框架开始前的数据，使用backward fill）
                aligned_df = aligned_df.fillna(method='bfill')

                aligned_dict[tf] = aligned_df

                logger.debug(f"   对齐 {tf}: {len(df)} → {len(aligned_df)} 行")

        logger.info(f"✅ 对齐完成，基准时间框架有 {len(base_index)} 条K线")
        return aligned_dict

    def compute_labels(
        self,
        df: pd.DataFrame,
        direction_threshold: float = 0.005
    ) -> pd.DataFrame:
        """
        计算交易标签（方向分类 + 回报回归）

        Args:
            df: 包含'close'列的DataFrame
            direction_threshold: 方向分类阈值（默认0.5%）

        Returns:
            添加了 'target_direction' 和 'target_return' 列的DataFrame
        """
        if 'close' not in df.columns:
            raise ValueError("DataFrame缺少'close'列")

        logger.info(f"🔄 计算标签（阈值: {direction_threshold*100:.2f}%）...")

        # 使用Numba加速计算
        close_prices = df['close'].values
        target_return, target_direction = compute_labels_numba(
            close_prices,
            direction_threshold
        )

        # 将结果添加到DataFrame（最后一行无标签）
        df_with_labels = df.copy()
        df_with_labels['target_return'] = np.append(target_return, np.nan)
        df_with_labels['target_direction'] = np.append(target_direction, np.nan)

        # 移除最后一行（无标签）
        df_with_labels = df_with_labels[:-1].copy()

        # 统计标签分布
        direction_counts = df_with_labels['target_direction'].value_counts().sort_index()
        logger.info(f"✅ 标签计算完成（{len(df_with_labels)} 行）")
        logger.info(f"   方向分布: {dict(direction_counts)}")

        return df_with_labels

    def normalize_features(
        self,
        df: pd.DataFrame,
        feature_cols: list,
        use_numba: bool = True
    ) -> pd.DataFrame:
        """
        标准化特征到 [0, 1] 范围（MinMax标准化）

        Args:
            df: 包含特征的DataFrame
            feature_cols: 需要标准化的特征列名列表
            use_numba: 是否使用Numba加速（默认True）

        Returns:
            标准化后的DataFrame（修改feature_cols列）
        """
        if not feature_cols:
            logger.warning("⚠️ 特征列表为空，跳过标准化")
            return df

        logger.info(f"🔄 标准化 {len(feature_cols)} 个特征到 [0, 1] 范围...")

        df_normalized = df.copy()

        # 提取特征矩阵
        feature_matrix = df_normalized[feature_cols].values

        # 使用Numba或sklearn标准化
        if use_numba:
            scaled_features = minmax_scale_numba(feature_matrix)
        else:
            from sklearn.preprocessing import MinMaxScaler
            scaler = MinMaxScaler()
            scaled_features = scaler.fit_transform(feature_matrix)

        # 更新DataFrame
        df_normalized[feature_cols] = scaled_features

        logger.info(f"✅ 特征标准化完成")
        return df_normalized

    def add_metadata_features(
        self,
        df: pd.DataFrame,
        coin_id: int
    ) -> pd.DataFrame:
        """
        添加元数据特征（timestamp, coin_id）

        Args:
            df: DataFrame（必须有时间索引）
            coin_id: 币种编码（0=BTC, 1=ETH, 2=SOL）

        Returns:
            添加了 'timestamp' 和 'coin_id' 列的DataFrame
        """
        df_with_meta = df.copy()

        # 添加timestamp（Unix时间戳）
        if isinstance(df_with_meta.index, pd.DatetimeIndex):
            df_with_meta['timestamp'] = df_with_meta.index.astype(np.int64) // 10**9
        elif 'timestamp' not in df_with_meta.columns:
            raise ValueError("DataFrame没有时间索引且缺少'timestamp'列")

        # 添加coin_id
        df_with_meta['coin_id'] = coin_id

        return df_with_meta
