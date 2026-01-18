"""
Multi-Timeframe Data Loader for Haze Trading System

This module provides utilities for loading, aligning, and processing
trading data across multiple timeframes (1m to 3d) for model training
and inference.

Key Features:
- Load OHLCV data from Freqtrade data directories
- Align multiple timeframes to a common index
- Compute 50 core features per timeframe
- Generate multi-task labels (direction, return, volatility)
- Build 3D datasets: (n_samples, n_timeframes, n_features)

Author: Haze Trading System
Date: 2026-01-17
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from numba import jit, prange

# Configure logging
logger = logging.getLogger(__name__)

# Define standard timeframes
TIMEFRAMES = ['1m', '3m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '3d']

# Adaptive lookback configuration by timeframe (reduces data loss at feature computation)
LOOKBACK_CONFIG = {
    '1m': 24,      # 24 minutes baseline
    '3m': 24,      # 72 minutes
    '5m': 24,      # 120 minutes = 2 hours
    '15m': 24,     # 6 hours
    '30m': 24,     # 12 hours
    '1h': 48,      # 48 hours = 2 days
    '2h': 48,      # 4 days
    '4h': 48,      # 8 days
    '6h': 32,      # 8 days
    '12h': 24,     # 12 days
    '1d': 96,      # 96 days
    '3d': 64,      # 192 days
    '1w': 32,      # 224 days
}


# ========== Numba加速函数 ==========

@jit(nopython=True, parallel=True, cache=True)
def standardize_3d_numba(X: np.ndarray) -> np.ndarray:
    """
    Numba加速的3D数组标准化（StandardScaler）- 性能优化版本

    对每个特征（跨所有样本和时间框架）进行Z-score标准化。
    使用Welford在线算法合并均值和方差计算，减少内存遍历次数。

    Args:
        X: 3D数组 shape (n_samples, n_timeframes, n_features)

    Returns:
        X_scaled: 标准化后的3D数组（相同shape）
    """
    n_samples, n_timeframes, n_features = X.shape
    X_scaled = np.zeros_like(X)

    # 并行处理每个特征
    for feat_idx in prange(n_features):
        # 使用Welford在线算法合并均值和方差计算（减少遍历次数）
        count = 0
        mean = 0.0
        m2 = 0.0  # 方差的累积量

        # 第一遍：同时计算均值和方差（Welford在线算法）
        for i in range(n_samples):
            for j in range(n_timeframes):
                val = X[i, j, feat_idx]
                if not np.isnan(val):
                    count += 1
                    delta = val - mean
                    mean += delta / count
                    delta2 = val - mean
                    m2 += delta * delta2

        if count > 0:
            # 计算标准差
            std = np.sqrt(m2 / count) if count > 1 else 0.0

            # 第二遍：标准化
            if std > 1e-8:
                for i in range(n_samples):
                    for j in range(n_timeframes):
                        val = X[i, j, feat_idx]
                        if not np.isnan(val):
                            X_scaled[i, j, feat_idx] = (val - mean) / std
                        else:
                            X_scaled[i, j, feat_idx] = 0.0
            else:
                # 所有值相同，设为0
                X_scaled[:, :, feat_idx] = 0.0
        else:
            # 全部是NaN，设为0
            X_scaled[:, :, feat_idx] = 0.0

    return X_scaled


class MultiTimeframeDataLoader:
    """
    Loader for multi-timeframe trading data.

    Handles loading, alignment, feature computation, and dataset construction
    for multiple trading pairs across different timeframes.
    """

    def __init__(self):
        """Initialize the MultiTimeframeDataLoader."""
        self.logger = logging.getLogger(self.__class__.__name__)

    def load_single_timeframe(
        self,
        pair: str,
        timeframe: str,
        datadir: Path,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Load data for a single timeframe from Freqtrade data directory.

        Args:
            pair: Trading pair (e.g., 'BTC/USDT:USDT')
            timeframe: Timeframe string (e.g., '1h', '15m')
            datadir: Path to Freqtrade data directory
            start_date: Start date filter (format: 'YYYYMMDD')
            end_date: End date filter (format: 'YYYYMMDD')

        Returns:
            DataFrame with OHLCV data and datetime index, or None if load fails
        """
        # Convert pair format for file naming (replace '/' and ':' with '_')
        pair_filename = pair.replace('/', '_').replace(':', '_')

        # Try futures subdirectory first (Binance futures format)
        futures_dir = datadir / 'futures'
        paths_to_try = [
            # Format 1: futures/{PAIR}-{TF}-futures.feather
            (futures_dir / f"{pair_filename}-{timeframe}-futures.feather", 'feather'),
            # Format 2: futures/{PAIR}-{TF}-futures.json
            (futures_dir / f"{pair_filename}-{timeframe}-futures.json", 'json'),
            # Format 3: {PAIR}-{TF}.feather (fallback)
            (datadir / f"{pair_filename}-{timeframe}.feather", 'feather'),
            # Format 4: {PAIR}-{TF}.json (fallback)
            (datadir / f"{pair_filename}-{timeframe}.json", 'json'),
        ]

        df = None

        # Try loading from each path
        for file_path, file_format in paths_to_try:
            if file_path.exists():
                try:
                    if file_format == 'feather':
                        df = pd.read_feather(file_path)
                    else:
                        df = pd.read_json(file_path)
                    self.logger.debug(f"Loaded {pair} {timeframe} from {file_format.upper()}: {len(df)} rows")
                    break
                except Exception as e:
                    self.logger.warning(f"Failed to load {file_format} file {file_path}: {e}")
                    continue

        # If no format found
        if df is None:
            tried_files = [p.name for p, _ in paths_to_try]
            self.logger.warning(
                f"Data file not found for {pair} {timeframe} in {datadir}. "
                f"Tried: {', '.join(tried_files[:2])} and fallback formats"
            )
            return None

        # Ensure datetime index
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], unit='ms' if df['date'].dtype == 'int64' else None)
            df.set_index('date', inplace=True)
        elif not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        # Filter by date range (handle timezone-aware datetimes)
        if start_date:
            start_dt = pd.to_datetime(start_date, format='%Y%m%d', utc=True)
            df = df[df.index >= start_dt]

        if end_date:
            end_dt = pd.to_datetime(end_date, format='%Y%m%d', utc=True)
            df = df[df.index <= end_dt]

        # Validate required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            self.logger.error(f"Missing required columns {missing_cols} in {pair} {timeframe}")
            return None

        return df

    def load_multiple_timeframes(
        self,
        pair: str,
        timeframes: List[str],
        datadir: Path,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Load OHLCV data for multiple timeframes for a single trading pair.

        This is a convenience method that calls load_single_timeframe()
        for each timeframe and returns a dictionary of DataFrames.

        Args:
            pair: Trading pair (e.g., 'BTC/USDT:USDT')
            timeframes: List of timeframe strings (e.g., ['1m', '5m', '1h', '1d'])
            datadir: Path to Freqtrade data directory
            start_date: Optional start date filter (format: 'YYYYMMDD')
            end_date: Optional end date filter (format: 'YYYYMMDD')

        Returns:
            Dictionary mapping timeframe string to DataFrame with OHLCV data.
            Missing/failed timeframes are excluded from the result.

        Example:
            >>> loader = MultiTimeframeDataLoader()
            >>> df_dict = loader.load_multiple_timeframes(
            ...     pair='BTC/USDT:USDT',
            ...     timeframes=['5m', '1h', '4h', '1d'],
            ...     datadir=Path('user_data/data/binance')
            ... )
            >>> print(df_dict.keys())
            dict_keys(['5m', '1h', '4h', '1d'])
        """
        self.logger.info(
            f"Loading {len(timeframes)} timeframes for {pair}"
        )

        result: Dict[str, pd.DataFrame] = {}
        loaded_count = 0
        failed_count = 0

        for tf in timeframes:
            df = self.load_single_timeframe(
                pair=pair,
                timeframe=tf,
                datadir=datadir,
                start_date=start_date,
                end_date=end_date,
            )

            if df is not None and len(df) > 0:
                result[tf] = df
                loaded_count += 1
                self.logger.debug(f"  {tf}: {len(df)} rows loaded")
            else:
                failed_count += 1
                self.logger.warning(f"  {tf}: Failed to load or empty data")

        self.logger.info(
            f"Loaded {loaded_count}/{len(timeframes)} timeframes "
            f"({failed_count} failed)"
        )

        return result

    def align_timeframes(self, tf_data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """
        Align multiple timeframe DataFrames to a common time index.

        Uses forward-fill to handle missing values in higher timeframes.
        The common index is based on the shortest timeframe (highest frequency).

        Args:
            tf_data_dict: Dictionary mapping timeframe -> DataFrame

        Returns:
            Dictionary of aligned DataFrames with common index
        """
        if not tf_data_dict:
            self.logger.warning("Empty timeframe data dictionary provided")
            return {}

        # FIX: Select the FINEST granularity timeframe (not the one with min rows)
        # Priority: 1m > 3m > 5m > ... > 3d
        TF_PRIORITY = [
            '1m', '3m', '5m', '15m', '30m', '1h', '2h',
            '4h', '6h', '12h', '1d', '3d'
        ]

        available_tfs = [tf for tf in TF_PRIORITY if tf in tf_data_dict]
        if not available_tfs:
            self.logger.warning("No timeframes available in priority list")
            return {}

        # Select the FINEST (most granular) timeframe
        reference_tf = available_tfs[0]  # 1m if available, else 3m, etc.
        reference_index = tf_data_dict[reference_tf].index

        self.logger.info(
            f"Aligning {len(tf_data_dict)} timeframes to reference: {reference_tf} "
            f"({len(reference_index)} rows)"
        )

        aligned_dict = {}

        for tf, df in tf_data_dict.items():
            try:
                # Reindex to common index and forward-fill
                aligned_df = df.reindex(reference_index, method='ffill')

                # Check for excessive missing data
                missing_pct = aligned_df.isnull().sum().sum() / (aligned_df.shape[0] * aligned_df.shape[1])
                if missing_pct > 0.5:
                    self.logger.warning(
                        f"High missing data ({missing_pct:.1%}) after aligning {tf}"
                    )

                aligned_dict[tf] = aligned_df
                self.logger.debug(f"Aligned {tf}: {len(aligned_df)} rows")

            except Exception as e:
                self.logger.error(f"Failed to align timeframe {tf}: {e}")
                continue

        return aligned_dict

    def compute_features_for_timeframe(
        self,
        df: pd.DataFrame,
        timeframe: str
    ) -> pd.DataFrame:
        """
        Compute 50 core features for a single timeframe.

        Features include:
        - Returns (1-period, multi-period)
        - Volatility (rolling std)
        - Volume z-scores
        - Price momentum indicators
        - OHLC ratios

        Args:
            df: DataFrame with OHLCV columns
            timeframe: Timeframe string (for logging/debugging)

        Returns:
            DataFrame with additional feature columns
        """
        self.logger.debug(f"Computing features for {timeframe}")

        try:
            df = df.copy()

            # Use module-level lookback configuration
            lookback = LOOKBACK_CONFIG.get(timeframe, 48)
            lookback_half = lookback // 2
            lookback_quarter = lookback // 4
            lookback_eighth = max(lookback // 8, 3)

            self.logger.debug(f"Timeframe {timeframe}: using adaptive lookback={lookback}")

            # === Basic Returns ===
            df['ret_1'] = df['close'].pct_change()
            df['ret_3'] = df['close'].pct_change(lookback_eighth)
            df['ret_6'] = df['close'].pct_change(lookback_quarter // 2)
            df['ret_12'] = df['close'].pct_change(lookback_quarter)
            df['ret_24'] = df['close'].pct_change(lookback_half)

            # === Volatility (adaptive) ===
            df['vol_12'] = df['close'].rolling(lookback_quarter).std()
            df['vol_24'] = df['close'].rolling(lookback_half).std()
            df['vol_48'] = df['close'].rolling(lookback).std()
            df['vol_96'] = df['close'].rolling(min(lookback * 2, len(df))).std()

            # === Volume Features (adaptive) ===
            df['volume_ma_24'] = df['volume'].rolling(lookback_half).mean()
            df['volume_z_24'] = (df['volume'] - df['volume'].rolling(lookback_half).mean()) / (
                df['volume'].rolling(lookback_half).std() + 1e-8
            )
            df['volume_z_48'] = (df['volume'] - df['volume'].rolling(lookback).mean()) / (
                df['volume'].rolling(lookback).std() + 1e-8
            )

            # === Momentum (adaptive) ===
            df['mom_12'] = df['close'] - df['close'].shift(lookback_quarter)
            df['mom_24'] = df['close'] - df['close'].shift(lookback_half)
            df['mom_48'] = df['close'] - df['close'].shift(lookback)

            # === OHLC Ratios ===
            df['hl_ratio'] = (df['high'] - df['low']) / (df['close'] + 1e-8)
            df['co_ratio'] = (df['close'] - df['open']) / (df['open'] + 1e-8)
            df['body_ratio'] = abs(df['close'] - df['open']) / (df['high'] - df['low'] + 1e-8)

            # === Moving Averages (adaptive) ===
            df['ma_12'] = df['close'].rolling(lookback_quarter).mean()
            df['ma_24'] = df['close'].rolling(lookback_half).mean()
            df['ma_48'] = df['close'].rolling(lookback).mean()
            df['ma_96'] = df['close'].rolling(min(lookback * 2, len(df))).mean()

            # === Price Relative to MA ===
            df['price_to_ma12'] = df['close'] / (df['ma_12'] + 1e-8) - 1
            df['price_to_ma24'] = df['close'] / (df['ma_24'] + 1e-8) - 1
            df['price_to_ma48'] = df['close'] / (df['ma_48'] + 1e-8) - 1

            # === Rolling Max/Min (adaptive) ===
            df['max_48'] = df['high'].rolling(lookback).max()
            df['min_48'] = df['low'].rolling(lookback).min()
            df['price_to_max48'] = df['close'] / (df['max_48'] + 1e-8) - 1
            df['price_to_min48'] = df['close'] / (df['min_48'] + 1e-8) - 1

            # === RSI-like (simplified, adaptive) ===
            rsi_period = max(lookback_quarter // 2, 7)
            delta = df['close'].diff()
            gain = delta.where(delta > 0, 0).rolling(rsi_period).mean()
            loss = -delta.where(delta < 0, 0).rolling(rsi_period).mean()
            df['rsi_14'] = 100 - (100 / (1 + gain / (loss + 1e-8)))

            # === Volume-Price Trend (adaptive) ===
            df['vpt'] = (df['volume'] * df['ret_1']).cumsum()
            df['vpt_z_48'] = (df['vpt'] - df['vpt'].rolling(lookback).mean()) / (
                df['vpt'].rolling(lookback).std() + 1e-8
            )

            # === Additional Simple Features (to reach 50, adaptive) ===
            df['high_low_range'] = df['high'] - df['low']
            df['range_ma_24'] = df['high_low_range'].rolling(lookback_half).mean()
            df['range_z_24'] = (df['high_low_range'] - df['range_ma_24']) / (
                df['high_low_range'].rolling(lookback_half).std() + 1e-8
            )

            df['close_open_diff'] = df['close'] - df['open']
            df['upper_shadow'] = df['high'] - df[['close', 'open']].max(axis=1)
            df['lower_shadow'] = df[['close', 'open']].min(axis=1) - df['low']

            df['volume_price_corr_12'] = df['volume'].rolling(lookback_quarter).corr(df['close'])
            df['volume_price_corr_24'] = df['volume'].rolling(lookback_half).corr(df['close'])

            df['ret_skew_24'] = df['ret_1'].rolling(lookback_half).skew()
            df['ret_kurt_24'] = df['ret_1'].rolling(lookback_half).kurt()

            df['price_accel'] = df['ret_1'].diff()
            df['volume_accel'] = df['volume'].pct_change().diff()

            # === Additional Momentum (adaptive) ===
            df['ema_12'] = df['close'].ewm(span=lookback_quarter).mean()
            df['ema_26'] = df['close'].ewm(span=lookback_half).mean()
            df['macd'] = df['ema_12'] - df['ema_26']
            df['macd_signal'] = df['macd'].ewm(span=max(lookback_eighth, 5)).mean()
            df['macd_hist'] = df['macd'] - df['macd_signal']

            # === ATR (Average True Range, adaptive) ===
            df['atr_14'] = df['high_low_range'].rolling(rsi_period).mean()

            self.logger.debug(f"Computed {len([c for c in df.columns if c not in ['open', 'high', 'low', 'close', 'volume']])} features for {timeframe}")

            # === 数据清洗：处理 NaN 和 Inf ===
            feature_cols = [c for c in df.columns if c not in ['open', 'high', 'low', 'close', 'volume']]

            # 1. 替换 Inf 为 NaN
            df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

            # 2. 前向填充 NaN（保留时间序列连续性）
            df[feature_cols] = df[feature_cols].ffill()

            # 3. 剩余的 NaN 用 0 填充（数据开始处）
            df[feature_cols] = df[feature_cols].fillna(0)

            # 4. 裁剪极端值到 [-10, 10] 范围（避免梯度爆炸）
            for col in feature_cols:
                df[col] = df[col].clip(-10, 10)

            # 检查是否还有 NaN/Inf
            nan_count = df[feature_cols].isna().sum().sum()
            inf_count = np.isinf(df[feature_cols]).sum().sum()
            if nan_count > 0 or inf_count > 0:
                self.logger.warning(f"{timeframe}: 清洗后仍有 {nan_count} NaN, {inf_count} Inf")

        except Exception as e:
            self.logger.error(f"Feature computation failed for {timeframe}: {e}")
            # Return original df on failure (features will be missing)

        return df

    def build_multi_tf_dataset(
        self,
        pairs: List[str],
        timeframes: List[str],
        datadir: Path,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, Union[np.ndarray, pd.DatetimeIndex, List[str]]]:
        """
        Build a multi-timeframe dataset for model training.

        This is the core method that orchestrates:
        1. Loading data for all pairs and timeframes
        2. Aligning timeframes to common index
        3. Computing features for each timeframe
        4. Stacking into 3D array: (n_samples, n_timeframes, n_features)

        Args:
            pairs: List of trading pairs (e.g., ['BTC/USDT:USDT', 'ETH/USDT:USDT'])
            timeframes: List of timeframes (e.g., TIMEFRAMES)
            datadir: Path to Freqtrade data directory
            start_date: Start date filter (format: 'YYYYMMDD')
            end_date: End date filter (format: 'YYYYMMDD')

        Returns:
            Dictionary containing:
                - 'X': np.ndarray of shape (n_samples, n_timeframes, n_features)
                - 'timestamps': pd.DatetimeIndex of sample timestamps
                - 'pairs': List of pair names for each sample
                - 'feature_names': List of feature column names
        """
        self.logger.info(
            f"Building multi-TF dataset: {len(pairs)} pairs, "
            f"{len(timeframes)} timeframes, period {start_date} to {end_date}"
        )

        all_samples = []
        all_timestamps = []
        all_pair_labels = []
        feature_names = None

        for pair in pairs:
            self.logger.info(f"Processing pair: {pair}")

            # Step 1: Load all timeframes for this pair
            tf_data = {}
            for tf in timeframes:
                df = self.load_single_timeframe(pair, tf, datadir, start_date, end_date)
                if df is not None and len(df) > 0:
                    tf_data[tf] = df

            if not tf_data:
                self.logger.warning(f"No data loaded for {pair}, skipping")
                continue

            # Step 2: Align timeframes
            try:
                aligned_data = self.align_timeframes(tf_data)
            except Exception as e:
                self.logger.error(f"Failed to align timeframes for {pair}: {e}")
                continue

            if not aligned_data:
                self.logger.warning(f"Alignment failed for {pair}, skipping")
                continue

            # Step 3: Compute features for each timeframe
            tf_features = {}
            for tf in timeframes:
                if tf in aligned_data:
                    try:
                        df_with_features = self.compute_features_for_timeframe(
                            aligned_data[tf], tf
                        )
                        tf_features[tf] = df_with_features
                    except Exception as e:
                        self.logger.error(f"Feature computation failed for {pair} {tf}: {e}")
                        continue

            if not tf_features:
                self.logger.warning(f"No features computed for {pair}, skipping")
                continue

            # Step 4: Extract feature columns (exclude OHLCV)
            base_cols = ['open', 'high', 'low', 'close', 'volume']
            first_tf = timeframes[0] if timeframes[0] in tf_features else list(tf_features.keys())[0]
            all_cols = tf_features[first_tf].columns.tolist()
            feature_cols = [c for c in all_cols if c not in base_cols]

            if feature_names is None:
                feature_names = feature_cols
                self.logger.info(f"Using {len(feature_names)} features per timeframe")

            # Step 5: Build 3D array for this pair
            # Shape: (n_samples, n_timeframes, n_features)
            n_samples = len(tf_features[first_tf])
            n_timeframes = len(timeframes)
            n_features = len(feature_names)

            pair_array = np.full((n_samples, n_timeframes, n_features), np.nan)

            for tf_idx, tf in enumerate(timeframes):
                if tf in tf_features:
                    df = tf_features[tf]
                    for feat_idx, feat in enumerate(feature_names):
                        if feat in df.columns:
                            pair_array[:, tf_idx, feat_idx] = df[feat].values

            all_samples.append(pair_array)
            all_timestamps.append(tf_features[first_tf].index)
            all_pair_labels.extend([pair] * n_samples)

            self.logger.info(f"Added {n_samples} samples for {pair}")

        # Step 6: Concatenate all pairs
        if not all_samples:
            self.logger.error("No valid data for any pair, returning empty dataset")
            return {
                'X': np.array([]),
                'timestamps': pd.DatetimeIndex([]),
                'pairs': [],
                'feature_names': [],
            }

        X = np.vstack(all_samples)
        timestamps = pd.DatetimeIndex(np.concatenate(all_timestamps))

        self.logger.info(
            f"Dataset built successfully: shape {X.shape} "
            f"({X.shape[0]} samples, {X.shape[1]} timeframes, {X.shape[2]} features)"
        )

        # === 最终数据归一化（Numba加速StandardScaler）===
        self.logger.info("Normalizing features using Numba-accelerated StandardScaler...")

        # 使用Numba加速的标准化函数
        X = standardize_3d_numba(X)

        # 再次检查并清除 NaN/Inf（兜底处理）
        X = np.nan_to_num(X, nan=0.0, posinf=3.0, neginf=-3.0)

        self.logger.info(f"Numba normalization complete. Data range: [{X.min():.2f}, {X.max():.2f}]")

        return {
            'X': X,
            'timestamps': timestamps,
            'pairs': all_pair_labels,
            'feature_names': feature_names if feature_names else [],
        }


def parse_horizon_to_candles(horizon: str, base_timeframe: str = '1h') -> int:
    """
    Parse horizon string to number of candles.

    Supports patterns:
      - '<N>c'  (candles): Direct candle count (e.g., '36c' → 36)
      - '<N>m'  (minutes): Convert minutes to candles (e.g., '30m' → 30 for 1m TF)
      - '<N>h'  (hours): Convert hours to candles (e.g., '3h' → 3 for 1h TF)
      - '<N>d'  (days): Convert days to candles (e.g., '1d' → 24 for 1h TF)

    Args:
        horizon: Horizon string (e.g., '3h', '30m', '36c')
        base_timeframe: Base timeframe for conversion (e.g., '1h', '5m')

    Returns:
        Number of candles for the horizon

    Examples:
        >>> parse_horizon_to_candles('3h', '1h')
        3
        >>> parse_horizon_to_candles('30m', '5m')
        6
        >>> parse_horizon_to_candles('36c', '1h')
        36
    """
    # Parse horizon suffix
    if horizon.endswith('c') and horizon[:-1].isdigit():
        # Direct candle count
        return int(horizon[:-1])

    if not horizon[:-1].isdigit() or horizon[-1] not in ['m', 'h', 'd']:
        raise ValueError(f"Invalid horizon format: {horizon}. Use '<N>c', '<N>m', '<N>h', or '<N>d'")

    value = int(horizon[:-1])
    unit = horizon[-1]

    # Convert unit to minutes
    if unit == 'm':
        horizon_minutes = value
    elif unit == 'h':
        horizon_minutes = value * 60
    elif unit == 'd':
        horizon_minutes = value * 60 * 24
    else:
        raise ValueError(f"Invalid horizon unit: {unit}")

    # Parse base timeframe to minutes
    tf_map = {
        '1m': 1, '3m': 3, '5m': 5, '15m': 15, '30m': 30,
        '1h': 60, '2h': 120, '4h': 240, '6h': 360, '8h': 480,
        '12h': 720, '1d': 1440, '3d': 4320,
    }

    tf_minutes = tf_map.get(base_timeframe)
    if tf_minutes is None:
        raise ValueError(f"Unsupported base timeframe: {base_timeframe}")

    # Convert to candles
    candles = max(1, horizon_minutes // tf_minutes)
    return candles


def generate_multi_tf_labels(
    df: pd.DataFrame,
    horizon: str = '3h',
    direction_threshold: float = 0.001,
) -> Dict[str, np.ndarray]:
    """
    Generate multi-task labels for supervised learning.

    Creates three types of labels:
    - direction: Binary classification (0=down/neutral, 1=up)
    - return: Continuous future return
    - volatility: Forward volatility (optional)

    Args:
        df: DataFrame with 'close' column and DatetimeIndex
        horizon: Prediction horizon ('1h', '3h', '6h', '12h', '1d')
        direction_threshold: Minimum return magnitude to classify as up/down (0.1% default)

    Returns:
        Dictionary with 'direction', 'return', and 'volatility' arrays
    """
    logger.info(f"Generating labels with horizon={horizon}, threshold={direction_threshold}")

    # Parse horizon to number of periods
    horizon_map = {
        '1h': 1,
        '3h': 3,
        '6h': 6,
        '12h': 12,
        '1d': 24,
        '2d': 48,
        '3d': 72,
    }

    periods = horizon_map.get(horizon, 3)

    # Calculate future return
    future_return = df['close'].pct_change(periods).shift(-periods)

    # Direction label: 1 if return > threshold, 0 otherwise
    direction = (future_return > direction_threshold).astype(int)

    # Volatility: rolling std over the forward window
    volatility = df['close'].pct_change().rolling(periods).std().shift(-periods)

    logger.info(
        f"Generated {len(direction)} labels: "
        f"{direction.sum()} up ({direction.sum()/len(direction):.1%}), "
        f"{len(direction) - direction.sum()} down/neutral"
    )

    return {
        'direction': direction.values,
        'return': future_return.values,
        'volatility': volatility.values,
    }


# === Example Usage ===
if __name__ == "__main__":
    # Configure logging for standalone execution
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Initialize loader
    loader = MultiTimeframeDataLoader()

    # Build dataset
    dataset = loader.build_multi_tf_dataset(
        pairs=['BTC/USDT:USDT', 'ETH/USDT:USDT'],
        timeframes=TIMEFRAMES,
        datadir=Path('user_data/data/binance'),
        start_date='20250116',
        end_date='20250117',
    )

    print(f"\n{'='*60}")
    print(f"Dataset shape: {dataset['X'].shape}")
    print(f"Timestamps: {len(dataset['timestamps'])}")
    print(f"Pairs: {len(set(dataset['pairs']))} unique")
    print(f"Features: {len(dataset['feature_names'])}")
    print(f"{'='*60}\n")

    # Example: Generate labels for the first timeframe
    if len(dataset['timestamps']) > 0:
        # Create a sample DataFrame for label generation
        sample_df = pd.DataFrame({
            'close': np.random.randn(100).cumsum() + 100
        }, index=pd.date_range('2025-01-16', periods=100, freq='1h'))

        labels = generate_multi_tf_labels(sample_df, horizon='3h', direction_threshold=0.001)

        print(f"Label generation example:")
        print(f"  Direction labels: {labels['direction'].shape}")
        print(f"  Return labels: {labels['return'].shape}")
        print(f"  Volatility labels: {labels['volatility'].shape}")
        print(f"  Up ratio: {np.nanmean(labels['direction']):.2%}")
