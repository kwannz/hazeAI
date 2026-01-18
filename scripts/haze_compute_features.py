#!/usr/bin/env python3
"""
特征预计算脚本

功能：从原始OHLCV数据生成50个pySFG特征，用于ML Ensemble训练

用法：
    python scripts/compute_features.py \
        --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
        --timeframe 5m \
        --timerange 20230101-20251231 \
        --datadir user_data/data/binance/futures \
        --output user_data/features/training_data.feather

输出：
    Feather格式文件，包含OHLCV + 50个pySFG特征
"""

import sys
import logging
import argparse
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Optional

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def load_ohlcv_data(
    pairs: List[str],
    timeframe: str,
    datadir: Path,
    timerange: Optional[str] = None
) -> pd.DataFrame:
    """
    加载原始OHLCV数据

    Args:
        pairs: 交易对列表
        timeframe: 时间框架
        datadir: 数据目录
        timerange: 时间范围（格式：20230101-20251231）

    Returns:
        合并后的 DataFrame
    """
    logger.info(f"加载OHLCV数据: {pairs}, {timeframe}, {timerange}")

    all_data = []

    for pair in pairs:
        # Freqtrade 期货数据文件命名
        pair_filename = pair.replace('/', '_').replace(':', '_')
        feather_futures_path = datadir / f"{pair_filename}-{timeframe}-futures.feather"
        feather_path = datadir / f"{pair_filename}-{timeframe}.feather"

        if feather_futures_path.exists():
            logger.info(f"  加载 {pair} (Futures格式)...")
            df = pd.read_feather(feather_futures_path)
        elif feather_path.exists():
            logger.info(f"  加载 {pair} (标准格式)...")
            df = pd.read_feather(feather_path)
        else:
            logger.warning(f"  未找到 {pair} 数据文件，跳过")
            continue

        # 添加交易对标识
        df['pair'] = pair
        all_data.append(df)

    if not all_data:
        raise FileNotFoundError(f"未找到任何数据文件在 {datadir}")

    # 合并数据
    combined_df = pd.concat(all_data, ignore_index=True)

    # 过滤时间范围
    if timerange:
        start_date, end_date = timerange.split('-')
        start_date = pd.Timestamp(datetime.strptime(start_date, '%Y%m%d'), tz='UTC')
        end_date = pd.Timestamp(datetime.strptime(end_date, '%Y%m%d'), tz='UTC')

        combined_df['date'] = pd.to_datetime(combined_df['date'])
        combined_df = combined_df[
            (combined_df['date'] >= start_date) &
            (combined_df['date'] <= end_date)
        ]

    logger.info(f"✓ OHLCV数据加载完成: {len(combined_df)} 行")
    return combined_df


def compute_features_simple(df: pd.DataFrame) -> pd.DataFrame:
    """
    计算简化的基础特征（不依赖完整策略系统）

    这是一个轻量级的特征计算版本，适用于离线训练准备。
    如需完整的50个pySFG特征，建议使用选项A（Freqtrade回测模式）。

    Args:
        df: OHLCV DataFrame

    Returns:
        带基础特征的 DataFrame
    """
    logger.info("计算基础特征...")

    # 基础收益率特征
    df['ret_1'] = df['close'].pct_change()
    df['ret_3'] = df['close'].pct_change(3)
    df['ret_6'] = df['close'].pct_change(6)

    # 波动率特征
    df['vol_48'] = df['ret_1'].rolling(48).std()

    # 成交量特征
    df['volume_z_48'] = (df['volume'] - df['volume'].rolling(48).mean()) / df['volume'].rolling(48).std()

    # 趋势强度（简化版）
    df['trend_strength'] = df['close'].rolling(20).apply(
        lambda x: abs(x.iloc[-1] - x.iloc[0]) / x.std() if x.std() > 0 else 0,
        raw=False
    )

    # VWAP
    df['price_vs_vwap_48'] = df['close'] / (
        (df['close'] * df['volume']).rolling(48).sum() / df['volume'].rolling(48).sum()
    ) - 1

    # 填充NaN
    df = df.fillna(method='bfill').fillna(0)

    logger.info(f"✓ 基础特征计算完成: {len([c for c in df.columns if c not in ['date', 'open', 'high', 'low', 'close', 'volume', 'pair']])} 个特征")

    return df


def compute_features_with_strategy(df: pd.DataFrame, pairs: List[str]) -> pd.DataFrame:
    """
    使用HazeStrategy计算完整的50个pySFG特征

    Args:
        df: OHLCV DataFrame
        pairs: 交易对列表

    Returns:
        带完整pySFG特征的 DataFrame
    """
    logger.info("使用HazeStrategy计算完整特征...")

    try:
        from haze.strategy.haze_strategy import HazeStrategy

        # 初始化策略（干跑模式）
        strategy = HazeStrategy(config={
            'stake_currency': 'USDT',
            'dry_run': True,
            'timeframe': '5m',
        })

        all_features = []

        for pair in pairs:
            pair_df = df[df['pair'] == pair].copy()

            if len(pair_df) < 2000:
                logger.warning(f"  {pair} 数据不足2000行（{len(pair_df)}行），跳过")
                continue

            logger.info(f"  计算 {pair} 的pySFG特征...")

            # 调用策略的populate_indicators
            metadata = {'pair': pair}
            try:
                pair_df = strategy.populate_indicators(pair_df, metadata)
                all_features.append(pair_df)
                logger.info(f"    ✓ {pair} 完成: {pair_df.shape[1]} 列")
            except Exception as exc:
                logger.error(f"    ✗ {pair} 失败: {exc}")
                continue

        if not all_features:
            raise RuntimeError("所有交易对的特征计算均失败")

        # 合并结果
        result_df = pd.concat(all_features, ignore_index=True)

        logger.info(f"✓ 完整特征计算完成: {result_df.shape[1]} 列，{len(result_df)} 行")
        return result_df

    except ImportError as exc:
        logger.error(f"无法导入HazeStrategy: {exc}")
        logger.info("回退到简化特征计算模式")
        return compute_features_simple(df)


def main():
    parser = argparse.ArgumentParser(description='Haze 特征预计算脚本')

    parser.add_argument(
        '--pairs',
        type=str,
        nargs='+',
        default=['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT'],
        help='交易对列表'
    )

    parser.add_argument(
        '--timeframe',
        type=str,
        default='5m',
        help='时间框架（默认：5m）'
    )

    parser.add_argument(
        '--timerange',
        type=str,
        default=None,
        help='时间范围（格式：20230101-20251231）'
    )

    parser.add_argument(
        '--datadir',
        type=str,
        required=True,
        help='数据目录路径'
    )

    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='输出文件路径（Feather格式）'
    )

    parser.add_argument(
        '--mode',
        type=str,
        choices=['simple', 'full'],
        default='full',
        help='特征计算模式：simple=基础特征，full=完整pySFG特征（默认：full）'
    )

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("Haze 特征预计算脚本")
    logger.info("=" * 80)

    # 1. 加载OHLCV数据
    datadir = Path(args.datadir)
    df = load_ohlcv_data(args.pairs, args.timeframe, datadir, args.timerange)

    # 2. 计算特征
    if args.mode == 'full':
        df = compute_features_with_strategy(df, args.pairs)
    else:
        df = compute_features_simple(df)

    # 3. 保存结果
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"保存特征数据到 {output_path}...")
    df.to_feather(output_path)

    # 4. 验证输出
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"✓ 特征数据保存完成:")
    logger.info(f"  - 文件路径: {output_path}")
    logger.info(f"  - 文件大小: {file_size_mb:.2f} MB")
    logger.info(f"  - 数据形状: {df.shape}")
    logger.info(f"  - 特征列数: {df.shape[1] - 6}（OHLCV + pair之外）")
    logger.info(f"  - 时间范围: {df['date'].min()} 至 {df['date'].max()}")

    logger.info("=" * 80)
    logger.info("✓ 特征预计算完成")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
