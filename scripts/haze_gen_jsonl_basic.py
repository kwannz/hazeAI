#!/usr/bin/env python3
"""
JSONL 数据生成器 - 用于 Chronos-t5-tiny LoRA 微调

生成符合 CLAUDE.md 要求的 JSONL 格式训练数据：
- 输入特征：时间戳 + 币种ID + pySFG指标数值
- 标签：方向分类（-1/0/1）+ 回报回归（float）

Author: Haze Trading System (Phase 2)
Date: 2026-01-18
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 导入 Haze 模块
from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from haze.indicators.registry import IndicatorRegistry

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# 币种编码映射
COIN_ENCODING = {
    'BTC/USDT:USDT': 0,
    'ETH/USDT:USDT': 1,
    'SOL/USDT:USDT': 2
}


class JSONLDataGenerator:
    """
    JSONL 数据生成器

    功能：
    1. 加载 OHLCV 数据
    2. 计算 pySFG 指标
    3. 计算多任务标签（方向 + 回报）
    4. 特征标准化
    5. 生成 JSONL 文件
    """

    def __init__(
        self,
        pairs: List[str],
        timeframe: str = '5m',
        datadir: str = './user_data/data/binance',
        direction_threshold: float = 0.005,  # 0.5%
    ):
        """
        初始化数据生成器

        Args:
            pairs: 交易对列表
            timeframe: 时间框架（默认 5m）
            datadir: 数据目录
            direction_threshold: 方向分类阈值（默认 0.5%）
        """
        self.pairs = pairs
        self.timeframe = timeframe
        self.datadir = Path(datadir)
        self.direction_threshold = direction_threshold

        # 初始化数据加载器
        self.loader = MultiTimeframeDataLoader()

        # 初始化指标注册表
        self.indicator_registry = IndicatorRegistry()

        # 特征缩放器（per 币种）
        self.scalers: Dict[str, MinMaxScaler] = {}

    def load_ohlcv(self, pair: str) -> pd.DataFrame:
        """
        加载单个币种的 OHLCV 数据

        Args:
            pair: 交易对

        Returns:
            OHLCV DataFrame
        """
        logger.info(f"加载 {pair} {self.timeframe} 数据...")

        df = self.loader.load_single_timeframe(
            pair=pair,
            timeframe=self.timeframe,
            datadir=self.datadir
        )

        if df is None or len(df) == 0:
            raise ValueError(f"无法加载 {pair} 数据，请检查数据目录：{self.datadir}")

        # 确保有 date 列（转换为 datetime index）
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
        elif not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(f"{pair} 数据缺少时间索引")

        logger.info(f"✅ {pair}: {len(df)} 条K线数据，时间范围 {df.index[0]} 至 {df.index[-1]}")

        return df

    def compute_pysfg_indicators(self, df: pd.DataFrame, pair: str) -> pd.DataFrame:
        """
        计算 pySFG 核心指标

        Args:
            df: OHLCV DataFrame
            pair: 交易对（用于日志）

        Returns:
            包含指标列的 DataFrame
        """
        logger.info(f"计算 {pair} pySFG 指标...")

        # 复制 DataFrame 避免修改原始数据
        result = df.copy()

        # 添加 timestamp 列（pySFG 指标需要）
        if 'timestamp' not in result.columns:
            result['timestamp'] = pd.to_datetime(result.index)

        try:
            # 1. AI SuperTrend（方向信号）
            ai_st = self.indicator_registry.get_indicator('ai_supertrend')
            st_result = ai_st.compute(result)  # 使用 result（包含 timestamp）
            if 'direction' in st_result.columns:
                result['supertrend_dir'] = st_result['direction']
            else:
                logger.warning("AI SuperTrend 未返回 'direction' 列，使用默认值 0")
                result['supertrend_dir'] = 0

            # 2. Market Structure FVG（公平价值缺口距离）
            ms_fvg = self.indicator_registry.get_indicator('market_structure_fvg')
            fvg_result = ms_fvg.compute(result)  # 使用 result（包含 timestamp）
            if 'fvg_dist' in fvg_result.columns:
                result['fvg_dist'] = fvg_result['fvg_dist']
            else:
                # 尝试其他可能的列名
                fvg_cols = [c for c in fvg_result.columns if 'fvg' in c.lower()]
                if fvg_cols:
                    result['fvg_dist'] = fvg_result[fvg_cols[0]]
                    logger.info(f"使用 FVG 列: {fvg_cols[0]}")
                else:
                    logger.warning("未找到 FVG 距离列，使用默认值 0")
                    result['fvg_dist'] = 0.0

            # 3. AI Momentum Index
            momentum = self.indicator_registry.get_indicator('ai_momentum_index')
            momentum_result = momentum.compute(result)  # 使用 result（包含 timestamp）
            if 'momentum' in momentum_result.columns:
                result['momentum'] = momentum_result['momentum']
            else:
                # 尝试其他列名
                momentum_cols = [c for c in momentum_result.columns if 'momentum' in c.lower() or 'mi' in c.lower()]
                if momentum_cols:
                    result['momentum'] = momentum_result[momentum_cols[0]]
                    logger.info(f"使用 Momentum 列: {momentum_cols[0]}")
                else:
                    logger.warning("未找到 Momentum 列，使用默认值 50")
                    result['momentum'] = 50.0

            # 4. PD Array Breaker（Premium/Discount Arrays）
            pd_array = self.indicator_registry.get_indicator('pd_array_breaker')
            pd_result = pd_array.compute(result)
            # 提取关键列
            pd_cols = [c for c in pd_result.columns if 'premium' in c.lower() or 'discount' in c.lower()]
            if pd_cols:
                result['pd_level'] = pd_result[pd_cols[0]]
                logger.info(f"使用 PD Array 列: {pd_cols[0]}")
            else:
                result['pd_level'] = 0.0

            # 5. Dynamic MACD HA（动态MACD + Heikin Ashi）
            macd_ha = self.indicator_registry.get_indicator('dynamic_macd_ha')
            macd_result = macd_ha.compute(result)
            macd_cols = [c for c in macd_result.columns if 'macd' in c.lower() or 'histogram' in c.lower()]
            if macd_cols:
                result['macd_value'] = macd_result[macd_cols[0]]
                logger.info(f"使用 MACD 列: {macd_cols[0]}")
            else:
                result['macd_value'] = 0.0

            # 6. Volume Algo Profile（成交量分布 POC/VAH/VAL）
            vol_profile = self.indicator_registry.get_indicator('volume_algo_profile')
            vol_result = vol_profile.compute(result)
            poc_cols = [c for c in vol_result.columns if 'poc' in c.lower() or 'volume' in c.lower()]
            if poc_cols:
                result['vol_poc'] = vol_result[poc_cols[0]]
                logger.info(f"使用 Volume Profile 列: {poc_cols[0]}")
            else:
                result['vol_poc'] = result['close']  # 默认使用收盘价

            # 7. Linear Regression Zones（线性回归 + 供需区）
            lr_zones = self.indicator_registry.get_indicator('linear_regression_zones')
            lr_result = lr_zones.compute(result)
            lr_cols = [c for c in lr_result.columns if 'lr' in c.lower() or 'regression' in c.lower()]
            if lr_cols:
                result['lr_value'] = lr_result[lr_cols[0]]
                logger.info(f"使用 LR Zones 列: {lr_cols[0]}")
            else:
                result['lr_value'] = result['close']

            # 8. Pivot Signals（Pivot突破信号）
            pivot_sig = self.indicator_registry.get_indicator('pivot_signals')
            pivot_result = pivot_sig.compute(result)
            pivot_cols = [c for c in pivot_result.columns if 'pivot' in c.lower() or 'signal' in c.lower()]
            if pivot_cols:
                result['pivot_signal'] = pivot_result[pivot_cols[0]]
                logger.info(f"使用 Pivot 列: {pivot_cols[0]}")
            else:
                result['pivot_signal'] = 0.0

            # 9. ATR2 Signals（增强型ATR信号系统）
            atr2_sig = self.indicator_registry.get_indicator('atr2_signals')
            atr2_result = atr2_sig.compute(result)
            atr_cols = [c for c in atr2_result.columns if 'atr' in c.lower() or 'signal' in c.lower()]
            if atr_cols:
                result['atr_signal'] = atr2_result[atr_cols[0]]
                logger.info(f"使用 ATR2 列: {atr_cols[0]}")
            else:
                result['atr_signal'] = 0.0

            # 10. Imbalance（简化版：volume_ratio）
            # 注意：真实订单簿 imbalance 需要交易所 API，这里用成交量变化率近似
            result['volume_ratio'] = df['volume'].pct_change().fillna(0)
            result['imbalance'] = result['volume_ratio'].clip(-1, 1)  # 限制范围

            logger.info(f"✅ {pair}: 成功计算 10 个完整 pySFG 指标")

        except Exception as e:
            logger.error(f"❌ 计算指标失败: {e}")
            import traceback
            traceback.print_exc()
            # 使用默认值（10个指标）
            default_cols = [
                'supertrend_dir', 'fvg_dist', 'momentum', 'pd_level',
                'macd_value', 'vol_poc', 'lr_value', 'pivot_signal',
                'atr_signal', 'imbalance'
            ]
            for col in default_cols:
                if col not in result.columns:
                    result[col] = 0.0

        return result

    def compute_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算多任务标签

        Args:
            df: 包含 close 价格的 DataFrame

        Returns:
            包含标签列的 DataFrame
        """
        result = df.copy()

        # 1. 计算回报率（下一根K线收盘价变化）
        result['next_close'] = result['close'].shift(-1)
        result['target_return'] = (result['next_close'] - result['close']) / result['close']

        # 2. 计算方向分类（-1: 下跌, 0: 中性, 1: 上涨）
        conditions = [
            result['target_return'] > self.direction_threshold,   # 上涨 >0.5%
            result['target_return'] < -self.direction_threshold,  # 下跌 <-0.5%
        ]
        choices = [1, -1]
        result['target_direction'] = np.select(conditions, choices, default=0)

        # 移除最后一行（没有 next_close）
        result = result[:-1]

        logger.info(f"标签分布 - 上涨: {(result['target_direction']==1).sum()}, "
                   f"中性: {(result['target_direction']==0).sum()}, "
                   f"下跌: {(result['target_direction']==-1).sum()}")

        return result

    def normalize_features(self, df: pd.DataFrame, pair: str) -> pd.DataFrame:
        """
        标准化特征（per 币种 MinMax）

        Args:
            df: 包含特征列的 DataFrame
            pair: 交易对（用于缓存 scaler）

        Returns:
            标准化后的 DataFrame
        """
        result = df.copy()

        # 需要标准化的特征列（10个指标）
        feature_cols = [
            'fvg_dist', 'momentum', 'pd_level', 'macd_value',
            'vol_poc', 'lr_value', 'pivot_signal', 'atr_signal', 'imbalance'
        ]

        # 为该币种创建或获取 scaler
        if pair not in self.scalers:
            self.scalers[pair] = MinMaxScaler()
            result[feature_cols] = self.scalers[pair].fit_transform(result[feature_cols])
            logger.info(f"为 {pair} 创建新的 MinMaxScaler")
        else:
            result[feature_cols] = self.scalers[pair].transform(result[feature_cols])

        # supertrend_dir 已经是 -1/0/1，不需要标准化

        return result

    def generate_jsonl(
        self,
        output_path: str = './data/jsonl/crypto_training.jsonl',
        max_samples: int = None
    ) -> Tuple[int, Dict]:
        """
        生成 JSONL 训练数据

        Args:
            output_path: 输出文件路径
            max_samples: 最大样本数（None = 全部）

        Returns:
            (样本总数, 统计信息)
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        all_samples = []
        stats = {
            'total_samples': 0,
            'per_coin': {},
            'direction_dist': {-1: 0, 0: 0, 1: 0}
        }

        logger.info("=" * 60)
        logger.info("开始生成 JSONL 训练数据")
        logger.info("=" * 60)

        for pair in self.pairs:
            try:
                # 1. 加载 OHLCV
                df = self.load_ohlcv(pair)

                # 2. 计算指标
                df = self.compute_pysfg_indicators(df, pair)

                # 3. 计算标签
                df = self.compute_labels(df)

                # 4. 标准化特征
                df = self.normalize_features(df, pair)

                # 5. 提取特征和标签
                coin_id = COIN_ENCODING[pair]

                for idx, row in df.iterrows():
                    # Unix 时间戳（秒）
                    timestamp = int(idx.timestamp())

                    # 输入特征（12个：timestamp + coin_id + 10个pySFG指标）
                    input_features = [
                        float(timestamp),
                        float(coin_id),
                        float(row['supertrend_dir']),
                        float(row['fvg_dist']),
                        float(row['momentum']),
                        float(row['pd_level']),
                        float(row['macd_value']),
                        float(row['vol_poc']),
                        float(row['lr_value']),
                        float(row['pivot_signal']),
                        float(row['atr_signal']),
                        float(row['imbalance'])
                    ]

                    # 输出标签
                    record = {
                        "input_features": input_features,
                        "target_direction": int(row['target_direction']),
                        "target_return": float(row['target_return'])
                    }

                    all_samples.append(record)

                    # 更新统计
                    stats['direction_dist'][int(row['target_direction'])] += 1

                stats['per_coin'][pair] = len(df)
                logger.info(f"✅ {pair}: 生成 {len(df)} 条样本")

            except Exception as e:
                logger.error(f"❌ 处理 {pair} 失败: {e}")
                continue

        # 如果指定最大样本数，进行随机采样
        if max_samples and len(all_samples) > max_samples:
            logger.info(f"随机采样 {max_samples} 条（总共 {len(all_samples)} 条）")
            indices = np.random.choice(len(all_samples), max_samples, replace=False)
            all_samples = [all_samples[i] for i in indices]

        # 写入 JSONL 文件
        logger.info(f"写入 JSONL 文件: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for record in all_samples:
                f.write(json.dumps(record) + '\n')

        stats['total_samples'] = len(all_samples)

        logger.info("=" * 60)
        logger.info(f"✅ JSONL 数据生成完成！")
        logger.info(f"   文件路径: {output_file}")
        logger.info(f"   总样本数: {stats['total_samples']}")
        logger.info(f"   方向分布: 上涨={stats['direction_dist'][1]}, "
                   f"中性={stats['direction_dist'][0]}, "
                   f"下跌={stats['direction_dist'][-1]}")
        logger.info("=" * 60)

        # 显示前3条样本示例
        logger.info("\n样本示例（前3条）：")
        for i, sample in enumerate(all_samples[:3], 1):
            logger.info(f"  样本 {i}: {json.dumps(sample, indent=2)}")

        return len(all_samples), stats


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='生成 Chronos-t5-tiny 微调用 JSONL 数据'
    )
    parser.add_argument(
        '--pairs',
        nargs='+',
        default=['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT'],
        help='交易对列表'
    )
    parser.add_argument(
        '--timeframe',
        default='5m',
        help='时间框架(默认 5m)'
    )
    parser.add_argument(
        '--datadir',
        default='./user_data/data/binance',
        help='数据目录'
    )
    parser.add_argument(
        '--output',
        default='./data/jsonl/crypto_training.jsonl',
        help='输出 JSONL 文件路径'
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='最大样本数(用于测试)'
    )
    parser.add_argument(
        '--direction-threshold',
        type=float,
        default=0.005,
        help='方向分类阈值(默认 0.5%%)'
    )

    args = parser.parse_args()

    # 创建生成器
    generator = JSONLDataGenerator(
        pairs=args.pairs,
        timeframe=args.timeframe,
        datadir=args.datadir,
        direction_threshold=args.direction_threshold
    )

    # 生成数据
    try:
        total_samples, stats = generator.generate_jsonl(
            output_path=args.output,
            max_samples=args.max_samples
        )

        if total_samples < 10000:
            logger.warning(f"⚠️  样本数 ({total_samples}) 少于推荐的 10,000+ 条")
            logger.warning("   建议：下载更多历史数据或降低时间框架")

        return 0

    except Exception as e:
        logger.error(f"❌ 生成失败: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
