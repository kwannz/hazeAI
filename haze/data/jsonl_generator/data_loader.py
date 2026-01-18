"""
JSONL数据生成器 - 数据加载模块

负责从Freqtrade数据目录加载多时间框架OHLCV数据
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from .config import TIMEFRAMES


logger = logging.getLogger(__name__)


class JSONLDataLoader:
    """
    JSONL数据加载器

    封装MultiTimeframeDataLoader，提供简化的接口用于加载训练数据
    """

    def __init__(self):
        """初始化数据加载器"""
        self.loader = MultiTimeframeDataLoader()

    def load_pair_data(
        self,
        pair: str,
        timeframes: Optional[List[str]] = None,
        datadir: Path = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        加载单个交易对的多时间框架数据

        Args:
            pair: 交易对名称（如 'BTC/USDT:USDT'）
            timeframes: 时间框架列表（默认使用配置中的12个时间框架）
            datadir: 数据目录路径
            start_date: 起始日期（可选，格式：'YYYYMMDD'）
            end_date: 结束日期（可选，格式：'YYYYMMDD'）

        Returns:
            Dict[str, pd.DataFrame]: 时间框架 -> DataFrame 的映射
                每个DataFrame包含 ['timestamp', 'open', 'high', 'low', 'close', 'volume'] 列

        Raises:
            ValueError: 如果数据目录不存在或没有加载到任何数据
        """
        if timeframes is None:
            timeframes = TIMEFRAMES

        if datadir is None:
            raise ValueError("数据目录路径不能为空")

        if not datadir.exists():
            raise ValueError(f"数据目录不存在: {datadir}")

        logger.info(f"🔄 开始加载 {pair} 的 {len(timeframes)} 个时间框架数据...")
        logger.info(f"   数据目录: {datadir}")
        if start_date or end_date:
            logger.info(f"   时间范围: {start_date or '无限'} ~ {end_date or '无限'}")

        # 调用底层加载器
        df_dict = self.loader.load_multiple_timeframes(
            pair=pair,
            timeframes=timeframes,
            datadir=datadir,
            start_date=start_date,
            end_date=end_date,
        )

        if not df_dict:
            raise ValueError(f"未能加载 {pair} 的任何时间框架数据")

        # 记录加载统计
        loaded_count = len(df_dict)
        failed_count = len(timeframes) - loaded_count

        logger.info(f"✅ {pair} 数据加载完成:")
        for tf, df in df_dict.items():
            logger.info(f"   ✅ {tf}: {len(df)} 条K线")

        if failed_count > 0:
            failed_tfs = set(timeframes) - set(df_dict.keys())
            logger.warning(f"⚠️  {failed_count} 个时间框架加载失败: {failed_tfs}")

        return df_dict

    def validate_data(
        self,
        df_dict: Dict[str, pd.DataFrame],
        min_rows: int = 1000
    ) -> bool:
        """
        验证加载的数据质量

        Args:
            df_dict: 时间框架数据字典
            min_rows: 每个时间框架的最小行数要求

        Returns:
            bool: 数据是否通过验证
        """
        if not df_dict:
            logger.error("❌ 数据字典为空")
            return False

        all_valid = True

        for tf, df in df_dict.items():
            # 检查行数
            if len(df) < min_rows:
                logger.warning(f"⚠️  {tf}: 数据量不足 ({len(df)} < {min_rows} 行)")
                all_valid = False

            # 检查必需列（timestamp可能是索引或列）
            required_cols = ['open', 'high', 'low', 'close', 'volume']

            # 检查timestamp：可能是索引或列
            has_timestamp = False
            if isinstance(df.index, pd.DatetimeIndex):
                has_timestamp = True  # timestamp是索引
            elif 'timestamp' in df.columns:
                has_timestamp = True  # timestamp是列
                required_cols.append('timestamp')

            if not has_timestamp:
                logger.error(f"❌ {tf}: 缺少timestamp（作为索引或列）")
                all_valid = False

            # 检查其他必需列
            missing_cols = set(required_cols) - set(df.columns)
            if missing_cols:
                logger.error(f"❌ {tf}: 缺少必需列 {missing_cols}")
                all_valid = False
                continue  # 跳过空值检查（因为列不存在）

            # 检查空值
            null_counts = df[required_cols].isnull().sum()
            if null_counts.any():
                logger.warning(f"⚠️  {tf}: 发现空值:\n{null_counts[null_counts > 0]}")
                all_valid = False

        if all_valid:
            logger.info("✅ 数据质量验证通过")
        else:
            logger.warning("⚠️  数据质量验证未完全通过")

        return all_valid
