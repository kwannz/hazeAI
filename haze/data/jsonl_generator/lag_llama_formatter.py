"""
JSONL数据生成器 - Lag-Llama时序窗口格式化器

将单时间点特征转换为Lag-Llama所需的时序窗口格式

数据格式变化：
- 单时间点: [timestamp, coin_id, feat1, ..., feat120]  # 122维
- 时序窗口: [[t-9特征], [t-8特征], ..., [t特征]]      # [context_length, 122]
"""

import logging
from typing import List, Dict

import pandas as pd
import numpy as np

from .config import TOTAL_FEATURE_DIM


logger = logging.getLogger(__name__)


# 默认历史窗口长度（10个5分钟K线 = 50分钟历史）
DEFAULT_CONTEXT_LENGTH = 10


class LagLlamaFormatter:
    """
    Lag-Llama时序窗口格式化器

    将DataFrame格式的单时间点特征转换为时序窗口格式
    """

    def __init__(self, context_length: int = DEFAULT_CONTEXT_LENGTH):
        """
        初始化格式化器

        Args:
            context_length: 历史窗口长度（默认10）
        """
        self.context_length = context_length
        logger.info(f"初始化LagLlamaFormatter (context_length={context_length})")

    def dataframe_to_lag_llama_records(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        metadata_cols: List[str] = ['timestamp', 'coin_id']
    ) -> List[Dict]:
        """
        将DataFrame转换为Lag-Llama时序窗口格式的JSONL记录

        Args:
            df: 包含所有特征和标签的DataFrame（已排序）
            feature_cols: 特征列名列表（120个指标特征）
            metadata_cols: 元数据列名列表（默认：['timestamp', 'coin_id']）

        Returns:
            List[Dict]: JSONL记录列表，每条记录格式：
                {
                    "input_features": [
                        [timestamp_t-9, coin_id, feat1_t-9, ..., feat120_t-9],  # t-9时刻
                        [timestamp_t-8, coin_id, feat1_t-8, ..., feat120_t-8],  # t-8时刻
                        ...
                        [timestamp_t, coin_id, feat1_t, ..., feat120_t]         # t时刻
                    ],  # shape: [context_length, 122]
                    "target_direction": int (-1/0/1),     # 预测t+1时刻
                    "target_return": float                # 预测t+1时刻
                }

        Raises:
            ValueError: 如果DataFrame缺少必需列或样本数量不足
        """
        # 验证必需列
        required_cols = metadata_cols + feature_cols + ['target_direction', 'target_return']
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame缺少必需列: {missing_cols}")

        # 检查样本数量
        if len(df) < self.context_length + 1:
            raise ValueError(
                f"样本数量不足：需要至少 {self.context_length + 1} 条，"
                f"实际只有 {len(df)} 条"
            )

        logger.info(f"开始生成Lag-Llama时序窗口样本...")
        logger.info(f"  原始样本数: {len(df)}")
        logger.info(f"  历史窗口长度: {self.context_length}")

        records = []
        total_features_per_sample = len(metadata_cols) + len(feature_cols)

        if total_features_per_sample != TOTAL_FEATURE_DIM:
            logger.warning(
                f"⚠️ 特征维度不匹配：期望 {TOTAL_FEATURE_DIM}，实际 {total_features_per_sample}"
            )

        # 滑动窗口生成样本
        # 从 context_length 开始遍历（确保有足够历史）
        for i in range(self.context_length, len(df)):
            # 提取历史窗口 [i-context_length : i]
            context_window = df.iloc[i - self.context_length:i]

            # 构建输入序列 [context_length, 122]
            input_seq = []

            for _, row in context_window.iterrows():
                # 每个时间步的特征向量
                features = []

                # 1. 添加元数据特征
                for meta_col in metadata_cols:
                    features.append(float(row[meta_col]))

                # 2. 添加指标特征
                for feat_col in feature_cols:
                    features.append(float(row[feat_col]))

                input_seq.append(features)

            # 获取当前时刻的标签（预测下一时刻）
            current_row = df.iloc[i]

            # 构建完整记录
            record = {
                "input_features": input_seq,  # shape: [context_length, 122]
                "target_direction": int(current_row['target_direction']),
                "target_return": float(current_row['target_return'])
            }

            records.append(record)

        # 统计信息
        valid_samples = len(records)
        dropped_samples = self.context_length

        logger.info(f"✅ Lag-Llama样本生成完成:")
        logger.info(f"  有效样本数: {valid_samples}")
        logger.info(f"  丢弃样本数: {dropped_samples} (前{self.context_length}个用作历史)")
        logger.info(f"  保留率: {valid_samples / len(df) * 100:.1f}%")

        return records

    def validate_lag_llama_record(self, record: Dict) -> bool:
        """
        验证单条Lag-Llama记录格式正确性

        Args:
            record: JSONL记录

        Returns:
            bool: 记录是否有效
        """
        try:
            # 检查必需字段
            required_fields = ['input_features', 'target_direction', 'target_return']
            for field in required_fields:
                if field not in record:
                    logger.error(f"❌ 缺少字段: {field}")
                    return False

            # 检查input_features格式
            input_features = record['input_features']

            if not isinstance(input_features, list):
                logger.error("❌ input_features不是列表")
                return False

            # 检查序列长度
            if len(input_features) != self.context_length:
                logger.error(
                    f"❌ 序列长度错误: 期望{self.context_length}, 实际{len(input_features)}"
                )
                return False

            # 检查每个时间步的特征维度
            for t, features in enumerate(input_features):
                if not isinstance(features, list):
                    logger.error(f"❌ 时间步{t}的特征不是列表")
                    return False

                if len(features) != TOTAL_FEATURE_DIM:
                    logger.error(
                        f"❌ 时间步{t}的特征维度错误: "
                        f"期望{TOTAL_FEATURE_DIM}, 实际{len(features)}"
                    )
                    return False

            # 检查target_direction取值
            if record['target_direction'] not in [-1, 0, 1]:
                logger.error(f"❌ target_direction值无效: {record['target_direction']}")
                return False

            # 检查target_return是否为数值
            if not isinstance(record['target_return'], (int, float)):
                logger.error(f"❌ target_return不是数值: {record['target_return']}")
                return False

            return True

        except Exception as e:
            logger.error(f"❌ 验证失败: {e}")
            return False

    def get_effective_sample_count(self, original_count: int) -> int:
        """
        计算有效样本数量（去除历史窗口部分）

        Args:
            original_count: 原始样本数量

        Returns:
            int: 有效样本数量
        """
        if original_count < self.context_length:
            return 0
        return original_count - self.context_length

    def estimate_file_size(
        self,
        num_samples: int,
        bytes_per_feature: int = 8
    ) -> float:
        """
        估算JSONL文件大小

        Args:
            num_samples: 样本数量
            bytes_per_feature: 每个特征的字节数（默认8，float64）

        Returns:
            float: 文件大小（MB）
        """
        # 每个样本：context_length × TOTAL_FEATURE_DIM 个float
        bytes_per_sample = (
            self.context_length * TOTAL_FEATURE_DIM * bytes_per_feature
            + 100  # JSON开销（字段名、标签等）
        )

        total_bytes = num_samples * bytes_per_sample
        total_mb = total_bytes / (1024 * 1024)

        return total_mb
