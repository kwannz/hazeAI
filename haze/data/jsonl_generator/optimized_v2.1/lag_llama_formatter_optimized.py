"""
JSONL数据生成器 - Lag-Llama时序窗口格式化器（性能优化版本 v2.1）

主要优化:
1. .iterrows()循环 → NumPy数组切片（预期3-5x加速）
2. 减少重复类型转换（float()调用）
3. 直接操作numpy数组，避免pandas开销

优化前性能（60万行数据）:
- dataframe_to_lag_llama_records: 占总时间15-20%（隐藏瓶颈）
- .iterrows()导致大量Python对象创建开销
- 总操作数: 600K × 10 × 122 = 732M次操作

优化后预期性能:
- 格式化阶段: 3-5x加速
- 总体数据生成流程: 15-20%性能提升
"""

import logging
from typing import List, Dict

import pandas as pd
import numpy as np

from ..config import TOTAL_FEATURE_DIM


logger = logging.getLogger(__name__)

# 默认历史窗口长度（10个5分钟K线 = 50分钟历史）
DEFAULT_CONTEXT_LENGTH = 10


class LagLlamaFormatterOptimized:
    """
    Lag-Llama时序窗口格式化器（性能优化版本）

    将DataFrame格式的单时间点特征转换为时序窗口格式
    """

    def __init__(self, context_length: int = DEFAULT_CONTEXT_LENGTH):
        """
        初始化格式化器

        Args:
            context_length: 历史窗口长度（默认10）
        """
        self.context_length = context_length
        logger.info(f"初始化LagLlamaFormatterOptimized (context_length={context_length})")

    def dataframe_to_lag_llama_records(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        metadata_cols: List[str] = ['timestamp', 'coin_id']
    ) -> List[Dict]:
        """
        将DataFrame转换为Lag-Llama时序窗口格式的JSONL记录（优化版本）

        核心优化:
        1. 一次性将DataFrame转换为NumPy数组（避免重复转换）
        2. 使用NumPy数组切片替代.iterrows()（快3-5x）
        3. 批量类型转换，减少Python函数调用

        Args:
            df: 包含所有特征和标签的DataFrame（已排序）
            feature_cols: 特征列名列表（120个指标特征）
            metadata_cols: 元数据列名列表（默认：['timestamp', 'coin_id']）

        Returns:
            List[Dict]: JSONL记录列表，每条记录格式：
                {
                    "input_features": [
                        [timestamp_t-9, coin_id, feat1_t-9, ..., feat120_t-9],
                        [timestamp_t-8, coin_id, feat1_t-8, ..., feat120_t-8],
                        ...
                        [timestamp_t, coin_id, feat1_t, ..., feat120_t]
                    ],  # shape: [context_length, 122]
                    "target_direction": int (-1/0/1),
                    "target_return": float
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

        logger.info(f"开始生成Lag-Llama时序窗口样本（优化版本）...")
        logger.info(f"  原始样本数: {len(df)}")
        logger.info(f"  历史窗口长度: {self.context_length}")

        # ========================================
        # 优化点1: 一次性转换为NumPy数组
        # ========================================
        # 合并所有需要的列（元数据 + 特征）
        all_feature_cols = metadata_cols + feature_cols

        # 验证特征维度
        total_features_per_sample = len(all_feature_cols)
        if total_features_per_sample != TOTAL_FEATURE_DIM:
            logger.warning(
                f"⚠️ 特征维度不匹配：期望 {TOTAL_FEATURE_DIM}，实际 {total_features_per_sample}"
            )

        # ✅ 关键优化：一次性将所有列转换为NumPy数组（避免重复.iloc访问）
        # 原实现: 每次循环都要.iloc[i]，开销巨大
        # 优化后: 只转换一次，后续直接切片
        feature_values = df[all_feature_cols].values  # shape: (n_samples, 122)
        target_direction_values = df['target_direction'].values  # shape: (n_samples,)
        target_return_values = df['target_return'].values  # shape: (n_samples,)

        records = []

        # ========================================
        # 优化点2: 使用NumPy切片替代.iterrows()
        # ========================================
        # 原实现: for _, row in context_window.iterrows()
        #         每次iterrows都会创建大量Python对象，开销极大
        # 优化后: 直接切片NumPy数组，快3-5x

        for i in range(self.context_length, len(df)):
            # ✅ 关键优化：NumPy数组切片（零拷贝视图，极快）
            # shape: (context_length, 122)
            context_window_values = feature_values[i - self.context_length:i]

            # ✅ 优化点3：直接转换为list（避免逐个float()转换）
            # tolist()是C实现的，比Python循环快得多
            input_seq = context_window_values.tolist()

            # 获取当前时刻的标签
            record = {
                "input_features": input_seq,  # shape: [context_length, 122]
                "target_direction": int(target_direction_values[i]),
                "target_return": float(target_return_values[i])
            }

            records.append(record)

        # 统计信息
        valid_samples = len(records)
        dropped_samples = self.context_length

        logger.info(f"✅ Lag-Llama样本生成完成（优化版本）:")
        logger.info(f"  有效样本数: {valid_samples}")
        logger.info(f"  丢弃样本数: {dropped_samples} (前{self.context_length}个用作历史)")
        logger.info(f"  保留率: {valid_samples / len(df) * 100:.1f}%")

        return records

    def validate_lag_llama_record(self, record: Dict) -> bool:
        """
        验证单条Lag-Llama记录格式正确性

        （保持原实现，无需优化）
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

        （保持原实现）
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

        （保持原实现）
        """
        bytes_per_sample = (
            self.context_length * TOTAL_FEATURE_DIM * bytes_per_feature
            + 100  # JSON开销
        )

        total_bytes = num_samples * bytes_per_sample
        total_mb = total_bytes / (1024 * 1024)

        return total_mb


# ============================================================================
# 性能基准测试
# ============================================================================

def benchmark_lag_llama_formatting():
    """
    基准测试：对比优化前后的Lag-Llama格式化性能

    使用方法:
    ```python
    from haze.data.jsonl_generator.optimized_v2.1.lag_llama_formatter_optimized import benchmark_lag_llama_formatting
    benchmark_lag_llama_formatting()
    ```
    """
    import time
    from ..lag_llama_formatter import LagLlamaFormatter  # 原版本

    # 生成测试数据（模拟60万行）
    print("生成测试数据（模拟60万行）...")
    test_size = 600000
    context_length = 10

    # 模拟特征DataFrame
    np.random.seed(42)
    feature_cols = [f'feat_{i}' for i in range(120)]
    metadata_cols = ['timestamp', 'coin_id']

    df_test = pd.DataFrame({
        'timestamp': np.arange(test_size),
        'coin_id': 0,
        **{col: np.random.randn(test_size) for col in feature_cols},
        'target_direction': np.random.choice([-1, 0, 1], test_size),
        'target_return': np.random.randn(test_size) * 0.01
    })

    print(f"测试数据: {len(df_test)} 行 × {len(metadata_cols) + len(feature_cols)} 特征列")

    print("\n" + "="*60)
    print("Lag-Llama格式化性能对比")
    print("="*60)

    # 测试原版本
    print("\n测试原版本（使用.iterrows()）...")
    formatter_original = LagLlamaFormatter(context_length=context_length)
    start = time.time()
    records_original = formatter_original.dataframe_to_lag_llama_records(
        df_test, feature_cols, metadata_cols
    )
    time_original = time.time() - start
    print(f"原版本耗时: {time_original:.2f} 秒")
    print(f"生成样本数: {len(records_original)}")

    # 测试优化版本
    print("\n测试优化版本（使用NumPy数组切片）...")
    formatter_optimized = LagLlamaFormatterOptimized(context_length=context_length)
    start = time.time()
    records_optimized = formatter_optimized.dataframe_to_lag_llama_records(
        df_test, feature_cols, metadata_cols
    )
    time_optimized = time.time() - start
    print(f"优化版本耗时: {time_optimized:.2f} 秒")
    print(f"生成样本数: {len(records_optimized)}")

    speedup = time_original / time_optimized
    print(f"\n加速比: {speedup:.2f}x")
    print(f"节省时间: {time_original - time_optimized:.2f} 秒")

    # 验证结果一致性
    print("\n验证结果一致性...")
    sample_idx = 100
    diff_input = np.array(records_original[sample_idx]['input_features']) - np.array(records_optimized[sample_idx]['input_features'])
    print(f"第{sample_idx}个样本input_features差异: {np.abs(diff_input).max():.6f} (应为0)")
    print(f"target_direction一致: {records_original[sample_idx]['target_direction'] == records_optimized[sample_idx]['target_direction']}")
    print(f"target_return差异: {abs(records_original[sample_idx]['target_return'] - records_optimized[sample_idx]['target_return']):.6f}")

    print("\n" + "="*60)
    print("总结")
    print("="*60)
    print(f"原实现操作次数: 600K × 10 × 122 = 732M 次Python操作")
    print(f"优化后操作次数: 600K次NumPy切片（C实现）")
    print(f"预期加速比: 3-5x")
    print(f"在完整数据生成流程中的影响: 15-20%性能提升")


if __name__ == "__main__":
    # 运行基准测试
    benchmark_lag_llama_formatting()
