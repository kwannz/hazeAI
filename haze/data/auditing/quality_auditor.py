"""
数据质量审核器

验证数据完整性和质量，包括维度检查、NaN 分析、重复检测等。
"""

import ast
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from datetime import datetime


# Constants
DEFAULT_EXPECTED_FEATURE_DIM = 590
DEFAULT_EXPECTED_LABELS = [-1, 0, 1]
METADATA_COLUMNS = {"timestamp", "coin_id", "target_direction", "target_return", "features"}


class DataQualityAuditor:
    """
    数据质量审核器

    功能：
    - 维度验证
    - NaN 模式分析
    - 重复检测（精确和近似）
    - 标签完整性检查
    - 时序一致性验证
    """

    def __init__(
        self,
        expected_feature_dim: int = DEFAULT_EXPECTED_FEATURE_DIM,
        expected_labels: Optional[List[int]] = None,
    ):
        """
        初始化审核器

        Args:
            expected_feature_dim: 预期特征维度
            expected_labels: 预期标签值列表
        """
        self.expected_feature_dim = expected_feature_dim
        self.expected_labels = expected_labels or DEFAULT_EXPECTED_LABELS

    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """提取特征列（排除元数据和标签列）"""
        return [col for col in df.columns if col not in METADATA_COLUMNS]

    def audit_dimensions(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        验证特征维度是否为 590

        Args:
            df: 输入数据

        Returns:
            维度审核结果
        """
        # Empty DataFrame check
        if df.empty:
            return {
                "expected_dim": self.expected_feature_dim,
                "actual_dim": 0,
                "dimension_match": False,
                "inconsistent_samples": 0,
                "error": "Empty DataFrame provided",
            }

        # 解析 features 列（假设是字符串或列表）
        if "features" in df.columns:
            # Check if features column has any data
            if df["features"].isna().all():
                return {
                    "expected_dim": self.expected_feature_dim,
                    "actual_dim": 0,
                    "dimension_match": False,
                    "inconsistent_samples": 0,
                    "error": "All features values are NaN",
                }

            # 检查第一个样本的维度
            first_features = df["features"].iloc[0]
            if isinstance(first_features, str):
                first_features = ast.literal_eval(first_features)

            actual_dim = len(first_features)

            # 检查所有样本的维度是否一致
            inconsistent_dims = []
            sample_indices = np.random.choice(
                len(df), min(1000, len(df)), replace=False
            )

            for idx in sample_indices:
                features = df["features"].iloc[idx]
                if isinstance(features, str):
                    features = ast.literal_eval(features)
                if len(features) != actual_dim:
                    inconsistent_dims.append((int(idx), len(features)))

            return {
                "expected_dim": self.expected_feature_dim,
                "actual_dim": actual_dim,
                "dimension_match": actual_dim == self.expected_feature_dim,
                "inconsistent_samples": len(inconsistent_dims),
                "inconsistent_examples": inconsistent_dims[:10],
            }
        else:
            # 特征已展开为独立列
            feature_cols = self._get_feature_columns(df)
            actual_dim = len(feature_cols)

            return {
                "expected_dim": self.expected_feature_dim,
                "actual_dim": actual_dim,
                "dimension_match": actual_dim == self.expected_feature_dim,
                "inconsistent_samples": 0,
                "feature_columns": feature_cols[:10],  # 前10个特征名
            }

    def audit_nan_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        NaN 比率分析（特征级、时序模式）

        Args:
            df: 输入数据

        Returns:
            NaN 分析结果
        """
        results = {
            "total_samples": len(df),
            "total_features": 0,
            "overall_nan_ratio": 0.0,
            "feature_nan_ratios": {},
            "high_nan_features": [],  # NaN > 5%
            "temporal_pattern": {},
        }

        # Empty DataFrame check
        if df.empty:
            results["error"] = "Empty DataFrame provided"
            return results

        # 特征列检测
        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            # 如果没有展开的特征列，尝试解析 features 列
            if "features" in df.columns:
                print("警告: features 列未展开，跳过详细 NaN 分析")
                return results

        results["total_features"] = len(feature_cols)

        # 计算每个特征的 NaN 比率
        nan_ratios = {}
        for col in feature_cols:
            if col in df.columns:
                nan_ratio = df[col].isna().sum() / len(df)
                nan_ratios[col] = nan_ratio

        # 排序并保存
        sorted_nan_ratios = sorted(nan_ratios.items(), key=lambda x: x[1], reverse=True)
        results["feature_nan_ratios"] = dict(sorted_nan_ratios[:50])  # Top 50

        # 高 NaN 特征（> 5%）
        high_nan = [(col, ratio) for col, ratio in sorted_nan_ratios if ratio > 0.05]
        results["high_nan_features"] = high_nan[:20]

        # 总体 NaN 比率
        total_values = len(df) * len(feature_cols)
        total_nans = sum(df[col].isna().sum() for col in feature_cols)
        results["overall_nan_ratio"] = total_nans / total_values if total_values > 0 else 0.0

        # 时序 NaN 模式（按时间分组）
        if "timestamp" in df.columns:
            df_temp = df.copy()
            df_temp["date"] = pd.to_datetime(df_temp["timestamp"], unit="ms").dt.date

            # 按日期统计 NaN 比率
            temporal_nan = {}
            for date in df_temp["date"].unique()[:30]:  # 最近30天
                date_df = df_temp[df_temp["date"] == date]
                date_nans = sum(date_df[col].isna().sum() for col in feature_cols)
                date_total = len(date_df) * len(feature_cols)
                temporal_nan[str(date)] = date_nans / date_total if date_total > 0 else 0.0

            results["temporal_pattern"] = temporal_nan

        return results

    def detect_duplicates(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        精确和近似重复检测

        Args:
            df: 输入数据

        Returns:
            重复检测结果
        """
        results = {
            "exact_duplicates": 0,
            "approx_duplicates": 0,
            "duplicate_groups": [],
        }

        # 精确重复（基于所有列）
        duplicate_mask = df.duplicated(keep=False)
        exact_dup_count = duplicate_mask.sum()
        results["exact_duplicates"] = int(exact_dup_count)

        # 保存重复组示例（最多10组）
        if exact_dup_count > 0:
            dup_df = df[duplicate_mask]
            groups = dup_df.groupby(list(df.columns)).size()
            top_groups = groups.nlargest(10)
            results["duplicate_groups"] = [
                {"count": int(count), "sample": dict(group)}
                for group, count in top_groups.items()
            ]

        # 近似重复（基于时间戳 + coin_id）
        if "timestamp" in df.columns and "coin_id" in df.columns:
            key_dup_mask = df.duplicated(subset=["timestamp", "coin_id"], keep=False)
            results["approx_duplicates"] = int(key_dup_mask.sum())

        return results

    def validate_label_integrity(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        标签值有效性（-1/0/1）和收益率合理性

        Args:
            df: 输入数据

        Returns:
            标签完整性结果
        """
        results = {
            "target_direction": {},
            "target_return": {},
            "invalid_labels": 0,
        }

        # Empty DataFrame check
        if df.empty:
            results["error"] = "Empty DataFrame provided"
            return results

        # 方向标签检查
        if "target_direction" in df.columns:
            direction_counts = df["target_direction"].value_counts().to_dict()
            results["target_direction"] = {
                "value_counts": direction_counts,
                "valid_values": self.expected_labels,
                "invalid_count": int((~df["target_direction"].isin(self.expected_labels)).sum()),
                "nan_count": int(df["target_direction"].isna().sum()),
            }

            # 类别分布 (with division by zero protection)
            total = len(df)
            if total > 0:
                distribution = {
                    int(label): {
                        "count": int(direction_counts.get(label, 0)),
                        "percentage": round(direction_counts.get(label, 0) / total * 100, 2),
                    }
                    for label in self.expected_labels
                }
            else:
                distribution = {
                    int(label): {"count": 0, "percentage": 0.0}
                    for label in self.expected_labels
                }
            results["target_direction"]["distribution"] = distribution

        # 收益率检查
        if "target_return" in df.columns:
            returns = df["target_return"].dropna()

            # Handle empty returns (all NaN case)
            if returns.empty:
                results["target_return"] = {
                    "count": 0,
                    "nan_count": int(df["target_return"].isna().sum()),
                    "min": None,
                    "max": None,
                    "mean": None,
                    "median": None,
                    "std": None,
                    "quantiles": {},
                    "outliers": {"extreme_low": 0, "extreme_high": 0},
                    "error": "All target_return values are NaN",
                }
            else:
                results["target_return"] = {
                    "count": int(len(returns)),
                    "nan_count": int(df["target_return"].isna().sum()),
                    "min": float(returns.min()),
                    "max": float(returns.max()),
                    "mean": float(returns.mean()),
                    "median": float(returns.median()),
                    "std": float(returns.std()) if len(returns) > 1 else 0.0,
                    "quantiles": {
                        "1%": float(returns.quantile(0.01)),
                        "5%": float(returns.quantile(0.05)),
                        "25%": float(returns.quantile(0.25)),
                        "75%": float(returns.quantile(0.75)),
                        "95%": float(returns.quantile(0.95)),
                        "99%": float(returns.quantile(0.99)),
                    },
                    "outliers": {
                        "extreme_low": int((returns < -0.50).sum()),  # < -50%
                        "extreme_high": int((returns > 0.50).sum()),  # > +50%
                    },
                }

        return results

    def check_temporal_consistency(self, df: pd.DataFrame, expected_coins: List[str] = None) -> Dict[str, Any]:
        """
        时间戳单调性、时间间隙、币种覆盖

        Args:
            df: 输入数据
            expected_coins: 预期币种列表

        Returns:
            时序一致性结果
        """
        results = {
            "timestamp": {},
            "coin_coverage": {},
            "time_gaps": {},
        }

        if "timestamp" not in df.columns:
            return results

        # 时间戳统计
        df_temp = df.copy()
        df_temp["datetime"] = pd.to_datetime(df_temp["timestamp"], unit="ms")

        results["timestamp"] = {
            "min": str(df_temp["datetime"].min()),
            "max": str(df_temp["datetime"].max()),
            "span_days": (df_temp["datetime"].max() - df_temp["datetime"].min()).days,
            "is_monotonic": bool(df_temp["timestamp"].is_monotonic_increasing),
        }

        # 币种覆盖
        if "coin_id" in df.columns:
            coin_counts = df["coin_id"].value_counts().to_dict()
            results["coin_coverage"] = {
                "unique_coins": len(coin_counts),
                "coin_counts": coin_counts,
            }

            if expected_coins:
                missing_coins = set(expected_coins) - set(coin_counts.keys())
                unexpected_coins = set(coin_counts.keys()) - set(expected_coins)
                results["coin_coverage"]["missing_coins"] = list(missing_coins)
                results["coin_coverage"]["unexpected_coins"] = list(unexpected_coins)

            # 按币种检查时间间隙
            for coin in coin_counts.keys():
                coin_df = df_temp[df_temp["coin_id"] == coin].sort_values("timestamp")
                if len(coin_df) > 1:
                    time_diffs = coin_df["datetime"].diff().dt.total_seconds() / 60  # 分钟
                    time_diffs = time_diffs.dropna()

                    results["time_gaps"][coin] = {
                        "median_interval_min": float(time_diffs.median()),
                        "max_gap_min": float(time_diffs.max()),
                        "gaps_over_1h": int((time_diffs > 60).sum()),
                        "gaps_over_1d": int((time_diffs > 1440).sum()),
                    }

        return results

    def run_full_audit(self, df: pd.DataFrame, expected_coins: List[str] = None) -> Dict[str, Any]:
        """
        运行完整质量审核

        Args:
            df: 输入数据
            expected_coins: 预期币种列表

        Returns:
            完整审核报告
        """
        print("🔍 运行数据质量审核...")

        audit_report = {
            "audit_time": datetime.now().isoformat(),
            "total_samples": len(df),
            "total_columns": len(df.columns),
        }

        # 1. 维度检查
        print("  ├─ 检查特征维度...")
        audit_report["dimensions"] = self.audit_dimensions(df)

        # 2. NaN 分析
        print("  ├─ 分析 NaN 模式...")
        audit_report["nan_patterns"] = self.audit_nan_patterns(df)

        # 3. 重复检测
        print("  ├─ 检测重复数据...")
        audit_report["duplicates"] = self.detect_duplicates(df)

        # 4. 标签完整性
        print("  ├─ 验证标签完整性...")
        audit_report["label_integrity"] = self.validate_label_integrity(df)

        # 5. 时序一致性
        print("  └─ 检查时序一致性...")
        audit_report["temporal_consistency"] = self.check_temporal_consistency(df, expected_coins)

        print("✅ 数据质量审核完成")

        return audit_report
