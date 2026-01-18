"""
训练准备验证器

ML 训练准备就绪检查，包括数据划分建议、MLX 兼容性验证等。
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime


class TrainingValidator:
    """
    训练准备验证器

    功能：
    - 时序划分建议
    - 数据泄漏检测
    - 特征归一化检查
    - MLX 兼容性验证
    - 类别权重计算
    """

    def __init__(
        self,
        split_strategy: str = "time",
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ):
        """
        初始化验证器

        Args:
            split_strategy: 划分策略（time 或 random）
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例
        """
        self.split_strategy = split_strategy
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

        # 验证比例总和
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例总和必须为 1.0"

    def suggest_train_test_split(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        时序划分建议（70/15/15）

        Args:
            df: 输入数据

        Returns:
            划分建议
        """
        print(f"  计算 {self.split_strategy} 划分策略...")

        total_samples = len(df)

        split_info = {
            "strategy": self.split_strategy,
            "total_samples": total_samples,
            "split_ratios": {
                "train": self.train_ratio,
                "val": self.val_ratio,
                "test": self.test_ratio,
            },
            "split_sizes": {
                "train": int(total_samples * self.train_ratio),
                "val": int(total_samples * self.val_ratio),
                "test": int(total_samples * self.test_ratio),
            },
        }

        if self.split_strategy == "time" and "timestamp" in df.columns:
            # 时序划分
            df_sorted = df.sort_values("timestamp")

            train_end_idx = int(total_samples * self.train_ratio)
            val_end_idx = int(total_samples * (self.train_ratio + self.val_ratio))

            train_df = df_sorted.iloc[:train_end_idx]
            val_df = df_sorted.iloc[train_end_idx:val_end_idx]
            test_df = df_sorted.iloc[val_end_idx:]

            # 时间范围
            split_info["time_ranges"] = {
                "train": {
                    "start": pd.to_datetime(train_df["timestamp"].min(), unit="ms").isoformat(),
                    "end": pd.to_datetime(train_df["timestamp"].max(), unit="ms").isoformat(),
                },
                "val": {
                    "start": pd.to_datetime(val_df["timestamp"].min(), unit="ms").isoformat(),
                    "end": pd.to_datetime(val_df["timestamp"].max(), unit="ms").isoformat(),
                },
                "test": {
                    "start": pd.to_datetime(test_df["timestamp"].min(), unit="ms").isoformat(),
                    "end": pd.to_datetime(test_df["timestamp"].max(), unit="ms").isoformat(),
                },
            }

            # 每个集合的标签分布
            if "target_direction" in df.columns:
                split_info["label_distributions"] = {
                    "train": train_df["target_direction"].value_counts().to_dict(),
                    "val": val_df["target_direction"].value_counts().to_dict(),
                    "test": test_df["target_direction"].value_counts().to_dict(),
                }

        else:
            # 随机划分
            split_info["note"] = "随机划分（不保证时序顺序）"

        return split_info

    def detect_data_leakage(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        特征-目标泄漏检测

        检查是否有特征与目标变量高度相关（可能的数据泄漏）

        Args:
            df: 输入数据

        Returns:
            数据泄漏检测结果
        """
        print("  检测特征-目标泄漏...")

        if "target_return" not in df.columns:
            return {"error": "未找到 target_return 列"}

        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            return {"error": "未找到特征列"}

        # 计算特征与目标的相关性
        leakage_features = []

        for col in feature_cols[:100]:  # 仅检查前 100 个特征
            try:
                corr = df[col].corr(df["target_return"])
                if abs(corr) > 0.95:  # 高度相关
                    leakage_features.append({
                        "feature": col,
                        "correlation": float(corr),
                    })
            except Exception:
                continue

        return {
            "leakage_features": leakage_features,
            "leakage_count": len(leakage_features),
            "warning": "高相关性可能表示数据泄漏" if leakage_features else "未检测到明显泄漏",
        }

    def validate_feature_scaling(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        归一化检查（[0,1] 范围）

        Args:
            df: 输入数据

        Returns:
            归一化检查结果
        """
        print("  检查特征归一化...")

        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            return {"error": "未找到特征列"}

        # 检查特征范围
        unscaled_features = []
        scaled_features = []

        for col in feature_cols[:100]:  # 检查前 100 个特征
            try:
                min_val = df[col].min()
                max_val = df[col].max()

                if min_val >= 0 and max_val <= 1:
                    scaled_features.append(col)
                else:
                    unscaled_features.append({
                        "feature": col,
                        "min": float(min_val),
                        "max": float(max_val),
                    })
            except Exception:
                continue

        return {
            "total_checked": len(feature_cols[:100]),
            "scaled_features": len(scaled_features),
            "unscaled_features": len(unscaled_features),
            "unscaled_examples": unscaled_features[:10],
            "recommendation": "建议对未归一化特征进行 Min-Max 或 Standard 归一化" if unscaled_features else "特征已归一化",
        }

    def check_mlx_compatibility(
        self, df: pd.DataFrame, max_memory_gb: int = 100
    ) -> Dict[str, Any]:
        """
        MLX 兼容性（数据类型、内存估算、批次大小）

        Args:
            df: 输入数据
            max_memory_gb: 最大可用内存（GB）

        Returns:
            MLX 兼容性检查结果
        """
        print("  检查 MLX 兼容性...")

        feature_cols = self._get_feature_columns(df)

        # 数据类型检查
        dtype_check = {}
        incompatible_dtypes = []

        for col in df.columns:
            dtype = str(df[col].dtype)
            dtype_check[col] = dtype

            if dtype not in ["float32", "float64", "int32", "int64", "object"]:
                incompatible_dtypes.append((col, dtype))

        # 内存估算
        feature_dim = len(feature_cols)
        sample_count = len(df)

        # 检查空DataFrame
        if feature_dim == 0 or sample_count == 0:
            return {
                "data_types": {"incompatible_dtypes": [], "dtype_summary": {}},
                "memory": {
                    "feature_dim": feature_dim,
                    "sample_count": sample_count,
                    "total_memory_gb": 0,
                    "recommended_batch_size": 16,
                },
                "error": "Empty DataFrame or no features"
            }

        # 每个样本的内存：590 特征 × 4 字节（float32）
        bytes_per_sample = feature_dim * 4
        total_memory_gb = (sample_count * bytes_per_sample) / (1024 ** 3)

        # 推荐批次大小
        # 批次内存 = 批次大小 × 每样本内存
        # 目标：批次内存 < 最大内存的 10%
        target_batch_memory_gb = max_memory_gb * 0.1
        recommended_batch_size = int(target_batch_memory_gb * (1024 ** 3) / bytes_per_sample)

        # 限制在合理范围（8-128）
        recommended_batch_size = max(8, min(128, recommended_batch_size))

        return {
            "data_types": {
                "incompatible_dtypes": incompatible_dtypes,
                "dtype_summary": {
                    "float": len([d for d in dtype_check.values() if "float" in d]),
                    "int": len([d for d in dtype_check.values() if "int" in d]),
                    "object": len([d for d in dtype_check.values() if "object" in d]),
                },
            },
            "memory_estimation": {
                "feature_dim": feature_dim,
                "sample_count": sample_count,
                "bytes_per_sample": bytes_per_sample,
                "total_memory_gb": round(total_memory_gb, 2),
                "max_memory_gb": max_memory_gb,
                "memory_usage_ratio": round(total_memory_gb / max_memory_gb, 2),
            },
            "batch_size_recommendation": {
                "recommended_batch_size": recommended_batch_size,
                "batches_per_epoch": int(np.ceil(sample_count / recommended_batch_size)),
                "note": "M4 Pro Max 建议批次大小：16-32",
            },
            "compatibility": {
                "mlx_compatible": len(incompatible_dtypes) == 0,
                "recommendations": [
                    "使用 float32 数据类型（MLX 优化）",
                    f"推荐批次大小：{recommended_batch_size}",
                    "确保标签为 int32 类型",
                ],
            },
        }

    def compute_class_weights(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        平衡类别权重、SMOTE 可行性

        Args:
            df: 输入数据

        Returns:
            类别权重计算结果
        """
        print("  计算类别权重...")

        if "target_direction" not in df.columns:
            return {"error": "未找到 target_direction 列"}

        class_counts = df["target_direction"].value_counts().to_dict()
        total_samples = len(df)

        # 计算类别权重（平衡权重）
        max_count = max(class_counts.values())

        class_weights = {}
        for label in [-1, 0, 1]:
            if label in class_counts:
                weight = max_count / class_counts[label]
                class_weights[int(label)] = round(weight, 2)
            else:
                class_weights[int(label)] = 0.0

        # SMOTE 可行性分析
        minority_classes = [
            label for label, count in class_counts.items()
            if count < total_samples * 0.1  # < 10%
        ]

        smote_recommendation = {
            "applicable": len(minority_classes) > 0,
            "minority_classes": [int(label) for label in minority_classes],
            "note": "SMOTE 适用于少数类样本 < 10% 的情况" if minority_classes else "类别相对平衡，无需 SMOTE",
        }

        return {
            "class_counts": {int(k): int(v) for k, v in class_counts.items()},
            "class_weights": class_weights,
            "smote_recommendation": smote_recommendation,
            "usage_example": {
                "mlx": f"使用 class_weights={class_weights} 在损失函数中",
                "focal_loss": "或使用 Focal Loss 自动处理不平衡",
            },
        }

    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """提取特征列（排除元数据和标签列）"""
        exclude_cols = {"timestamp", "coin_id", "target_direction", "target_return", "features"}
        return [col for col in df.columns if col not in exclude_cols]

    def run_full_validation(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        运行完整训练准备验证

        Args:
            df: 输入数据

        Returns:
            完整验证报告
        """
        print("🔧 运行训练准备验证...")

        validation_report = {}

        # 1. 划分建议
        print("  ├─ 计算划分建议...")
        validation_report["split_suggestion"] = self.suggest_train_test_split(df)

        # 2. 数据泄漏检测
        print("  ├─ 检测数据泄漏...")
        validation_report["leakage_detection"] = self.detect_data_leakage(df)

        # 3. 归一化检查
        print("  ├─ 检查特征归一化...")
        validation_report["feature_scaling"] = self.validate_feature_scaling(df)

        # 4. MLX 兼容性
        print("  ├─ 检查 MLX 兼容性...")
        validation_report["mlx_compatibility"] = self.check_mlx_compatibility(df)

        # 5. 类别权重
        print("  └─ 计算类别权重...")
        validation_report["class_weights"] = self.compute_class_weights(df)

        print("✅ 训练准备验证完成")

        return validation_report
