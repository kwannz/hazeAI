"""
统计分析引擎

ML 准备的高级统计分析，包括特征统计、异常值检测、相关性分析等。
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from scipy import stats
from statsmodels.tsa.stattools import adfuller
import warnings

warnings.filterwarnings("ignore")


class StatisticalAnalyzer:
    """
    统计分析引擎

    功能：
    - 特征统计（均值、标准差、偏度、峰度）
    - 异常值检测（IQR 方法）
    - 相关性分析（分块计算大矩阵）
    - 平稳性检测（ADF 测试）
    - 类别不平衡分析
    """

    def __init__(
        self,
        correlation_threshold: float = 0.95,
        outlier_method: str = "iqr",
        outlier_threshold: float = 1.5,
    ):
        """
        初始化分析器

        Args:
            correlation_threshold: 高相关性阈值
            outlier_method: 异常值检测方法（iqr 或 zscore）
            outlier_threshold: IQR 倍数（默认 1.5）
        """
        self.correlation_threshold = correlation_threshold
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold

    def compute_feature_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        计算特征统计量（均值、标准差、偏度、峰度、分位数）

        Args:
            df: 输入数据

        Returns:
            特征统计结果
        """
        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            return {"error": "未找到特征列"}

        print(f"  计算 {len(feature_cols)} 个特征的统计量...")

        stats_dict = {}

        for col in feature_cols:
            data = df[col].dropna()

            if len(data) == 0:
                continue

            try:
                stats_dict[col] = {
                    "count": int(len(data)),
                    "mean": float(data.mean()),
                    "std": float(data.std()),
                    "min": float(data.min()),
                    "max": float(data.max()),
                    "median": float(data.median()),
                    "skewness": float(stats.skew(data)),
                    "kurtosis": float(stats.kurtosis(data)),
                    "quantiles": {
                        "1%": float(data.quantile(0.01)),
                        "5%": float(data.quantile(0.05)),
                        "25%": float(data.quantile(0.25)),
                        "75%": float(data.quantile(0.75)),
                        "95%": float(data.quantile(0.95)),
                        "99%": float(data.quantile(0.99)),
                    },
                }
            except Exception as e:
                print(f"    警告: {col} 统计计算失败: {e}")
                continue

        # 汇总统计
        summary = {
            "total_features": len(feature_cols),
            "features_with_stats": len(stats_dict),
            "high_variance_features": self._find_high_variance_features(stats_dict, top_n=20),
            "skewed_features": self._find_skewed_features(stats_dict, threshold=2.0),
            "feature_stats": stats_dict,  # 完整统计（可能很大）
        }

        return summary

    def detect_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        IQR 方法检测异常值（阈值 1.5×IQR）

        Args:
            df: 输入数据

        Returns:
            异常值检测结果
        """
        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            return {"error": "未找到特征列"}

        print(f"  使用 {self.outlier_method} 方法检测异常值...")

        outlier_results = {}

        for col in feature_cols:
            data = df[col].dropna()

            if len(data) == 0:
                continue

            try:
                if self.outlier_method == "iqr":
                    Q1 = data.quantile(0.25)
                    Q3 = data.quantile(0.75)
                    IQR = Q3 - Q1

                    lower_bound = Q1 - self.outlier_threshold * IQR
                    upper_bound = Q3 + self.outlier_threshold * IQR

                    outliers = data[(data < lower_bound) | (data > upper_bound)]

                elif self.outlier_method == "zscore":
                    z_scores = np.abs(stats.zscore(data))
                    outliers = data[z_scores > self.outlier_threshold]

                else:
                    raise ValueError(f"未知的异常值检测方法: {self.outlier_method}")

                outlier_ratio = len(outliers) / len(data)

                if outlier_ratio > 0:
                    outlier_results[col] = {
                        "outlier_count": int(len(outliers)),
                        "outlier_ratio": float(outlier_ratio),
                        "bounds": {
                            "lower": float(lower_bound) if self.outlier_method == "iqr" else None,
                            "upper": float(upper_bound) if self.outlier_method == "iqr" else None,
                        },
                    }

            except Exception as e:
                print(f"    警告: {col} 异常值检测失败: {e}")
                continue

        # 排序并保存 Top-20 异常值特征
        sorted_outliers = sorted(
            outlier_results.items(),
            key=lambda x: x[1]["outlier_ratio"],
            reverse=True
        )

        summary = {
            "method": self.outlier_method,
            "threshold": self.outlier_threshold,
            "features_with_outliers": len(outlier_results),
            "top_outlier_features": dict(sorted_outliers[:20]),
        }

        return summary

    def analyze_correlations(self, df: pd.DataFrame, chunk_size: int = 50) -> Dict[str, Any]:
        """
        相关性矩阵（分块计算）、高相关特征对（>0.95）

        计算所有特征对之间的相关性，包括跨块特征对。

        Args:
            df: 输入数据
            chunk_size: 分块大小（避免内存溢出）

        Returns:
            相关性分析结果
        """
        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            return {"error": "未找到特征列"}

        print(f"  计算 {len(feature_cols)} 个特征的相关性矩阵（分块大小 {chunk_size}）...")

        # 如果特征数量较少，直接计算完整相关性矩阵
        if len(feature_cols) <= 100:
            corr_matrix = df[feature_cols].corr()

            # 提取高相关性对
            high_corr_pairs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i + 1, len(corr_matrix.columns)):
                    corr_value = corr_matrix.iloc[i, j]
                    if abs(corr_value) >= self.correlation_threshold:
                        high_corr_pairs.append({
                            "feature_1": corr_matrix.columns[i],
                            "feature_2": corr_matrix.columns[j],
                            "correlation": float(corr_value),
                        })

            return {
                "total_features": len(feature_cols),
                "correlation_matrix_shape": corr_matrix.shape,
                "high_correlation_pairs": high_corr_pairs,
                "high_corr_count": len(high_corr_pairs),
            }

        # 大矩阵：分块计算，包含块内和跨块相关性
        print("    特征数量较多，仅保存高相关性对（不保存完整矩阵）")

        high_corr_pairs = []
        n_chunks = (len(feature_cols) + chunk_size - 1) // chunk_size

        # 计算所有块对之间的相关性（包括块内和跨块）
        for chunk_i in range(n_chunks):
            start_i = chunk_i * chunk_size
            end_i = min(start_i + chunk_size, len(feature_cols))
            cols_i = feature_cols[start_i:end_i]

            # 块内相关性
            chunk_corr = df[cols_i].corr()
            for col_idx_i in range(len(chunk_corr.columns)):
                for col_idx_j in range(col_idx_i + 1, len(chunk_corr.columns)):
                    corr_value = chunk_corr.iloc[col_idx_i, col_idx_j]
                    if abs(corr_value) >= self.correlation_threshold:
                        high_corr_pairs.append({
                            "feature_1": chunk_corr.columns[col_idx_i],
                            "feature_2": chunk_corr.columns[col_idx_j],
                            "correlation": float(corr_value),
                        })

            # 跨块相关性（与后续块）
            for chunk_j in range(chunk_i + 1, n_chunks):
                start_j = chunk_j * chunk_size
                end_j = min(start_j + chunk_size, len(feature_cols))
                cols_j = feature_cols[start_j:end_j]

                # 计算跨块相关性矩阵
                cross_corr = df[cols_i + cols_j].corr()

                # 只提取跨块部分（cols_i vs cols_j）
                for col_name_i in cols_i:
                    for col_name_j in cols_j:
                        corr_value = cross_corr.loc[col_name_i, col_name_j]
                        if abs(corr_value) >= self.correlation_threshold:
                            high_corr_pairs.append({
                                "feature_1": col_name_i,
                                "feature_2": col_name_j,
                                "correlation": float(corr_value),
                            })

        return {
            "total_features": len(feature_cols),
            "high_correlation_pairs": high_corr_pairs,
            "high_corr_count": len(high_corr_pairs),
        }

    def test_stationarity(
        self, df: pd.DataFrame, sample_size: int = 10000
    ) -> Dict[str, Any]:
        """
        Augmented Dickey-Fuller 平稳性测试（采样 10k）

        Args:
            df: 输入数据
            sample_size: 采样数量（ADF 测试很慢）

        Returns:
            平稳性测试结果
        """
        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            return {"error": "未找到特征列"}

        print(f"  对 {len(feature_cols)} 个特征进行 ADF 平稳性测试（采样 {sample_size}）...")

        # 采样（如果数据量太大）
        if len(df) > sample_size:
            df_sample = df.sample(n=sample_size, random_state=42)
        else:
            df_sample = df

        stationary_results = {}

        # 测试前20个特征（ADF 测试很慢）
        test_features = feature_cols[:20]

        for col in test_features:
            data = df_sample[col].dropna()

            if len(data) < 50:
                continue

            try:
                adf_result = adfuller(data, autolag="AIC")

                stationary_results[col] = {
                    "adf_statistic": float(adf_result[0]),
                    "p_value": float(adf_result[1]),
                    "is_stationary": adf_result[1] < 0.05,  # p < 0.05
                    "critical_values": {
                        "1%": float(adf_result[4]["1%"]),
                        "5%": float(adf_result[4]["5%"]),
                        "10%": float(adf_result[4]["10%"]),
                    },
                }

            except Exception as e:
                print(f"    警告: {col} ADF 测试失败: {e}")
                continue

        stationary_count = sum(
            1 for r in stationary_results.values() if r["is_stationary"]
        )

        summary = {
            "tested_features": len(stationary_results),
            "stationary_features": stationary_count,
            "non_stationary_features": len(stationary_results) - stationary_count,
            "stationarity_ratio": stationary_count / len(stationary_results) if stationary_results else 0.0,
            "feature_results": stationary_results,
        }

        return summary

    def analyze_class_imbalance(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        类别分布、不平衡比率、推荐采样策略

        Args:
            df: 输入数据

        Returns:
            类别不平衡分析结果
        """
        if "target_direction" not in df.columns:
            return {"error": "未找到 target_direction 列"}

        print("  分析类别不平衡...")

        class_counts = df["target_direction"].value_counts().to_dict()
        total = len(df)

        class_distribution = {}
        for label, count in class_counts.items():
            class_distribution[int(label)] = {
                "count": int(count),
                "percentage": round(count / total * 100, 2),
            }

        # 计算不平衡比率（最多类 / 最少类）
        max_count = max(class_counts.values())
        min_count = min(class_counts.values())
        imbalance_ratio = max_count / min_count if min_count > 0 else float("inf")

        # 推荐采样策略
        if imbalance_ratio > 10:
            recommendations = [
                "严重类别不平衡（比率 > 10）",
                "推荐使用 SMOTE 或 ADASYN 过采样",
                "或使用 Focal Loss / Class Weights",
                "考虑使用 StratifiedKFold 交叉验证",
            ]
        elif imbalance_ratio > 3:
            recommendations = [
                "中等类别不平衡（比率 3-10）",
                "推荐使用 Class Weights",
                "或使用 StratifiedKFold 交叉验证",
            ]
        else:
            recommendations = [
                "类别分布相对平衡（比率 < 3）",
                "可以使用标准训练方法",
            ]

        # 计算类别权重（用于 MLX 训练）
        class_weights = {}
        for label in [-1, 0, 1]:
            if label in class_counts:
                weight = max_count / class_counts[label]
                class_weights[int(label)] = round(weight, 2)
            else:
                class_weights[int(label)] = 0.0

        return {
            "class_distribution": class_distribution,
            "imbalance_ratio": round(imbalance_ratio, 2),
            "class_weights": class_weights,
            "recommendations": recommendations,
        }

    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """提取特征列（排除元数据和标签列）"""
        exclude_cols = {"timestamp", "coin_id", "target_direction", "target_return", "features"}
        return [col for col in df.columns if col not in exclude_cols]

    def _find_high_variance_features(
        self, stats_dict: Dict[str, Dict], top_n: int = 20
    ) -> List[Dict[str, Any]]:
        """查找高方差特征"""
        variances = [
            {"feature": col, "variance": stats["std"] ** 2}
            for col, stats in stats_dict.items()
        ]
        sorted_variances = sorted(variances, key=lambda x: x["variance"], reverse=True)
        return sorted_variances[:top_n]

    def _find_skewed_features(
        self, stats_dict: Dict[str, Dict], threshold: float = 2.0
    ) -> List[Dict[str, Any]]:
        """查找偏斜特征（|skewness| > threshold）"""
        skewed = [
            {"feature": col, "skewness": stats["skewness"]}
            for col, stats in stats_dict.items()
            if abs(stats["skewness"]) > threshold
        ]
        return sorted(skewed, key=lambda x: abs(x["skewness"]), reverse=True)

    def run_full_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        运行完整统计分析

        Args:
            df: 输入数据

        Returns:
            完整统计分析报告
        """
        print("📊 运行统计分析...")

        analysis_report = {}

        # 1. 特征统计
        print("  ├─ 计算特征统计量...")
        analysis_report["feature_statistics"] = self.compute_feature_statistics(df)

        # 2. 异常值检测
        print("  ├─ 检测异常值...")
        analysis_report["outliers"] = self.detect_outliers(df)

        # 3. 相关性分析
        print("  ├─ 分析特征相关性...")
        analysis_report["correlations"] = self.analyze_correlations(df)

        # 4. 平稳性测试（可选，很慢）
        # print("  ├─ ADF 平稳性测试...")
        # analysis_report["stationarity"] = self.test_stationarity(df)

        # 5. 类别不平衡
        print("  └─ 分析类别不平衡...")
        analysis_report["class_imbalance"] = self.analyze_class_imbalance(df)

        print("✅ 统计分析完成")

        return analysis_report
