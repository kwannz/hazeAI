"""
可视化引擎

生成出版级可视化图表，支持 6 种核心图表类型。
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, List, Optional
import warnings

warnings.filterwarnings("ignore")


class AuditVisualizer:
    """
    审核可视化引擎

    功能：
    - 标签分布图（按币种）
    - 特征分布直方图（Top-50）
    - 相关性热图
    - NaN 模式热图
    - 异常值箱线图
    - 时序趋势图
    """

    def __init__(
        self,
        output_dir: Path,
        dpi: int = 300,
        figsize: tuple = (12, 8),
        style: str = "seaborn-v0_8-darkgrid",
    ):
        """
        初始化可视化引擎

        Args:
            output_dir: 输出目录
            dpi: 图片分辨率
            figsize: 图片尺寸
            style: matplotlib 样式
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.dpi = dpi
        self.figsize = figsize

        # 设置样式
        try:
            plt.style.use(style)
        except:
            plt.style.use("default")

        sns.set_palette("husl")

    def plot_label_distribution(
        self, df: pd.DataFrame, filename: str = "01_label_distribution.png"
    ) -> Path:
        """
        堆叠条形图（UP/NEUTRAL/DOWN 按币种）

        Args:
            df: 输入数据
            filename: 输出文件名

        Returns:
            图片路径
        """
        print(f"  生成标签分布图...")

        if "target_direction" not in df.columns or "coin_id" not in df.columns:
            print("    警告: 缺少必要列，跳过")
            return None

        # 按币种和标签分组
        label_counts = (
            df.groupby(["coin_id", "target_direction"])
            .size()
            .unstack(fill_value=0)
        )

        # 重命名列
        label_names = {-1: "DOWN", 0: "NEUTRAL", 1: "UP"}
        label_counts.columns = [label_names.get(col, str(col)) for col in label_counts.columns]

        # 绘图
        fig, ax = plt.subplots(figsize=self.figsize)

        label_counts.plot(kind="bar", stacked=True, ax=ax, width=0.7)

        ax.set_title("标签分布（按币种）", fontsize=16, fontweight="bold")
        ax.set_xlabel("币种", fontsize=12)
        ax.set_ylabel("样本数", fontsize=12)
        ax.legend(title="标签类别", loc="upper right")
        ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()

        # 保存
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        print(f"    ✅ 保存到: {output_path}")
        return output_path

    def plot_feature_distributions(
        self,
        df: pd.DataFrame,
        top_features: int = 50,
        filename: str = "02_feature_distributions.png",
    ) -> Path:
        """
        直方图网格（Top-50 特征 + KDE）

        Args:
            df: 输入数据
            top_features: 显示特征数量
            filename: 输出文件名

        Returns:
            图片路径
        """
        print(f"  生成特征分布图（Top-{top_features}）...")

        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            print("    警告: 未找到特征列，跳过")
            return None

        # 选择 Top-N 特征（基于方差）
        variances = df[feature_cols].var().sort_values(ascending=False)
        selected_features = variances.head(top_features).index.tolist()

        # 绘图（网格布局）
        n_cols = 5
        n_rows = int(np.ceil(len(selected_features) / n_cols))

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 3))
        axes = axes.flatten()

        last_used_idx = -1
        for i, feature in enumerate(selected_features):
            data = df[feature].dropna()

            if len(data) > 0:
                axes[i].hist(data, bins=50, alpha=0.7, edgecolor="black", density=True)

                # 添加 KDE 曲线
                try:
                    data.plot(kind="kde", ax=axes[i], color="red", linewidth=2)
                except Exception:
                    pass

                axes[i].set_title(feature, fontsize=8)
                axes[i].set_xlabel("值", fontsize=7)
                axes[i].set_ylabel("密度", fontsize=7)
                axes[i].tick_params(labelsize=6)
                last_used_idx = i

        # 隐藏多余的子图
        for j in range(last_used_idx + 1, len(axes)):
            axes[j].axis("off")

        plt.suptitle(f"特征分布（Top-{top_features} 高方差特征）", fontsize=16, fontweight="bold")
        plt.tight_layout()

        # 保存
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        print(f"    ✅ 保存到: {output_path}")
        return output_path

    def plot_correlation_heatmap(
        self,
        df: pd.DataFrame,
        max_features: int = 50,
        filename: str = "03_correlation_heatmap.png",
    ) -> Path:
        """
        聚类热图（高相关性标注）

        Args:
            df: 输入数据
            max_features: 最大特征数（避免图表过大）
            filename: 输出文件名

        Returns:
            图片路径
        """
        print(f"  生成相关性热图（最多 {max_features} 特征）...")

        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            print("    警告: 未找到特征列，跳过")
            return None

        # 选择子集（避免矩阵过大）
        selected_features = feature_cols[:max_features]
        corr_matrix = df[selected_features].corr()

        # 绘图
        fig, ax = plt.subplots(figsize=(16, 14))

        sns.heatmap(
            corr_matrix,
            annot=False,
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )

        ax.set_title(f"特征相关性热图（{len(selected_features)} 特征）", fontsize=16, fontweight="bold")

        plt.tight_layout()

        # 保存
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        print(f"    ✅ 保存到: {output_path}")
        return output_path

    def plot_nan_patterns(
        self,
        df: pd.DataFrame,
        max_features: int = 100,
        filename: str = "04_nan_patterns.png",
    ) -> Path:
        """
        缺失数据热图（时序模式）

        Args:
            df: 输入数据
            max_features: 最大特征数
            filename: 输出文件名

        Returns:
            图片路径
        """
        print(f"  生成 NaN 模式热图...")

        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            print("    警告: 未找到特征列，跳过")
            return None

        # 选择有 NaN 的特征
        nan_features = [col for col in feature_cols if df[col].isna().any()]

        if not nan_features:
            print("    信息: 无 NaN 数据，跳过")
            return None

        # 限制特征数量
        nan_features = nan_features[:max_features]

        # 创建 NaN 矩阵（1 = NaN, 0 = 有值）
        nan_matrix = df[nan_features].isna().astype(int)

        # 采样行（如果数据太多）
        if len(nan_matrix) > 1000:
            nan_matrix = nan_matrix.sample(n=1000, random_state=42)

        # 绘图
        fig, ax = plt.subplots(figsize=(16, 10))

        sns.heatmap(
            nan_matrix.T,
            cmap="RdYlGn_r",
            cbar_kws={"label": "NaN (1) vs 有值 (0)"},
            ax=ax,
        )

        ax.set_title(f"NaN 模式热图（{len(nan_features)} 特征）", fontsize=16, fontweight="bold")
        ax.set_xlabel("样本索引", fontsize=12)
        ax.set_ylabel("特征", fontsize=12)

        plt.tight_layout()

        # 保存
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        print(f"    ✅ 保存到: {output_path}")
        return output_path

    def plot_outlier_boxplots(
        self,
        df: pd.DataFrame,
        top_features: int = 20,
        filename: str = "05_outlier_boxplots.png",
    ) -> Path:
        """
        箱线图（异常值高亮）

        Args:
            df: 输入数据
            top_features: 显示特征数量
            filename: 输出文件名

        Returns:
            图片路径
        """
        print(f"  生成异常值箱线图（Top-{top_features}）...")

        feature_cols = self._get_feature_columns(df)

        if not feature_cols:
            print("    警告: 未找到特征列，跳过")
            return None

        # 选择高方差特征
        variances = df[feature_cols].var().sort_values(ascending=False)
        selected_features = variances.head(top_features).index.tolist()

        # 准备数据
        data_list = [df[col].dropna() for col in selected_features]

        # 绘图
        fig, ax = plt.subplots(figsize=(16, 8))

        bp = ax.boxplot(
            data_list,
            labels=selected_features,
            patch_artist=True,
            showfliers=True,
        )

        # 美化箱体
        for patch in bp["boxes"]:
            patch.set_facecolor("lightblue")
            patch.set_alpha(0.7)

        ax.set_title(f"异常值分布（Top-{top_features} 高方差特征）", fontsize=16, fontweight="bold")
        ax.set_xlabel("特征", fontsize=12)
        ax.set_ylabel("值", fontsize=12)
        ax.tick_params(axis="x", rotation=90, labelsize=8)

        plt.tight_layout()

        # 保存
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        print(f"    ✅ 保存到: {output_path}")
        return output_path

    def plot_time_series_trends(
        self, df: pd.DataFrame, filename: str = "06_time_series_trends.png"
    ) -> Path:
        """
        样本计数/标签分布时序图

        Args:
            df: 输入数据
            filename: 输出文件名

        Returns:
            图片路径
        """
        print(f"  生成时序趋势图...")

        if "timestamp" not in df.columns:
            print("    警告: 缺少 timestamp 列，跳过")
            return None

        # 转换时间戳
        df_temp = df.copy()
        df_temp["datetime"] = pd.to_datetime(df_temp["timestamp"], unit="ms")
        df_temp["date"] = df_temp["datetime"].dt.date

        # 按日期统计样本数
        daily_counts = df_temp.groupby("date").size()

        # 绘图
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))

        # 子图 1: 每日样本数
        axes[0].plot(daily_counts.index, daily_counts.values, marker="o", linestyle="-", linewidth=2)
        axes[0].set_title("每日样本数趋势", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("日期", fontsize=12)
        axes[0].set_ylabel("样本数", fontsize=12)
        axes[0].grid(True, alpha=0.3)
        axes[0].tick_params(axis="x", rotation=45)

        # 子图 2: 每日标签分布
        if "target_direction" in df.columns:
            label_daily = (
                df_temp.groupby(["date", "target_direction"])
                .size()
                .unstack(fill_value=0)
            )

            label_names = {-1: "DOWN", 0: "NEUTRAL", 1: "UP"}
            for label in label_daily.columns:
                label_name = label_names.get(label, str(label))
                axes[1].plot(
                    label_daily.index,
                    label_daily[label],
                    marker="o",
                    label=label_name,
                    linewidth=2,
                )

            axes[1].set_title("每日标签分布趋势", fontsize=14, fontweight="bold")
            axes[1].set_xlabel("日期", fontsize=12)
            axes[1].set_ylabel("样本数", fontsize=12)
            axes[1].legend(loc="upper right")
            axes[1].grid(True, alpha=0.3)
            axes[1].tick_params(axis="x", rotation=45)

        plt.tight_layout()

        # 保存
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close()

        print(f"    ✅ 保存到: {output_path}")
        return output_path

    def _get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """提取特征列（排除元数据和标签列）"""
        exclude_cols = {"timestamp", "coin_id", "target_direction", "target_return", "features", "datetime", "date"}
        return [col for col in df.columns if col not in exclude_cols]

    def generate_all_plots(self, df: pd.DataFrame) -> Dict[str, Path]:
        """
        生成所有图表

        Args:
            df: 输入数据

        Returns:
            图表路径字典
        """
        print("📊 生成可视化图表...")

        plots = {}

        # 1. 标签分布
        try:
            plots["label_distribution"] = self.plot_label_distribution(df)
        except Exception as e:
            print(f"    错误: 标签分布图生成失败: {e}")

        # 2. 特征分布
        try:
            plots["feature_distributions"] = self.plot_feature_distributions(df)
        except Exception as e:
            print(f"    错误: 特征分布图生成失败: {e}")

        # 3. 相关性热图
        try:
            plots["correlation_heatmap"] = self.plot_correlation_heatmap(df)
        except Exception as e:
            print(f"    错误: 相关性热图生成失败: {e}")

        # 4. NaN 模式
        try:
            plots["nan_patterns"] = self.plot_nan_patterns(df)
        except Exception as e:
            print(f"    错误: NaN 模式图生成失败: {e}")

        # 5. 异常值箱线图
        try:
            plots["outlier_boxplots"] = self.plot_outlier_boxplots(df)
        except Exception as e:
            print(f"    错误: 异常值箱线图生成失败: {e}")

        # 6. 时序趋势
        try:
            plots["time_series_trends"] = self.plot_time_series_trends(df)
        except Exception as e:
            print(f"    错误: 时序趋势图生成失败: {e}")

        print(f"✅ 生成 {len([p for p in plots.values() if p])} 张图表")

        return plots
