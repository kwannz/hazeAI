"""
报告生成器

生成多格式审核报告（Markdown、JSON）。
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


class ReportGenerator:
    """
    报告生成器

    功能：
    - Markdown 报告
    - JSON 报告
    - 嵌入可视化图片
    """

    def __init__(self, output_dir: Path):
        """
        初始化报告生成器

        Args:
            output_dir: 输出目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_markdown_report(
        self,
        audit_results: Dict[str, Any],
        plot_paths: Dict[str, Path],
        output_filename: str = "audit_report.md",
    ) -> Path:
        """
        生成 Markdown 报告

        Args:
            audit_results: 审核结果字典
            plot_paths: 可视化图片路径字典
            output_filename: 输出文件名

        Returns:
            报告文件路径
        """
        print("  生成 Markdown 报告...")

        report_lines = []

        # 标题
        report_lines.append("# 数据审核报告\n")
        report_lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        report_lines.append("---\n")

        # 1. 执行摘要
        report_lines.append("## 1. 执行摘要\n")
        report_lines.append(self._format_summary(audit_results))

        # 2. 数据概览
        report_lines.append("\n## 2. 数据概览\n")
        report_lines.append(self._format_data_overview(audit_results))

        # 3. 数据质量评估
        report_lines.append("\n## 3. 数据质量评估\n")
        report_lines.append(self._format_quality_assessment(audit_results))

        # 4. 统计分析
        report_lines.append("\n## 4. 统计分析\n")
        report_lines.append(self._format_statistical_analysis(audit_results))

        # 5. 训练准备就绪
        report_lines.append("\n## 5. 训练准备就绪\n")
        report_lines.append(self._format_training_readiness(audit_results))

        # 6. 可视化
        report_lines.append("\n## 6. 可视化图表\n")
        report_lines.append(self._format_visualizations(plot_paths))

        # 7. 推荐建议
        report_lines.append("\n## 7. 推荐建议\n")
        report_lines.append(self._format_recommendations(audit_results))

        # 写入文件
        output_path = self.output_dir / output_filename
        with open(output_path, "w", encoding="utf-8") as f:
            f.writelines(report_lines)

        print(f"    ✅ 保存到: {output_path}")
        return output_path

    def generate_json_report(
        self,
        audit_results: Dict[str, Any],
        output_filename: str = "audit_metrics.json",
    ) -> Path:
        """
        生成 JSON 报告（机器可读）

        Args:
            audit_results: 审核结果字典
            output_filename: 输出文件名

        Returns:
            报告文件路径
        """
        print("  生成 JSON 报告...")

        # 添加元数据
        json_report = {
            "generated_at": datetime.now().isoformat(),
            "audit_results": audit_results,
        }

        # 写入文件
        output_path = self.output_dir / output_filename
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(json_report, f, indent=2, ensure_ascii=False)

        print(f"    ✅ 保存到: {output_path}")
        return output_path

    def _format_summary(self, results: Dict[str, Any]) -> str:
        """格式化执行摘要"""
        lines = []

        # 数据规模
        if "sample_metadata" in results:
            meta = results["sample_metadata"]
            lines.append(f"- **数据规模**: {meta.get('sample_count', 'N/A'):,} 样本\n")
            lines.append(f"- **采样策略**: {meta.get('sampling_method', 'N/A')}\n")
            lines.append(f"- **采样率**: {meta.get('sample_ratio', 'N/A'):.1%}\n")

        # 质量评分
        quality_score = self._calculate_quality_score(results)
        status = "✅ 通过" if quality_score >= 80 else "⚠️ 需要关注"
        lines.append(f"- **质量评分**: {quality_score}/100 ({status})\n")

        # 关键发现
        lines.append("\n**关键发现**:\n")
        if "quality" in results:
            quality = results["quality"]
            if "nan_patterns" in quality:
                nan_ratio = quality["nan_patterns"].get("overall_nan_ratio", 0)
                lines.append(f"- NaN 比率: {nan_ratio:.2%}\n")
            if "duplicates" in quality:
                dup_count = quality["duplicates"].get("exact_duplicates", 0)
                lines.append(f"- 重复样本: {dup_count:,}\n")

        if "statistics" in results and "class_imbalance" in results["statistics"]:
            imbalance = results["statistics"]["class_imbalance"]
            ratio = imbalance.get("imbalance_ratio", 0)
            lines.append(f"- 类别不平衡比率: {ratio:.2f}\n")

        return "".join(lines)

    def _format_data_overview(self, results: Dict[str, Any]) -> str:
        """格式化数据概览"""
        lines = []

        if "sample_metadata" in results:
            meta = results["sample_metadata"]
            lines.append(f"- **总样本数**: {meta.get('sample_count', 'N/A'):,}\n")
            lines.append(f"- **文件大小**: {meta.get('file_size_gb', 'N/A')} GB\n")

        if "quality" in results and "dimensions" in results["quality"]:
            dim = results["quality"]["dimensions"]
            lines.append(f"- **特征维度**: {dim.get('actual_dim', 'N/A')}\n")

        if "quality" in results and "temporal_consistency" in results["quality"]:
            temporal = results["quality"]["temporal_consistency"]
            if "coin_coverage" in temporal:
                coins = temporal["coin_coverage"].get("unique_coins", 0)
                lines.append(f"- **币种数量**: {coins}\n")
            if "timestamp" in temporal:
                lines.append(f"- **时间范围**: {temporal['timestamp'].get('min', 'N/A')} ~ {temporal['timestamp'].get('max', 'N/A')}\n")
                lines.append(f"- **时间跨度**: {temporal['timestamp'].get('span_days', 'N/A')} 天\n")

        return "".join(lines)

    def _format_quality_assessment(self, results: Dict[str, Any]) -> str:
        """格式化质量评估"""
        lines = []

        if "quality" not in results:
            return "未执行质量评估\n"

        quality = results["quality"]

        # 维度检查
        if "dimensions" in quality:
            dim = quality["dimensions"]
            status = "✅" if dim.get("dimension_match") else "❌"
            lines.append(f"**维度检查**: {status}\n")
            lines.append(f"- 预期维度: {dim.get('expected_dim')}\n")
            lines.append(f"- 实际维度: {dim.get('actual_dim')}\n")
            lines.append(f"- 不一致样本: {dim.get('inconsistent_samples', 0):,}\n\n")

        # NaN 分析
        if "nan_patterns" in quality:
            nan = quality["nan_patterns"]
            status = "✅" if nan.get("overall_nan_ratio", 1) < 0.01 else "⚠️"
            lines.append(f"**NaN 比率**: {status}\n")
            lines.append(f"- 总体 NaN 比率: {nan.get('overall_nan_ratio', 0):.2%}\n")
            lines.append(f"- 高 NaN 特征 (>5%): {len(nan.get('high_nan_features', []))}\n\n")

        # 重复检测
        if "duplicates" in quality:
            dup = quality["duplicates"]
            status = "✅" if dup.get("exact_duplicates", 1) == 0 else "⚠️"
            lines.append(f"**重复检测**: {status}\n")
            lines.append(f"- 精确重复: {dup.get('exact_duplicates', 0):,}\n")
            lines.append(f"- 近似重复: {dup.get('approx_duplicates', 0):,}\n\n")

        # 标签完整性
        if "label_integrity" in quality:
            label = quality["label_integrity"]
            if "target_direction" in label:
                td = label["target_direction"]
                status = "✅" if td.get("invalid_count", 1) == 0 else "⚠️"
                lines.append(f"**标签完整性**: {status}\n")
                lines.append(f"- 无效标签: {td.get('invalid_count', 0):,}\n")
                lines.append(f"- NaN 标签: {td.get('nan_count', 0):,}\n")

                if "distribution" in td:
                    lines.append("- 标签分布:\n")
                    for label_val, stats in td["distribution"].items():
                        lines.append(f"  - {label_val}: {stats['count']:,} ({stats['percentage']:.2f}%)\n")
                lines.append("\n")

        # 时序一致性
        if "temporal_consistency" in quality:
            temporal = quality["temporal_consistency"]
            if "timestamp" in temporal:
                ts = temporal["timestamp"]
                status = "✅" if ts.get("is_monotonic") else "⚠️"
                lines.append(f"**时序一致性**: {status}\n")
                lines.append(f"- 时间戳单调性: {'是' if ts.get('is_monotonic') else '否'}\n")

        return "".join(lines)

    def _format_statistical_analysis(self, results: Dict[str, Any]) -> str:
        """格式化统计分析"""
        lines = []

        if "statistics" not in results:
            return "未执行统计分析\n"

        stats = results["statistics"]

        # 异常值分析
        if "outliers" in stats:
            outliers = stats["outliers"]
            lines.append(f"**异常值分析** ({outliers.get('method', 'IQR')} 方法):\n")
            lines.append(f"- 有异常值的特征: {outliers.get('features_with_outliers', 0)}\n")

            if "top_outlier_features" in outliers:
                lines.append("- Top-10 异常值特征:\n")
                for col, info in list(outliers["top_outlier_features"].items())[:10]:
                    lines.append(f"  - {col}: {info['outlier_ratio']:.2%}\n")
            lines.append("\n")

        # 相关性分析
        if "correlations" in stats:
            corr = stats["correlations"]
            lines.append(f"**相关性分析**:\n")
            lines.append(f"- 高相关性对 (>0.95): {corr.get('high_corr_count', 0)}\n")

            if "high_correlation_pairs" in corr and corr["high_correlation_pairs"]:
                lines.append("- 示例高相关性对:\n")
                for pair in corr["high_correlation_pairs"][:5]:
                    lines.append(f"  - {pair['feature_1']} ↔ {pair['feature_2']}: {pair['correlation']:.3f}\n")
            lines.append("\n")

        # 类别不平衡
        if "class_imbalance" in stats:
            imbalance = stats["class_imbalance"]
            lines.append(f"**类别不平衡分析**:\n")
            lines.append(f"- 不平衡比率: {imbalance.get('imbalance_ratio', 0):.2f}\n")

            if "class_weights" in imbalance:
                lines.append("- 推荐类别权重:\n")
                for label, weight in imbalance["class_weights"].items():
                    lines.append(f"  - {label}: {weight:.2f}\n")

            if "recommendations" in imbalance:
                lines.append("- 建议:\n")
                for rec in imbalance["recommendations"]:
                    lines.append(f"  - {rec}\n")
            lines.append("\n")

        return "".join(lines)

    def _format_training_readiness(self, results: Dict[str, Any]) -> str:
        """格式化训练准备就绪"""
        lines = []

        if "training" not in results:
            return "未执行训练准备验证\n"

        training = results["training"]

        # 划分建议
        if "split_suggestion" in training:
            split = training["split_suggestion"]
            lines.append(f"**数据划分建议** ({split.get('strategy', 'time')} 策略):\n")
            if "split_sizes" in split:
                sizes = split["split_sizes"]
                lines.append(f"- 训练集: {sizes.get('train', 0):,} 样本\n")
                lines.append(f"- 验证集: {sizes.get('val', 0):,} 样本\n")
                lines.append(f"- 测试集: {sizes.get('test', 0):,} 样本\n")
            lines.append("\n")

        # MLX 兼容性
        if "mlx_compatibility" in training:
            mlx = training["mlx_compatibility"]
            status = "✅" if mlx.get("compatibility", {}).get("mlx_compatible") else "⚠️"
            lines.append(f"**MLX 兼容性**: {status}\n")

            if "batch_size_recommendation" in mlx:
                batch = mlx["batch_size_recommendation"]
                lines.append(f"- 推荐批次大小: {batch.get('recommended_batch_size')}\n")
                lines.append(f"- 每轮批次数: {batch.get('batches_per_epoch', 0):,}\n")

            if "memory_estimation" in mlx:
                mem = mlx["memory_estimation"]
                lines.append(f"- 数据内存占用: {mem.get('total_memory_gb', 0):.2f} GB\n")

            lines.append("\n")

        # 类别权重
        if "class_weights" in training:
            weights = training["class_weights"]
            if "class_weights" in weights:
                lines.append("**类别权重**:\n")
                lines.append("```python\n")
                lines.append(f"class_weights = {weights['class_weights']}\n")
                lines.append("```\n\n")

        return "".join(lines)

    def _format_visualizations(self, plot_paths: Dict[str, Path]) -> str:
        """格式化可视化部分"""
        lines = []

        if not plot_paths:
            return "未生成可视化图表\n"

        for name, path in plot_paths.items():
            if path and path.exists():
                # 相对路径
                rel_path = path.relative_to(self.output_dir.parent) if path.is_relative_to(self.output_dir.parent) else path
                lines.append(f"### {name.replace('_', ' ').title()}\n\n")
                lines.append(f"![{name}]({rel_path})\n\n")

        return "".join(lines)

    def _format_recommendations(self, results: Dict[str, Any]) -> str:
        """格式化推荐建议"""
        lines = []

        recommendations = []

        # 基于质量评估的建议
        if "quality" in results:
            quality = results["quality"]

            if "nan_patterns" in quality:
                nan_ratio = quality["nan_patterns"].get("overall_nan_ratio", 0)
                if nan_ratio > 0.05:
                    recommendations.append("⚠️ NaN 比率较高（>5%），建议检查数据收集流程")

            if "duplicates" in quality:
                dup_count = quality["duplicates"].get("exact_duplicates", 0)
                if dup_count > 0:
                    recommendations.append("⚠️ 发现重复样本，建议去重")

        # 基于统计分析的建议
        if "statistics" in results:
            stats = results["statistics"]

            if "class_imbalance" in stats:
                imbalance = stats["class_imbalance"]
                ratio = imbalance.get("imbalance_ratio", 0)
                if ratio > 10:
                    recommendations.append("⚠️ 严重类别不平衡，建议使用 SMOTE 或 Focal Loss")
                elif ratio > 3:
                    recommendations.append("ℹ️ 中等类别不平衡，建议使用 Class Weights")

            if "correlations" in stats:
                high_corr = stats["correlations"].get("high_corr_count", 0)
                if high_corr > 10:
                    recommendations.append("ℹ️ 发现较多高相关性特征，考虑 PCA 降维")

        # 基于训练准备的建议
        if "training" in results:
            training = results["training"]

            if "feature_scaling" in training:
                unscaled = training["feature_scaling"].get("unscaled_features", 0)
                if unscaled > 0:
                    recommendations.append("ℹ️ 部分特征未归一化，建议标准化")

        # 默认建议
        if not recommendations:
            recommendations.append("✅ 数据质量良好，可以开始训练")

        for rec in recommendations:
            lines.append(f"- {rec}\n")

        return "".join(lines)

    def _calculate_quality_score(self, results: Dict[str, Any]) -> int:
        """计算质量评分（0-100）"""
        score = 100

        if "quality" in results:
            quality = results["quality"]

            # NaN 扣分
            if "nan_patterns" in quality:
                nan_ratio = quality["nan_patterns"].get("overall_nan_ratio", 0)
                score -= min(nan_ratio * 100, 20)  # 最多扣 20 分

            # 重复扣分
            if "duplicates" in quality:
                dup_ratio = quality["duplicates"].get("exact_duplicates", 0) / quality.get("total_samples", 1)
                score -= min(dup_ratio * 100, 20)

            # 标签无效扣分
            if "label_integrity" in quality and "target_direction" in quality["label_integrity"]:
                invalid_ratio = quality["label_integrity"]["target_direction"].get("invalid_count", 0) / quality.get("total_samples", 1)
                score -= min(invalid_ratio * 100, 20)

        return max(0, int(score))
