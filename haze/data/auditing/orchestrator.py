"""
审核编排器

协调所有审核模块，提供统一的审核接口。
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime

from .config import AuditConfig
from .chunked_loader import ChunkedJSONLLoader
from .quality_auditor import DataQualityAuditor
from .statistical_analyzer import StatisticalAnalyzer
from .training_validator import TrainingValidator
from .visualizer import AuditVisualizer
from .report_generator import ReportGenerator


class AuditOrchestrator:
    """
    审核编排器

    协调所有模块执行完整审核流程：
    1. 数据加载（分块/采样）
    2. 质量审核
    3. 统计分析
    4. 训练准备验证
    5. 可视化生成
    6. 报告生成
    """

    def __init__(self, config: AuditConfig):
        """
        初始化编排器

        Args:
            config: 审核配置
        """
        self.config = config

        # 创建输出目录
        if config.output.timestamp_dir:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.output_dir = config.output.report_dir / timestamp
        else:
            self.output_dir = config.output.report_dir

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 初始化模块
        self.loader = ChunkedJSONLLoader(
            config.jsonl_path,
            chunk_size=config.performance.chunk_size
        )

        self.quality_auditor = DataQualityAuditor(
            expected_feature_dim=config.quality.expected_feature_dim,
            expected_labels=config.quality.expected_labels
        )

        self.statistical_analyzer = StatisticalAnalyzer(
            correlation_threshold=config.statistics.correlation_threshold,
            outlier_method=config.statistics.outlier_method,
            outlier_threshold=config.statistics.outlier_threshold
        )

        self.training_validator = TrainingValidator(
            split_strategy=config.training.split_strategy,
            train_ratio=config.training.train_ratio,
            val_ratio=config.training.val_ratio,
            test_ratio=config.training.test_ratio
        )

        self.visualizer = AuditVisualizer(
            output_dir=self.output_dir / "visualizations",
            dpi=config.visualization.dpi,
            figsize=config.visualization.figsize,
            style=config.visualization.style
        )

        self.report_generator = ReportGenerator(
            output_dir=self.output_dir
        )

        print(f"📁 输出目录: {self.output_dir}")

    def run_audit(self) -> Dict[str, Any]:
        """
        运行完整审核流程

        Returns:
            审核结果字典
        """
        print("=" * 80)
        print("🚀 开始数据审核")
        print("=" * 80)

        audit_results = {}

        try:
            # 1. 数据加载
            print("\n📂 [1/6] 数据加载...")
            df, sample_metadata = self._load_data()
            audit_results["sample_metadata"] = sample_metadata

            # 2. 质量审核
            print("\n🔍 [2/6] 质量审核...")
            audit_results["quality"] = self.quality_auditor.run_full_audit(
                df, expected_coins=self.config.quality.expected_coins
            )

            # 3. 统计分析
            print("\n📊 [3/6] 统计分析...")
            audit_results["statistics"] = self.statistical_analyzer.run_full_analysis(df)

            # 4. 训练准备验证
            print("\n🔧 [4/6] 训练准备验证...")
            audit_results["training"] = self.training_validator.run_full_validation(df)

            # 5. 可视化生成
            print("\n📊 [5/6] 生成可视化...")
            if self.config.output.save_visualizations:
                plot_paths = self.visualizer.generate_all_plots(df)
                audit_results["visualizations"] = {
                    name: str(path) for name, path in plot_paths.items() if path
                }
            else:
                plot_paths = {}
                print("  跳过可视化（配置禁用）")

            # 6. 报告生成
            print("\n📝 [6/6] 生成报告...")
            self._generate_reports(audit_results, plot_paths)

            # 保存配置快照
            self._save_config_snapshot()

            print("\n" + "=" * 80)
            print("✅ 审核完成！")
            print("=" * 80)
            print(f"📁 报告目录: {self.output_dir}")

            # 创建最新报告符号链接（仅在时间戳目录模式下）
            if self.config.output.timestamp_dir:
                self._create_latest_symlink()

            return audit_results

        except Exception as e:
            print(f"\n❌ 审核失败: {e}")
            import traceback
            traceback.print_exc()
            raise

    def _load_data(self) -> tuple:
        """加载数据（支持采样）"""
        file_metadata = self.loader.get_metadata()
        print(f"  文件: {file_metadata['file_path']}")
        print(f"  大小: {file_metadata['file_size_gb']} GB ({file_metadata['total_lines']:,} 行)")

        if self.config.sampling.enabled:
            print(f"  采样方法: {self.config.sampling.method}")
            print(f"  采样数量: {self.config.sampling.sample_size:,}")

            if self.config.sampling.method == "stratified":
                df = self.loader.stratified_sample(
                    sample_size=self.config.sampling.sample_size,
                    stratify_column="coin_id",
                    random_seed=self.config.sampling.random_seed
                )
            else:
                df = self.loader.random_sample(
                    sample_size=self.config.sampling.sample_size,
                    random_seed=self.config.sampling.random_seed
                )

            sample_metadata = {
                "file_size_gb": file_metadata["file_size_gb"],
                "total_lines": file_metadata["total_lines"],
                "sampling_enabled": True,
                "sampling_method": self.config.sampling.method,
                "sample_size": self.config.sampling.sample_size,
                "sample_count": len(df),
                "sample_ratio": len(df) / file_metadata["total_lines"],
            }
        else:
            print("  加载完整数据（无采样）")
            df = self.loader.load_full()

            sample_metadata = {
                "file_size_gb": file_metadata["file_size_gb"],
                "total_lines": file_metadata["total_lines"],
                "sampling_enabled": False,
                "sample_count": len(df),
                "sample_ratio": 1.0,
            }

        print(f"✅ 加载完成: {len(df):,} 样本")

        # 解析 features 列（如果存在）
        if "features" in df.columns:
            print("  检测到 features 列（未展开），部分功能可能受限")

        return df, sample_metadata

    def _generate_reports(self, audit_results: Dict[str, Any], plot_paths: Dict[str, Any]):
        """生成报告"""
        if "markdown" in self.config.output.formats:
            self.report_generator.generate_markdown_report(
                audit_results=audit_results,
                plot_paths=plot_paths
            )

        if "json" in self.config.output.formats:
            self.report_generator.generate_json_report(
                audit_results=audit_results
            )

    def _save_config_snapshot(self):
        """保存配置快照"""
        config_path = self.output_dir / "audit_config_used.yaml"

        with open(config_path, "w") as f:
            yaml.dump(
                {"audit": self.config.to_dict()},
                f,
                default_flow_style=False,
                allow_unicode=True
            )

        print(f"  ✅ 配置快照: {config_path}")

    def _create_latest_symlink(self):
        """创建最新报告符号链接"""
        latest_link = self.config.output.report_dir / "latest"

        try:
            if latest_link.exists() or latest_link.is_symlink():
                latest_link.unlink()

            latest_link.symlink_to(
                self.output_dir.name,
                target_is_directory=True
            )

            print(f"  ✅ 最新报告链接: {latest_link}")
        except Exception as e:
            print(f"  警告: 创建符号链接失败: {e}")

    def save_sample_metadata(self, metadata: Dict[str, Any]):
        """保存采样元数据"""
        metadata_path = self.output_dir / "sample_metadata.json"

        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"  ✅ 采样元数据: {metadata_path}")
