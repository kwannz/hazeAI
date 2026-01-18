"""
审核系统配置类

管理数据审核系统的所有配置参数。
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Any
import yaml


@dataclass
class SamplingConfig:
    """采样配置"""
    enabled: bool = True
    method: str = "stratified"  # stratified, random
    sample_size: int = 917090  # 默认 10% 采样
    random_seed: int = 42


@dataclass
class PerformanceConfig:
    """性能配置"""
    num_workers: int = 16  # M4 Pro Max 16 核心
    chunk_size: int = 100000
    max_memory_gb: int = 100


@dataclass
class QualityConfig:
    """质量检查配置"""
    expected_feature_dim: int = 590
    max_nan_ratio: float = 0.01
    expected_coins: List[str] = field(default_factory=lambda: [
        "BTC/USDT:USDT",
        "ETH/USDT:USDT",
        "SOL/USDT:USDT"
    ])
    expected_labels: List[int] = field(default_factory=lambda: [-1, 0, 1])


@dataclass
class StatisticsConfig:
    """统计分析配置"""
    correlation_threshold: float = 0.95
    outlier_method: str = "iqr"  # iqr, zscore
    outlier_threshold: float = 1.5
    stationarity_sample_size: int = 10000


@dataclass
class TrainingConfig:
    """训练配置"""
    split_strategy: str = "time"  # time, random
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class VisualizationConfig:
    """可视化配置"""
    dpi: int = 300
    figsize: tuple = (12, 8)
    top_features: int = 50
    style: str = "seaborn-v0_8-darkgrid"


@dataclass
class OutputConfig:
    """输出配置"""
    report_dir: Path = Path("reports/data_audit")
    formats: List[str] = field(default_factory=lambda: ["markdown", "json"])
    save_visualizations: bool = True
    timestamp_dir: bool = True


@dataclass
class AuditConfig:
    """完整审核配置"""
    jsonl_path: Path
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    statistics: StatisticsConfig = field(default_factory=StatisticsConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "AuditConfig":
        """从 YAML 文件加载配置"""
        with open(yaml_path, "r") as f:
            config_dict = yaml.safe_load(f)

        audit_dict = config_dict.get("audit", {})

        return cls(
            jsonl_path=Path(audit_dict["jsonl_path"]),
            sampling=SamplingConfig(**audit_dict.get("sampling", {})),
            performance=PerformanceConfig(**audit_dict.get("performance", {})),
            quality=QualityConfig(**audit_dict.get("quality", {})),
            statistics=StatisticsConfig(**audit_dict.get("statistics", {})),
            training=TrainingConfig(**audit_dict.get("training", {})),
            visualization=VisualizationConfig(**audit_dict.get("visualization", {})),
            output=OutputConfig(
                report_dir=Path(audit_dict.get("output", {}).get("report_dir", "reports/data_audit")),
                formats=audit_dict.get("output", {}).get("formats", ["markdown", "json"]),
                save_visualizations=audit_dict.get("output", {}).get("save_visualizations", True),
                timestamp_dir=audit_dict.get("output", {}).get("timestamp_dir", True),
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "jsonl_path": str(self.jsonl_path),
            "sampling": {
                "enabled": self.sampling.enabled,
                "method": self.sampling.method,
                "sample_size": self.sampling.sample_size,
                "random_seed": self.sampling.random_seed,
            },
            "performance": {
                "num_workers": self.performance.num_workers,
                "chunk_size": self.performance.chunk_size,
                "max_memory_gb": self.performance.max_memory_gb,
            },
            "quality": {
                "expected_feature_dim": self.quality.expected_feature_dim,
                "max_nan_ratio": self.quality.max_nan_ratio,
                "expected_coins": self.quality.expected_coins,
                "expected_labels": self.quality.expected_labels,
            },
            "statistics": {
                "correlation_threshold": self.statistics.correlation_threshold,
                "outlier_method": self.statistics.outlier_method,
                "outlier_threshold": self.statistics.outlier_threshold,
            },
            "training": {
                "split_strategy": self.training.split_strategy,
                "train_ratio": self.training.train_ratio,
                "val_ratio": self.training.val_ratio,
                "test_ratio": self.training.test_ratio,
            },
            "visualization": {
                "dpi": self.visualization.dpi,
                "figsize": self.visualization.figsize,
                "top_features": self.visualization.top_features,
            },
            "output": {
                "report_dir": str(self.output.report_dir),
                "formats": self.output.formats,
                "save_visualizations": self.output.save_visualizations,
            },
        }
