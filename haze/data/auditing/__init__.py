"""
数据审核系统

为 hazetrade 项目的 JSONL 训练数据提供全面的质量审核、统计分析和可视化报告。

核心模块：
- ChunkedJSONLLoader: 大文件分块加载器
- DataQualityAuditor: 数据质量审核器
- StatisticalAnalyzer: 统计分析引擎
- TrainingValidator: 训练准备验证器
- AuditVisualizer: 可视化引擎
- ReportGenerator: 报告生成器
- AuditOrchestrator: 审核编排器
"""

from .chunked_loader import ChunkedJSONLLoader
from .quality_auditor import DataQualityAuditor
from .statistical_analyzer import StatisticalAnalyzer
from .training_validator import TrainingValidator
from .visualizer import AuditVisualizer
from .report_generator import ReportGenerator
from .orchestrator import AuditOrchestrator

__all__ = [
    "ChunkedJSONLLoader",
    "DataQualityAuditor",
    "StatisticalAnalyzer",
    "TrainingValidator",
    "AuditVisualizer",
    "ReportGenerator",
    "AuditOrchestrator",
]

__version__ = "1.0.0"
