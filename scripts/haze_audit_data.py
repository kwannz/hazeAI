#!/usr/bin/env python3
"""
数据审核 CLI 工具

用法：
    python scripts/audit_data.py --config configs/audit_config.yaml
    python scripts/audit_data.py --config configs/audit_config.yaml --sample-rate 0.01
    python scripts/audit_data.py --help
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from haze.data.auditing.config import AuditConfig
from haze.data.auditing.orchestrator import AuditOrchestrator


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="数据审核 CLI 工具 - hazetrade 项目",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 使用默认配置（10% 采样）
  python scripts/audit_data.py --config configs/audit_config.yaml

  # 快速验证（1% 采样）
  python scripts/audit_data.py --config configs/audit_config.yaml --sample-rate 0.01

  # 完整审核（无采样）
  python scripts/audit_data.py --config configs/audit_config.yaml --no-sampling

  # 指定输出目录
  python scripts/audit_data.py --config configs/audit_config.yaml --output reports/custom_audit
        """
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/audit_config.yaml"),
        help="配置文件路径（YAML 格式）",
    )

    parser.add_argument(
        "--sample-rate",
        type=float,
        help="采样率（0.0-1.0），覆盖配置文件中的设置",
    )

    parser.add_argument(
        "--no-sampling",
        action="store_true",
        help="禁用采样，加载完整数据（警告：89GB 文件！）",
    )

    parser.add_argument(
        "--output",
        type=Path,
        help="输出目录，覆盖配置文件中的设置",
    )

    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="跳过可视化生成（加快速度）",
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 检查配置文件
    if not args.config.exists():
        print(f"❌ 错误: 配置文件不存在: {args.config}")
        sys.exit(1)

    # 加载配置
    print(f"📝 加载配置: {args.config}")
    config = AuditConfig.from_yaml(args.config)

    # 应用命令行参数覆盖
    if args.no_sampling:
        config.sampling.enabled = False
        print("⚠️  警告: 已禁用采样，将加载完整数据（可能需要 4-6 小时）")

    if args.sample_rate is not None:
        if not (0.0 <= args.sample_rate <= 1.0):
            print("❌ 错误: 采样率必须在 0.0-1.0 之间")
            sys.exit(1)

        config.sampling.enabled = True

        # 动态获取文件行数计算采样数量
        from haze.data.auditing.chunked_loader import ChunkedJSONLLoader
        loader = ChunkedJSONLLoader(config.jsonl_path)
        total_lines = loader.count_lines()
        config.sampling.sample_size = int(total_lines * args.sample_rate)

        print(f"📊 采样率: {args.sample_rate:.1%} ({config.sampling.sample_size:,} 样本)")

    if args.output:
        config.output.report_dir = args.output
        print(f"📁 输出目录: {args.output}")

    if args.no_viz:
        config.output.save_visualizations = False
        print("⏭️  跳过可视化生成")

    # 检查输入文件
    if not config.jsonl_path.exists():
        print(f"❌ 错误: 输入文件不存在: {config.jsonl_path}")
        print("   请先运行数据生成脚本：python scripts/generate_freqtrade_jsonl.py")
        sys.exit(1)

    # 运行审核
    try:
        orchestrator = AuditOrchestrator(config)
        audit_results = orchestrator.run_audit()

        print("\n" + "=" * 80)
        print("🎉 审核成功完成！")
        print("=" * 80)

        # 显示关键指标
        if "quality" in audit_results:
            quality = audit_results["quality"]

            if "nan_patterns" in quality:
                nan_ratio = quality["nan_patterns"].get("overall_nan_ratio", 0)
                print(f"📊 NaN 比率: {nan_ratio:.2%}")

            if "label_integrity" in quality and "target_direction" in quality["label_integrity"]:
                label_dist = quality["label_integrity"]["target_direction"].get("distribution", {})
                print("📊 标签分布:")
                for label, stats in label_dist.items():
                    print(f"   {label}: {stats['count']:,} ({stats['percentage']:.2f}%)")

        if "statistics" in audit_results and "class_imbalance" in audit_results["statistics"]:
            imbalance = audit_results["statistics"]["class_imbalance"]
            ratio = imbalance.get("imbalance_ratio", 0)
            print(f"⚖️  类别不平衡比率: {ratio:.2f}")

        print(f"\n📁 查看报告: {orchestrator.output_dir / 'audit_report.md'}")

    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断")
        sys.exit(130)

    except Exception as e:
        print(f"\n❌ 审核失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
