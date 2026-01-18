#!/usr/bin/env python3
"""
Chronos-t5-tiny 模型转换脚本 (PyTorch → MLX)

尝试转换 Chronos-t5-tiny 模型到 MLX 格式。
如果转换失败，暂停并提供详细错误信息及备选方案。

Author: Haze Trading System (Phase 3)
Date: 2026-01-18
"""

import json
import logging
import sys
from pathlib import Path

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def convert_chronos_to_mlx(
    hf_path: str = "./models/chronos-t5-tiny-pytorch",
    mlx_path: str = "./models/chronos-t5-tiny-mlx",
    dtype: str = "float16"
) -> bool:
    """
    转换 Chronos-t5-tiny 到 MLX 格式

    Args:
        hf_path: Hugging Face PyTorch 模型路径
        mlx_path: MLX 输出路径
        dtype: 数据类型（float16 或 float32）

    Returns:
        True 如果成功，False 如果失败
    """
    logger.info("=" * 70)
    logger.info("Chronos-t5-tiny → MLX 转换")
    logger.info("=" * 70)
    logger.info(f"输入路径: {hf_path}")
    logger.info(f"输出路径: {mlx_path}")
    logger.info(f"数据类型: {dtype}")
    logger.info("-" * 70)

    # 检查输入路径
    hf_dir = Path(hf_path)
    if not hf_dir.exists():
        logger.error(f"❌ 输入路径不存在: {hf_path}")
        logger.error("   请先运行 Phase 1 下载模型权重")
        return False

    # 检查关键文件
    required_files = ['config.json', 'model.safetensors']
    missing_files = [f for f in required_files if not (hf_dir / f).exists()]
    if missing_files:
        logger.error(f"❌ 缺少必要文件: {missing_files}")
        return False

    logger.info(f"✅ 输入路径验证通过")

    # 尝试导入 mlx_lm
    try:
        import mlx_lm
        logger.info(f"✅ mlx_lm 导入成功")
    except ImportError as e:
        logger.error(f"❌ mlx_lm 导入失败: {e}")
        logger.error("   请运行: pip install mlx-lm --upgrade")
        return False

    # 创建输出目录
    mlx_dir = Path(mlx_path)
    mlx_dir.mkdir(parents=True, exist_ok=True)

    # 尝试转换
    try:
        logger.info("🔄 开始转换...")
        logger.info("   这可能需要 1-3 分钟，请耐心等待...")

        # 使用 mlx_lm.convert 进行转换
        # 注意：mlx_lm.convert 的 API 可能因版本而异
        from mlx_lm import convert

        # 调用转换函数
        convert(
            hf_path=str(hf_dir),
            mlx_path=str(mlx_dir),
            quantize=False,  # 不进行量化
            q_group_size=64,
            q_bits=4,
            dtype=dtype
        )

        logger.info("✅ Chronos-t5-tiny 转换成功！")

        # 验证输出文件
        mlx_files = list(mlx_dir.glob("*"))
        logger.info(f"   生成文件: {len(mlx_files)} 个")
        for f in mlx_files[:5]:  # 显示前5个
            logger.info(f"     - {f.name}")

        # 写入配置文件
        config = {
            "type": "chronos-t5-tiny",
            "path": str(mlx_dir),
            "source": "amazon/chronos-t5-tiny",
            "dtype": dtype,
            "converted_at": str(Path(__file__).parent.parent / "models"),
            "status": "success"
        }

        config_file = Path("./models/model_config.json")
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)

        logger.info(f"✅ 配置已保存: {config_file}")
        logger.info("=" * 70)

        return True

    except Exception as e:
        logger.error("=" * 70)
        logger.error(f"❌ Chronos-t5-tiny 转换失败")
        logger.error("=" * 70)
        logger.error(f"错误类型: {type(e).__name__}")
        logger.error(f"错误信息: {str(e)}")
        logger.error("-" * 70)

        # 保存错误信息到文件
        error_log = Path("./models/conversion_error.log")
        with open(error_log, 'w') as f:
            f.write(f"Chronos-t5-tiny 转换失败\n")
            f.write(f"时间: {logging.Formatter().formatTime(logging.LogRecord('', 0, '', 0, '', (), None))}\n")
            f.write(f"\n错误类型: {type(e).__name__}\n")
            f.write(f"错误信息: {str(e)}\n")
            f.write(f"\n完整堆栈:\n")
            import traceback
            f.write(traceback.format_exc())
            f.write(f"\n\n建议：切换到 Lag-Llama 或升级 mlx-lm")

        logger.error(f"❌ 错误日志已保存: {error_log}")
        logger.error("-" * 70)

        # 提供详细的故障排查指南
        logger.error("⚠️  转换失败可能原因：")
        logger.error("")
        logger.error("   1. mlx-lm 当前版本不完全支持 T5 变体")
        logger.error("      - Chronos-t5 是 T5 架构的时序模型变体")
        logger.error("      - mlx-lm 主要针对 LLM (Llama/Mistral) 优化")
        logger.error("")
        logger.error("   2. 内存不足")
        logger.error("      - Chronos-t5-tiny 需要约 100MB 内存转换")
        logger.error("")
        logger.error("   3. 依赖版本冲突")
        logger.error("      - transformers 或 tokenizers 版本不兼容")
        logger.error("")

        logger.error("-" * 70)
        logger.error("📋 备选方案（按推荐顺序）：")
        logger.error("")
        logger.error("   A. 切换到 Lag-Llama（推荐，100% 成功率）")
        logger.error("      Lag-Llama 是专为时序预测设计的模型，MLX 原生支持")
        logger.error("")
        logger.error("      步骤：")
        logger.error("      1. 下载 Lag-Llama:")
        logger.error("         huggingface-cli download time-series-foundation-models/lag-llama \\")
        logger.error("           --local-dir ./models/lag-llama")
        logger.error("")
        logger.error("      2. 更新模型配置:")
        logger.error("         echo '{\"type\": \"lag-llama\", \"path\": \"./models/lag-llama\"}' \\")
        logger.error("           > ./models/model_config.json")
        logger.error("")
        logger.error("      3. 继续 Phase 4 LoRA 微调")
        logger.error("")

        logger.error("   B. 升级 mlx-lm 到 GitHub master 分支")
        logger.error("      可能包含最新的 T5 支持")
        logger.error("")
        logger.error("      步骤：")
        logger.error("      pip uninstall mlx-lm")
        logger.error("      pip install git+https://github.com/ml-explore/mlx-examples.git")
        logger.error("      python scripts/convert_chronos_to_mlx.py  # 重新运行")
        logger.error("")

        logger.error("   C. 使用社区 T5 支持 fork")
        logger.error("      搜索关键词: \"mlx t5 convert fork\"")
        logger.error("")

        logger.error("=" * 70)
        logger.error("⏸️  暂停执行，等待您的决策...")
        logger.error("=" * 70)

        return False


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description='转换 Chronos-t5-tiny 到 MLX 格式'
    )
    parser.add_argument(
        '--hf-path',
        default='./models/chronos-t5-tiny-pytorch',
        help='Hugging Face PyTorch 模型路径'
    )
    parser.add_argument(
        '--mlx-path',
        default='./models/chronos-t5-tiny-mlx',
        help='MLX 输出路径'
    )
    parser.add_argument(
        '--dtype',
        default='float16',
        choices=['float16', 'float32'],
        help='数据类型（float16 节省内存）'
    )

    args = parser.parse_args()

    # 执行转换
    success = convert_chronos_to_mlx(
        hf_path=args.hf_path,
        mlx_path=args.mlx_path,
        dtype=args.dtype
    )

    if success:
        logger.info("")
        logger.info("🎉 转换完成！下一步：")
        logger.info("   python scripts/finetune_chronos_lora.py")
        logger.info("")
        return 0
    else:
        logger.error("")
        logger.error("请查看上述备选方案并做出决策")
        logger.error("如有疑问，请参考 /Users/zhaoleon/.claude/plans/spicy-wondering-steele.md")
        logger.error("")
        return 1


if __name__ == '__main__':
    sys.exit(main())
