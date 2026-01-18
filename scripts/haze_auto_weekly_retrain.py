#!/usr/bin/env python3
"""
每周自动重训练脚本

功能：
1. 下载最新 7 天 OHLCV 数据
2. 生成新的 JSONL 训练数据
3. 从基础模型微调生成新 adapter
4. 评估并比较历史版本
5. 记录版本历史

注意：
- 每次从基础模型开始微调，禁止增量训练
- 生成独立 adapter：crypto_lora_YYYYMMDD
- 自动选择最佳 adapter（可选）

Author: Haze Trading System (Phase 5)
Date: 2026-01-18
"""

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VersionHistory:
    """Adapter 版本历史管理"""

    def __init__(self, history_file: str = "./adapters/version_history.json"):
        """
        初始化版本历史管理器

        Args:
            history_file: 版本历史文件路径
        """
        self.history_file = Path(history_file)
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

        # 加载现有历史
        if self.history_file.exists():
            with open(self.history_file, 'r') as f:
                self.history = json.load(f)
        else:
            self.history = {
                'adapters': [],
                'best_adapter': None
            }

    def add_version(
        self,
        adapter_path: str,
        metadata: Dict,
        is_best: bool = False
    ):
        """
        添加新版本记录

        Args:
            adapter_path: Adapter 路径
            metadata: 元数据（包含评估指标）
            is_best: 是否为最佳版本
        """
        version_record = {
            'adapter_path': adapter_path,
            'created_at': metadata.get('created_at', datetime.now().isoformat()),
            'test_metrics': metadata.get('test_metrics', {}),
            'is_best': is_best
        }

        self.history['adapters'].append(version_record)

        if is_best:
            self.history['best_adapter'] = adapter_path

        self.save()

    def get_best_adapter(self) -> Optional[str]:
        """
        获取最佳 adapter 路径

        Returns:
            最佳 adapter 路径，或 None
        """
        return self.history.get('best_adapter')

    def compare_versions(self) -> Dict:
        """
        比较所有版本性能

        Returns:
            版本对比报告
        """
        if not self.history['adapters']:
            return {'message': '无历史版本'}

        # 按方向准确率排序
        sorted_versions = sorted(
            self.history['adapters'],
            key=lambda x: x['test_metrics'].get('direction_accuracy', 0),
            reverse=True
        )

        return {
            'total_versions': len(self.history['adapters']),
            'best_adapter': self.history['best_adapter'],
            'top_5': sorted_versions[:5]
        }

    def save(self):
        """保存版本历史到文件"""
        with open(self.history_file, 'w') as f:
            json.dump(self.history, f, indent=2)

        logger.info(f"✅ 版本历史已保存: {self.history_file}")


def download_latest_data(
    pairs: List[str],
    days: int = 7,
    datadir: str = "./user_data/data/binance"
) -> bool:
    """
    下载最新 N 天的 OHLCV 数据

    Args:
        pairs: 交易对列表
        days: 天数
        datadir: 数据目录

    Returns:
        是否成功
    """
    logger.info("=" * 70)
    logger.info(f"下载最新 {days} 天数据")
    logger.info("=" * 70)

    # 计算日期范围
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days)

    start_str = start_date.strftime('%Y%m%d')
    end_str = end_date.strftime('%Y%m%d')

    logger.info(f"日期范围: {start_str} - {end_str}")
    logger.info(f"交易对: {pairs}")

    # 调用 freqtrade 下载工具（假设已安装）
    # 如果不可用，可以用 ccxt 或 Tardis
    try:
        cmd = [
            'freqtrade',
            'download-data',
            '--exchange', 'binance',
            '--pairs'] + pairs + [
            '--timeframes', '1m', '5m', '15m', '1h', '4h', '1d',
            '--timerange', f'{start_str}-{end_str}',
            '--datadir', datadir
        ]

        logger.info(f"执行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)

        logger.info("✅ 数据下载成功")
        logger.info(result.stdout)

        return True

    except subprocess.CalledProcessError as e:
        logger.error(f"❌ 数据下载失败: {e}")
        logger.error(e.stderr)
        return False

    except FileNotFoundError:
        logger.warning("⚠️  freqtrade 未安装，跳过数据下载")
        logger.warning("   请手动下载数据或安装 freqtrade")
        return False


def generate_jsonl_data(
    pairs: List[str],
    output_path: str = "./data/jsonl/crypto_training.jsonl"
) -> bool:
    """
    生成 JSONL 训练数据

    Args:
        pairs: 交易对列表
        output_path: 输出路径

    Returns:
        是否成功
    """
    logger.info("=" * 70)
    logger.info("生成 JSONL 训练数据")
    logger.info("=" * 70)

    try:
        cmd = [
            'python',
            'scripts/generate_jsonl_data.py',
            '--pairs'] + pairs + [
            '--output', output_path
        ]

        logger.info(f"执行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)

        logger.info("✅ JSONL 数据生成成功")
        logger.info(result.stdout)

        return True

    except subprocess.CalledProcessError as e:
        logger.error(f"❌ JSONL 生成失败: {e}")
        logger.error(e.stderr)
        return False


def finetune_new_adapter(
    jsonl_path: str = "./data/jsonl/crypto_training.jsonl",
    output_dir: Optional[str] = None
) -> Optional[str]:
    """
    微调生成新 adapter

    Args:
        jsonl_path: JSONL 数据路径
        output_dir: 输出目录（None = 自动生成）

    Returns:
        Adapter 路径，或 None（失败）
    """
    logger.info("=" * 70)
    logger.info("开始 LoRA 微调")
    logger.info("=" * 70)

    if output_dir is None:
        output_dir = f"./adapters/crypto_lora_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    try:
        cmd = [
            'python',
            'scripts/finetune_chronos_lora.py',
            '--jsonl', jsonl_path,
            '--output', output_dir
        ]

        logger.info(f"执行命令: {' '.join(cmd)}")
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)

        logger.info("✅ LoRA 微调成功")
        logger.info(result.stdout)

        return output_dir

    except subprocess.CalledProcessError as e:
        logger.error(f"❌ LoRA 微调失败: {e}")
        logger.error(e.stderr)
        return None


def evaluate_and_compare(
    new_adapter_path: str,
    version_history: VersionHistory
) -> bool:
    """
    评估新 adapter 并与历史对比

    Args:
        new_adapter_path: 新 adapter 路径
        version_history: 版本历史管理器

    Returns:
        是否为最佳版本
    """
    logger.info("=" * 70)
    logger.info("评估新 Adapter")
    logger.info("=" * 70)

    # 读取新 adapter 元数据
    metadata_file = Path(new_adapter_path) / 'adapter_metadata.json'
    if not metadata_file.exists():
        logger.error(f"❌ 未找到元数据文件: {metadata_file}")
        return False

    with open(metadata_file, 'r') as f:
        metadata = json.load(f)

    test_metrics = metadata.get('test_metrics', {})
    direction_acc = test_metrics.get('direction_accuracy', 0)
    return_mae = test_metrics.get('return_mae', float('inf'))

    logger.info(f"新 Adapter 性能:")
    logger.info(f"  方向准确率: {direction_acc:.2%}")
    logger.info(f"  Return MAE: {return_mae:.4f}")

    # 与最佳版本对比
    best_adapter = version_history.get_best_adapter()

    if best_adapter is None:
        logger.info("  这是第一个 adapter，自动设为最佳")
        is_best = True
    else:
        # 读取最佳 adapter 元数据
        best_metadata_file = Path(best_adapter) / 'adapter_metadata.json'
        with open(best_metadata_file, 'r') as f:
            best_metadata = json.load(f)

        best_acc = best_metadata['test_metrics']['direction_accuracy']
        best_mae = best_metadata['test_metrics']['return_mae']

        logger.info(f"\n最佳 Adapter 性能 ({best_adapter}):")
        logger.info(f"  方向准确率: {best_acc:.2%}")
        logger.info(f"  Return MAE: {best_mae:.4f}")

        # 判断是否更优（方向准确率优先）
        if direction_acc > best_acc:
            logger.info("\n✅ 新 adapter 性能更优，更新最佳版本")
            is_best = True
        elif direction_acc == best_acc and return_mae < best_mae:
            logger.info("\n✅ 新 adapter 性能更优（MAE 更低），更新最佳版本")
            is_best = True
        else:
            logger.info("\n当前最佳版本保持不变")
            is_best = False

    # 记录版本历史
    version_history.add_version(new_adapter_path, metadata, is_best)

    return is_best


def weekly_retrain(
    pairs: List[str] = None,
    download_days: int = 7,
    skip_download: bool = False
):
    """
    每周自动重训练主流程

    Args:
        pairs: 交易对列表
        download_days: 下载天数
        skip_download: 是否跳过下载（用于测试）
    """
    logger.info("\n" + "=" * 70)
    logger.info("每周自动重训练流程")
    logger.info("=" * 70)
    logger.info(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70 + "\n")

    if pairs is None:
        pairs = ['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT']

    version_history = VersionHistory()

    # 步骤 1: 下载最新数据
    if not skip_download:
        success = download_latest_data(pairs, days=download_days)
        if not success:
            logger.warning("⚠️  数据下载失败，继续使用现有数据")

    # 步骤 2: 生成 JSONL 数据
    jsonl_path = "./data/jsonl/crypto_training.jsonl"
    success = generate_jsonl_data(pairs, output_path=jsonl_path)
    if not success:
        logger.error("❌ JSONL 生成失败，终止训练")
        return False

    # 步骤 3: 微调生成新 adapter
    new_adapter_path = finetune_new_adapter(jsonl_path=jsonl_path)
    if new_adapter_path is None:
        logger.error("❌ LoRA 微调失败，终止训练")
        return False

    # 步骤 4: 评估并记录版本
    is_best = evaluate_and_compare(new_adapter_path, version_history)

    # 步骤 5: 显示版本对比报告
    logger.info("\n" + "=" * 70)
    logger.info("版本对比报告")
    logger.info("=" * 70)

    comparison = version_history.compare_versions()
    logger.info(f"总版本数: {comparison['total_versions']}")
    logger.info(f"当前最佳: {comparison['best_adapter']}")
    logger.info("\nTop 5 版本:")

    for i, version in enumerate(comparison['top_5'], 1):
        metrics = version['test_metrics']
        logger.info(
            f"  {i}. {version['adapter_path']} "
            f"(Acc: {metrics.get('direction_accuracy', 0):.2%}, "
            f"MAE: {metrics.get('return_mae', 0):.4f})"
        )

    logger.info("=" * 70 + "\n")

    logger.info("✅ 每周重训练流程完成！")

    return True


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='每周自动重训练脚本'
    )
    parser.add_argument(
        '--pairs',
        nargs='+',
        default=['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT'],
        help='交易对列表'
    )
    parser.add_argument(
        '--download-days',
        type=int,
        default=7,
        help='下载最近 N 天数据（默认 7）'
    )
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='跳过数据下载（用于测试）'
    )

    args = parser.parse_args()

    try:
        success = weekly_retrain(
            pairs=args.pairs,
            download_days=args.download_days,
            skip_download=args.skip_download
        )

        if success:
            logger.info("\n下一步：配置定时任务")
            logger.info("  macOS: launchctl load ~/Library/LaunchAgents/com.hazetrade.weekly_retrain.plist")
            logger.info("  Linux: crontab -e")
            return 0
        else:
            return 1

    except Exception as e:
        logger.error(f"❌ 重训练失败: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
