#!/usr/bin/env python3
"""
验证 Lag-Llama 数据生成脚本修复效果

检查项：
1. 特征维度是否正确（122维）
2. 是否有NaN值
3. 零值特征占比
4. 时序窗口格式是否正确

Author: HazeTrade Team
Date: 2026-01-18
"""

import json
import numpy as np
from pathlib import Path
import argparse
import logging
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def verify_jsonl_file(jsonl_path: Path, sample_count: int = 100):
    """
    验证JSONL文件的数据质量
    
    Args:
        jsonl_path: JSONL文件路径
        sample_count: 检查的样本数量
    """
    logger.info("=" * 80)
    logger.info(f"📝 验证文件: {jsonl_path}")
    logger.info("=" * 80)
    
    if not jsonl_path.exists():
        logger.error(f"❌ 文件不存在: {jsonl_path}")
        return False
    
    # 读取样本
    samples = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= sample_count:
                break
            try:
                sample = json.loads(line)
                samples.append(sample)
            except json.JSONDecodeError as e:
                logger.error(f"❌ 第 {i+1} 行JSON解析失败: {e}")
                return False
    
    if not samples:
        logger.error("❌ 没有读取到任何样本")
        return False
    
    logger.info(f"✅ 成功读取 {len(samples)} 条样本")
    
    # 验证1: 检查数据结构
    logger.info("\n" + "=" * 80)
    logger.info("📋 检查1: 数据结构验证")
    logger.info("=" * 80)
    
    first_sample = samples[0]
    required_keys = ['input_features', 'target_direction', 'target_return']
    
    for key in required_keys:
        if key not in first_sample:
            logger.error(f"❌ 缺少必需字段: {key}")
            return False
    
    logger.info(f"✅ 数据结构正确，包含所有必需字段: {required_keys}")
    
    # 验证2: 时序窗口维度
    logger.info("\n" + "=" * 80)
    logger.info("📋 检查2: 时序窗口维度验证")
    logger.info("=" * 80)
    
    input_seq = first_sample['input_features']
    
    if not isinstance(input_seq, list):
        logger.error(f"❌ input_features 应该是列表，实际类型: {type(input_seq)}")
        return False
    
    context_length = len(input_seq)
    logger.info(f"   历史窗口长度 (context_length): {context_length}")
    
    if context_length == 0:
        logger.error("❌ 历史窗口长度为0")
        return False
    
    feature_dim = len(input_seq[0])
    logger.info(f"   特征维度 (feature_dim): {feature_dim}")
    
    expected_dim = 122  # 2 metadata + 120 features
    if feature_dim != expected_dim:
        logger.error(f"❌ 特征维度错误！期望 {expected_dim}，实际 {feature_dim}")
        return False
    
    logger.info(f"✅ 特征维度正确: {feature_dim} (2元数据 + 12时间框架 × 10特征 = 122)")
    
    # 验证所有样本的维度一致性
    dimension_errors = []
    for i, sample in enumerate(samples):
        seq = sample['input_features']
        if len(seq) != context_length:
            dimension_errors.append((i, len(seq)))
        elif len(seq[0]) != feature_dim:
            dimension_errors.append((i, len(seq[0])))
    
    if dimension_errors:
        logger.error(f"❌ 发现 {len(dimension_errors)} 个样本维度不一致:")
        for idx, dim in dimension_errors[:5]:  # 只显示前5个
            logger.error(f"   样本 {idx}: 维度 {dim}")
        return False
    
    logger.info(f"✅ 所有 {len(samples)} 个样本维度一致")
    
    # 验证3: NaN值检查
    logger.info("\n" + "=" * 80)
    logger.info("📋 检查3: NaN值检查")
    logger.info("=" * 80)
    
    nan_count = 0
    total_values = 0
    
    for sample in samples:
        seq = sample['input_features']
        for timestep in seq:
            for value in timestep:
                total_values += 1
                if isinstance(value, (int, float)) and np.isnan(value):
                    nan_count += 1
    
    nan_percentage = (nan_count / total_values * 100) if total_values > 0 else 0
    
    logger.info(f"   总数值数量: {total_values:,}")
    logger.info(f"   NaN数量: {nan_count:,}")
    logger.info(f"   NaN占比: {nan_percentage:.4f}%")
    
    if nan_count > 0:
        logger.error(f"❌ 发现 {nan_count} 个NaN值！")
        return False
    
    logger.info("✅ 没有NaN值")
    
    # 验证4: 零值统计
    logger.info("\n" + "=" * 80)
    logger.info("📋 检查4: 零值统计")
    logger.info("=" * 80)
    
    zero_count = 0
    feature_zero_counts = defaultdict(int)
    
    for sample in samples:
        seq = sample['input_features']
        for timestep in seq:
            for feat_idx, value in enumerate(timestep):
                if value == 0.0 or value == 0:
                    zero_count += 1
                    feature_zero_counts[feat_idx] += 1
    
    zero_percentage = (zero_count / total_values * 100) if total_values > 0 else 0
    
    logger.info(f"   零值数量: {zero_count:,}")
    logger.info(f"   零值占比: {zero_percentage:.2f}%")
    
    # 找出零值最多的特征
    top_zero_features = sorted(feature_zero_counts.items(), key=lambda x: x[1], reverse=True)[:5]
    
    if top_zero_features:
        logger.info(f"\n   零值最多的5个特征:")
        for feat_idx, count in top_zero_features:
            feat_name = get_feature_name(feat_idx)
            feat_percentage = (count / (len(samples) * context_length) * 100)
            logger.info(f"      特征 {feat_idx} ({feat_name}): {count:,} 次 ({feat_percentage:.2f}%)")
    
    if zero_percentage > 50:
        logger.warning(f"⚠️ 零值占比过高 ({zero_percentage:.2f}%)，可能部分指标计算失败")
    else:
        logger.info(f"✅ 零值占比合理 ({zero_percentage:.2f}%)")
    
    # 验证5: 标签分布
    logger.info("\n" + "=" * 80)
    logger.info("📋 检查5: 标签分布")
    logger.info("=" * 80)
    
    direction_counts = defaultdict(int)
    returns = []
    
    for sample in samples:
        direction = sample['target_direction']
        ret = sample['target_return']
        
        direction_counts[direction] += 1
        returns.append(ret)
    
    logger.info(f"   方向分布:")
    for direction in [-1, 0, 1]:
        count = direction_counts[direction]
        percentage = (count / len(samples) * 100)
        label = {-1: "空", 0: "中性", 1: "多"}[direction]
        logger.info(f"      {label} ({direction:2d}): {count:4d} 样本 ({percentage:5.2f}%)")
    
    returns_array = np.array(returns)
    logger.info(f"\n   回报统计:")
    logger.info(f"      最小值: {returns_array.min():.6f}")
    logger.info(f"      最大值: {returns_array.max():.6f}")
    logger.info(f"      均值:   {returns_array.mean():.6f}")
    logger.info(f"      标准差: {returns_array.std():.6f}")
    
    # 最终结果
    logger.info("\n" + "=" * 80)
    logger.info("✅ 验证通过！数据质量良好")
    logger.info("=" * 80)
    
    return True


def get_feature_name(feat_idx: int) -> str:
    """
    根据特征索引获取特征名称
    
    Args:
        feat_idx: 特征索引 (0-121)
    
    Returns:
        str: 特征名称
    """
    if feat_idx == 0:
        return "timestamp"
    elif feat_idx == 1:
        return "coin_id"
    else:
        # 120个指标特征
        indicator_idx = feat_idx - 2  # 减去2个元数据
        
        timeframes = ['1m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '3d', '1w']
        indicators = [
            'ai_supertrend', 'market_structure_fvg', 'ai_momentum_index',
            'pd_array_breaker', 'dynamic_macd_ha', 'volume_algo_profile',
            'linear_regression_zones', 'pivot_signals', 'atr2_signals', 'imbalance'
        ]
        
        tf_idx = indicator_idx // 10  # 每个时间框架10个特征
        ind_idx = indicator_idx % 10
        
        if tf_idx < len(timeframes) and ind_idx < len(indicators):
            return f"{timeframes[tf_idx]}_{indicators[ind_idx]}"
        else:
            return f"unknown_{feat_idx}"


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='验证Lag-Llama JSONL数据质量')
    parser.add_argument(
        '--file',
        type=str,
        default='./data/jsonl/crypto_lagllama_122d.jsonl',
        help='JSONL文件路径'
    )
    parser.add_argument(
        '--sample-count',
        type=int,
        default=100,
        help='检查的样本数量'
    )
    
    args = parser.parse_args()
    
    jsonl_path = Path(args.file)
    success = verify_jsonl_file(jsonl_path, args.sample_count)
    
    if success:
        logger.info("\n🎉 验证成功！")
        exit(0)
    else:
        logger.error("\n❌ 验证失败！")
        exit(1)


if __name__ == "__main__":
    main()
