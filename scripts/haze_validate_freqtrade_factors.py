#!/usr/bin/env python3
"""
=================================================================
Freqtrade因子数据验证脚本
=================================================================
功能：
  1. 加载生成的JSONL文件
  2. 验证数据质量（特征维度、NaN比例、标签分布等）
  3. 因子相关性分析
  4. 生成Markdown格式验证报告

Author: HazeTrade Team
Date: 2026-01-18
=================================================================
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm


# =================================================================
# 日志配置
# =================================================================
def setup_logging(verbose: bool = False) -> logging.Logger:
    """配置日志系统"""
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)

    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG if verbose else logging.INFO)

    # 日志格式
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    return logger


# =================================================================
# 数据加载
# =================================================================
def load_jsonl_data(
    jsonl_path: Path,
    sample_size: Optional[int] = None,
    logger: Optional[logging.Logger] = None
) -> pd.DataFrame:
    """
    加载JSONL文件到DataFrame

    Args:
        jsonl_path: JSONL文件路径
        sample_size: 抽样数量（None表示全部加载）
        logger: 日志记录器

    Returns:
        包含所有数据的DataFrame
    """
    if logger:
        logger.info(f"开始加载JSONL文件: {jsonl_path}")

    if not jsonl_path.exists():
        raise FileNotFoundError(f"JSONL文件不存在: {jsonl_path}")

    # 统计总行数
    total_lines = 0
    with open(jsonl_path, 'r') as f:
        for _ in f:
            total_lines += 1

    if logger:
        logger.info(f"文件总行数: {total_lines:,}")

    # 确定实际加载数量
    load_size = min(sample_size, total_lines) if sample_size else total_lines

    # 加载数据
    data_list = []
    with open(jsonl_path, 'r') as f:
        for i, line in enumerate(tqdm(f, total=load_size, desc="加载数据")):
            if sample_size and i >= sample_size:
                break

            try:
                record = json.loads(line.strip())
                data_list.append(record)
            except json.JSONDecodeError as e:
                if logger:
                    logger.warning(f"第 {i+1} 行JSON解析失败: {e}")
                continue

    if logger:
        logger.info(f"成功加载 {len(data_list):,} 条记录")

    return pd.DataFrame(data_list)


# =================================================================
# 特征提取
# =================================================================
def extract_features_from_input(df: pd.DataFrame, logger: Optional[logging.Logger] = None) -> pd.DataFrame:
    """
    从input字段提取特征向量

    Args:
        df: 包含input字段的DataFrame
        logger: 日志记录器

    Returns:
        特征DataFrame（每列一个特征）
    """
    if logger:
        logger.info("开始提取特征向量...")

    feature_matrix = []
    metadata_list = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="提取特征"):
        input_str = row['input']

        # 解析input字符串（格式：timestamp, coin_id, feature1:value1, feature2:value2, ...）
        parts = input_str.split(', ')

        # 提取元数据
        timestamp = parts[0]
        coin_id = int(parts[1])

        # 提取特征值
        features = []
        for part in parts[2:]:
            if ':' in part:
                _, value = part.split(':', 1)
                features.append(float(value))

        feature_matrix.append(features)
        metadata_list.append({'timestamp': timestamp, 'coin_id': coin_id})

    # 构建DataFrame
    feature_df = pd.DataFrame(
        feature_matrix,
        columns=[f'feature_{i}' for i in range(len(feature_matrix[0]))]
    )

    # 添加元数据
    for key in metadata_list[0].keys():
        feature_df[key] = [m[key] for m in metadata_list]

    if logger:
        logger.info(f"提取完成，特征维度: {len(feature_matrix[0])}")

    return feature_df


# =================================================================
# 数据质量检查
# =================================================================
def check_feature_dimensions(
    feature_df: pd.DataFrame,
    expected_dim: int = 590,
    logger: Optional[logging.Logger] = None
) -> Dict:
    """检查特征维度"""
    feature_cols = [col for col in feature_df.columns if col.startswith('feature_')]
    actual_dim = len(feature_cols)

    result = {
        'expected': expected_dim,
        'actual': actual_dim,
        'passed': actual_dim == expected_dim
    }

    if logger:
        if result['passed']:
            logger.info(f"✓ 特征维度检查通过: {actual_dim}")
        else:
            logger.error(f"✗ 特征维度检查失败: 期望 {expected_dim}, 实际 {actual_dim}")

    return result


def check_nan_ratio(
    feature_df: pd.DataFrame,
    max_ratio: float = 0.01,
    logger: Optional[logging.Logger] = None
) -> Dict:
    """检查NaN比例"""
    feature_cols = [col for col in feature_df.columns if col.startswith('feature_')]
    feature_data = feature_df[feature_cols]

    total_values = feature_data.size
    nan_values = feature_data.isna().sum().sum()
    nan_ratio = nan_values / total_values

    # 每列NaN统计
    nan_per_column = feature_data.isna().sum()
    top_nan_columns = nan_per_column.nlargest(10)

    result = {
        'total_values': total_values,
        'nan_values': int(nan_values),
        'nan_ratio': float(nan_ratio),
        'max_allowed_ratio': max_ratio,
        'passed': nan_ratio <= max_ratio,
        'top_nan_columns': {
            col: int(count) for col, count in top_nan_columns.items()
        }
    }

    if logger:
        if result['passed']:
            logger.info(f"✓ NaN比例检查通过: {nan_ratio:.4%} (阈值: {max_ratio:.2%})")
        else:
            logger.warning(f"✗ NaN比例检查失败: {nan_ratio:.4%} > {max_ratio:.2%}")

    return result


def check_label_distribution(
    df: pd.DataFrame,
    logger: Optional[logging.Logger] = None
) -> Dict:
    """检查标签分布"""
    direction_counts = df['target_direction'].value_counts().to_dict()

    # 标签映射
    label_map = {1: 'UP', 0: 'NEUTRAL', -1: 'DOWN'}
    distribution = {
        label_map.get(k, str(k)): int(v)
        for k, v in direction_counts.items()
    }

    total = sum(distribution.values())
    distribution_pct = {
        k: v / total for k, v in distribution.items()
    }

    result = {
        'distribution': distribution,
        'distribution_pct': distribution_pct,
        'total': total,
        'balance_score': min(distribution_pct.values()) / max(distribution_pct.values())
    }

    if logger:
        logger.info(f"标签分布: {distribution}")
        logger.info(f"平衡度: {result['balance_score']:.4f}")

    return result


def check_feature_range(
    feature_df: pd.DataFrame,
    expected_range: Tuple[float, float] = (0.0, 1.0),
    logger: Optional[logging.Logger] = None
) -> Dict:
    """检查特征值范围"""
    feature_cols = [col for col in feature_df.columns if col.startswith('feature_')]
    feature_data = feature_df[feature_cols]

    min_val = feature_data.min().min()
    max_val = feature_data.max().max()

    in_range = (min_val >= expected_range[0] and max_val <= expected_range[1])

    # 找出范围外的特征
    out_of_range_features = []
    for col in feature_cols:
        col_min = feature_data[col].min()
        col_max = feature_data[col].max()
        if col_min < expected_range[0] or col_max > expected_range[1]:
            out_of_range_features.append({
                'feature': col,
                'min': float(col_min),
                'max': float(col_max)
            })

    result = {
        'expected_range': expected_range,
        'actual_min': float(min_val),
        'actual_max': float(max_val),
        'passed': in_range,
        'out_of_range_count': len(out_of_range_features),
        'out_of_range_features': out_of_range_features[:10]  # 只保留前10个
    }

    if logger:
        if result['passed']:
            logger.info(f"✓ 特征范围检查通过: [{min_val:.4f}, {max_val:.4f}]")
        else:
            logger.warning(f"✗ 特征范围检查失败: [{min_val:.4f}, {max_val:.4f}] 不在 {expected_range}")

    return result


# =================================================================
# 相关性分析
# =================================================================
def analyze_correlation(
    feature_df: pd.DataFrame,
    threshold: float = 0.95,
    logger: Optional[logging.Logger] = None
) -> Dict:
    """分析特征相关性"""
    if logger:
        logger.info("开始计算特征相关性矩阵...")

    feature_cols = [col for col in feature_df.columns if col.startswith('feature_')]
    feature_data = feature_df[feature_cols]

    # 计算相关性矩阵
    corr_matrix = feature_data.corr()

    # 找出高相关性特征对
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            corr_value = abs(corr_matrix.iloc[i, j])
            if corr_value >= threshold:
                high_corr_pairs.append({
                    'feature_1': corr_matrix.columns[i],
                    'feature_2': corr_matrix.columns[j],
                    'correlation': float(corr_value)
                })

    # 按相关性排序
    high_corr_pairs.sort(key=lambda x: x['correlation'], reverse=True)

    result = {
        'threshold': threshold,
        'high_corr_count': len(high_corr_pairs),
        'high_corr_pairs': high_corr_pairs[:20],  # 只保留前20对
        'avg_correlation': float(corr_matrix.abs().mean().mean()),
        'max_correlation': float(corr_matrix.abs().max().max())
    }

    if logger:
        logger.info(f"发现 {len(high_corr_pairs)} 对高相关性特征 (阈值: {threshold})")

    return result


# =================================================================
# 报告生成
# =================================================================
def generate_markdown_report(
    validation_results: Dict,
    output_path: Path,
    logger: Optional[logging.Logger] = None
) -> None:
    """生成Markdown格式验证报告"""
    if logger:
        logger.info(f"生成验证报告: {output_path}")

    report_lines = [
        "# Freqtrade因子数据验证报告",
        "",
        f"**生成时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "---",
        "",
        "## 1. 数据概览",
        "",
        f"- **JSONL文件:** `{validation_results['jsonl_path']}`",
        f"- **总样本数:** {validation_results['total_samples']:,}",
        f"- **抽样数量:** {validation_results['sample_size']:,}",
        "",
        "---",
        "",
        "## 2. 特征维度检查",
        ""
    ]

    # 特征维度
    dim_check = validation_results['dimension_check']
    status = "✅ 通过" if dim_check['passed'] else "❌ 失败"
    report_lines.extend([
        f"**状态:** {status}",
        "",
        f"- 期望维度: {dim_check['expected']}",
        f"- 实际维度: {dim_check['actual']}",
        ""
    ])

    # NaN检查
    report_lines.extend([
        "---",
        "",
        "## 3. NaN值检查",
        ""
    ])

    nan_check = validation_results['nan_check']
    status = "✅ 通过" if nan_check['passed'] else "⚠️ 警告"
    report_lines.extend([
        f"**状态:** {status}",
        "",
        f"- 总值数量: {nan_check['total_values']:,}",
        f"- NaN数量: {nan_check['nan_values']:,}",
        f"- NaN比例: {nan_check['nan_ratio']:.4%}",
        f"- 允许阈值: {nan_check['max_allowed_ratio']:.2%}",
        "",
        "### 3.1 NaN最多的10个特征",
        "",
        "| 特征 | NaN数量 |",
        "|------|---------|"
    ])

    for col, count in nan_check['top_nan_columns'].items():
        report_lines.append(f"| {col} | {count} |")

    report_lines.append("")

    # 标签分布
    report_lines.extend([
        "---",
        "",
        "## 4. 标签分布",
        ""
    ])

    label_dist = validation_results['label_distribution']
    report_lines.extend([
        f"- **总样本数:** {label_dist['total']:,}",
        f"- **平衡度评分:** {label_dist['balance_score']:.4f}",
        "",
        "| 标签 | 数量 | 占比 |",
        "|------|------|------|"
    ])

    for label in ['UP', 'NEUTRAL', 'DOWN']:
        count = label_dist['distribution'].get(label, 0)
        pct = label_dist['distribution_pct'].get(label, 0)
        report_lines.append(f"| {label} | {count:,} | {pct:.2%} |")

    report_lines.append("")

    # 特征范围
    report_lines.extend([
        "---",
        "",
        "## 5. 特征值范围检查",
        ""
    ])

    range_check = validation_results['range_check']
    status = "✅ 通过" if range_check['passed'] else "⚠️ 警告"
    report_lines.extend([
        f"**状态:** {status}",
        "",
        f"- 期望范围: {range_check['expected_range']}",
        f"- 实际范围: [{range_check['actual_min']:.4f}, {range_check['actual_max']:.4f}]",
        f"- 超出范围特征数: {range_check['out_of_range_count']}",
        ""
    ])

    if range_check['out_of_range_features']:
        report_lines.extend([
            "### 5.1 超出范围的特征（前10个）",
            "",
            "| 特征 | 最小值 | 最大值 |",
            "|------|--------|--------|"
        ])

        for feat_info in range_check['out_of_range_features']:
            report_lines.append(
                f"| {feat_info['feature']} | {feat_info['min']:.4f} | {feat_info['max']:.4f} |"
            )

        report_lines.append("")

    # 相关性分析
    report_lines.extend([
        "---",
        "",
        "## 6. 特征相关性分析",
        ""
    ])

    corr_analysis = validation_results['correlation_analysis']
    report_lines.extend([
        f"- **相关性阈值:** {corr_analysis['threshold']}",
        f"- **高相关性特征对数量:** {corr_analysis['high_corr_count']}",
        f"- **平均相关性:** {corr_analysis['avg_correlation']:.4f}",
        f"- **最大相关性:** {corr_analysis['max_correlation']:.4f}",
        ""
    ])

    if corr_analysis['high_corr_pairs']:
        report_lines.extend([
            "### 6.1 高相关性特征对（前20对）",
            "",
            "| 特征1 | 特征2 | 相关系数 |",
            "|-------|-------|----------|"
        ])

        for pair in corr_analysis['high_corr_pairs']:
            report_lines.append(
                f"| {pair['feature_1']} | {pair['feature_2']} | {pair['correlation']:.4f} |"
            )

        report_lines.append("")

    # 总结
    report_lines.extend([
        "---",
        "",
        "## 7. 验证总结",
        ""
    ])

    all_checks = [
        ("特征维度", dim_check['passed']),
        ("NaN比例", nan_check['passed']),
        ("特征范围", range_check['passed'])
    ]

    passed_count = sum(1 for _, passed in all_checks if passed)
    total_count = len(all_checks)

    report_lines.extend([
        f"**总体状态:** {passed_count}/{total_count} 项检查通过",
        "",
        "| 检查项 | 状态 |",
        "|--------|------|"
    ])

    for name, passed in all_checks:
        status = "✅ 通过" if passed else "❌ 失败"
        report_lines.append(f"| {name} | {status} |")

    report_lines.extend([
        "",
        "---",
        "",
        f"*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"
    ])

    # 写入文件
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))

    if logger:
        logger.info(f"报告已保存至: {output_path}")


# =================================================================
# 主函数
# =================================================================
def main():
    """主验证流程"""
    parser = argparse.ArgumentParser(
        description="Freqtrade因子数据验证工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 验证完整数据集
  python validate_freqtrade_factors.py --jsonl-path data/jsonl/freqtrade_training.jsonl

  # 抽样验证1000条
  python validate_freqtrade_factors.py --jsonl-path data/jsonl/freqtrade_training.jsonl --sample-size 1000

  # 指定输出报告路径
  python validate_freqtrade_factors.py --jsonl-path data/jsonl/freqtrade_training.jsonl --output-report reports/validation.md
        """
    )

    parser.add_argument(
        '--jsonl-path',
        type=str,
        required=True,
        help='JSONL文件路径'
    )

    parser.add_argument(
        '--output-report',
        type=str,
        default='reports/validation_report.md',
        help='验证报告输出路径（默认: reports/validation_report.md）'
    )

    parser.add_argument(
        '--sample-size',
        type=int,
        default=None,
        help='抽样验证数量（默认: 全部）'
    )

    parser.add_argument(
        '--expected-dim',
        type=int,
        default=590,
        help='期望特征维度（默认: 590）'
    )

    parser.add_argument(
        '--max-nan-ratio',
        type=float,
        default=0.01,
        help='最大NaN比例阈值（默认: 0.01）'
    )

    parser.add_argument(
        '--corr-threshold',
        type=float,
        default=0.95,
        help='高相关性阈值（默认: 0.95）'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='显示详细日志'
    )

    args = parser.parse_args()

    # 设置日志
    logger = setup_logging(args.verbose)

    logger.info("=" * 60)
    logger.info("Freqtrade因子数据验证工具")
    logger.info("=" * 60)

    try:
        # 转换路径
        jsonl_path = Path(args.jsonl_path)
        output_report = Path(args.output_report)

        # 1. 加载数据
        logger.info("\n步骤 1/6: 加载JSONL数据")
        df = load_jsonl_data(jsonl_path, args.sample_size, logger)

        # 2. 提取特征
        logger.info("\n步骤 2/6: 提取特征向量")
        feature_df = extract_features_from_input(df, logger)

        # 3. 特征维度检查
        logger.info("\n步骤 3/6: 检查特征维度")
        dim_check = check_feature_dimensions(feature_df, args.expected_dim, logger)

        # 4. NaN检查
        logger.info("\n步骤 4/6: 检查NaN比例")
        nan_check = check_nan_ratio(feature_df, args.max_nan_ratio, logger)

        # 5. 标签分布检查
        logger.info("\n步骤 5/6: 检查标签分布")
        label_dist = check_label_distribution(df, logger)

        # 6. 特征范围检查
        logger.info("\n步骤 6/6: 检查特征值范围")
        range_check = check_feature_range(feature_df, (0.0, 1.0), logger)

        # 7. 相关性分析
        logger.info("\n额外分析: 特征相关性分析")
        corr_analysis = analyze_correlation(feature_df, args.corr_threshold, logger)

        # 汇总结果
        validation_results = {
            'jsonl_path': str(jsonl_path),
            'total_samples': len(df),
            'sample_size': args.sample_size or len(df),
            'dimension_check': dim_check,
            'nan_check': nan_check,
            'label_distribution': label_dist,
            'range_check': range_check,
            'correlation_analysis': corr_analysis
        }

        # 生成报告
        logger.info("\n生成验证报告...")
        generate_markdown_report(validation_results, output_report, logger)

        # 打印总结
        logger.info("\n" + "=" * 60)
        logger.info("验证完成！")
        logger.info("=" * 60)
        logger.info(f"✓ 特征维度: {dim_check['actual']}/{dim_check['expected']}")
        logger.info(f"✓ NaN比例: {nan_check['nan_ratio']:.4%}")
        logger.info(f"✓ 标签分布: UP={label_dist['distribution'].get('UP', 0):,}, "
                   f"NEUTRAL={label_dist['distribution'].get('NEUTRAL', 0):,}, "
                   f"DOWN={label_dist['distribution'].get('DOWN', 0):,}")
        logger.info(f"✓ 高相关性特征对: {corr_analysis['high_corr_count']}")
        logger.info(f"✓ 验证报告: {output_report}")
        logger.info("=" * 60)

        # 返回状态码
        if dim_check['passed'] and nan_check['passed'] and range_check['passed']:
            sys.exit(0)
        else:
            logger.warning("存在验证失败项，请检查报告详情")
            sys.exit(1)

    except Exception as e:
        logger.error(f"验证过程出错: {e}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
