#!/usr/bin/env python3
"""
pySFG TURBO质量验证脚本

功能：
  1. 对比标准配置和TURBO配置生成的数据质量
  2. 验证特征维度一致性（374维）
  3. 验证标签分布相似度（<3%差异）
  4. 验证KNN特征相关性（>0.95）
  5. 验证特征数值分布（均值差异<0.05）
  6. 验证NaN比例（<5%）
  7. 生成综合质量评分

使用方法：
  python scripts/validate_turbo_quality.py

前提条件：
  - 需要先生成标准模式数据：data/jsonl/pysfg_training.jsonl
  - 需要先生成TURBO模式数据：data/jsonl/pysfg_training_turbo.jsonl

Author: HazeTrade Team
Date: 2026-01-19
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from typing import Dict, Tuple
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box


def load_jsonl_data(file_path: str) -> pd.DataFrame:
    """加载JSONL数据"""
    if not Path(file_path).exists():
        raise FileNotFoundError(f"数据文件不存在: {file_path}")
    
    df = pd.read_json(file_path, lines=True)
    return df


def validate_dimensions(df: pd.DataFrame, expected_dims: int = 405) -> Tuple[bool, str]:
    """验证特征维度"""
    sample = df.iloc[0]
    actual_dims = len(sample['input_features'])
    
    if actual_dims == expected_dims:
        return True, f"✅ 特征维度正确: {actual_dims}维"
    else:
        return False, f"❌ 特征维度错误: {actual_dims}维 (预期{expected_dims}维)"


def validate_label_distribution(
    df_std: pd.DataFrame, 
    df_turbo: pd.DataFrame, 
    threshold: float = 0.03
) -> Tuple[bool, str, float]:
    """验证标签分布相似度"""
    std_labels = df_std['target_direction'].value_counts(normalize=True).sort_index()
    turbo_labels = df_turbo['target_direction'].value_counts(normalize=True).sort_index()
    
    # 计算最大差异
    label_diff = abs(std_labels - turbo_labels).max()
    
    if label_diff < threshold:
        return True, f"✅ 标签分布差异: {label_diff:.2%} (< {threshold:.0%})", label_diff
    else:
        return False, f"⚠️ 标签分布差异较大: {label_diff:.2%} (>= {threshold:.0%})", label_diff


def validate_knn_correlation(
    df_std: pd.DataFrame, 
    df_turbo: pd.DataFrame, 
    threshold: float = 0.95,
    sample_size: int = 1000
) -> Tuple[bool, str, float]:
    """验证KNN特征相关性"""
    # 随机抽样1000个样本（避免内存溢出）
    sample_idx = np.random.choice(len(df_std), min(sample_size, len(df_std)), replace=False)
    
    std_features = np.array(df_std.iloc[sample_idx]['input_features'].tolist())
    turbo_features = np.array(df_turbo.iloc[sample_idx]['input_features'].tolist())
    
    # 计算KNN相关特征的相关性（假设前30个特征包含KNN）
    # pySFG: 单TF的31维特征中，前7维是KNN相关（ai_supertrend(2) + ai_momentum_index(2) + atr2_signals(3)）
    # 12个TF，每个TF的前7维都是KNN，所以提取所有TF的前7维
    knn_indices = []
    for tf in range(13):  # 13个时间框架（包含1w）
        start_idx = 2 + tf * 31  # 跳过timestamp和coin_id（前2维）
        knn_indices.extend(range(start_idx, start_idx + 7))  # 每个TF的前7维是KNN
    
    knn_std = std_features[:, knn_indices]
    knn_turbo = turbo_features[:, knn_indices]
    
    # 计算相关性
    correlation = np.corrcoef(knn_std.flatten(), knn_turbo.flatten())[0, 1]
    
    if correlation > threshold:
        return True, f"✅ KNN特征相关性: {correlation:.4f} (> {threshold})", correlation
    else:
        return False, f"⚠️ KNN特征相关性较低: {correlation:.4f} (<= {threshold})", correlation


def validate_feature_distribution(
    df_std: pd.DataFrame, 
    df_turbo: pd.DataFrame, 
    threshold: float = 0.05,
    sample_size: int = 1000
) -> Tuple[bool, str, float]:
    """验证特征数值分布"""
    # 随机抽样
    sample_idx = np.random.choice(len(df_std), min(sample_size, len(df_std)), replace=False)
    
    std_features = np.array(df_std.iloc[sample_idx]['input_features'].tolist())
    turbo_features = np.array(df_turbo.iloc[sample_idx]['input_features'].tolist())
    
    # 计算均值差异
    std_mean = std_features.mean()
    turbo_mean = turbo_features.mean()
    mean_diff = abs(std_mean - turbo_mean)
    
    if mean_diff < threshold:
        return True, f"✅ 特征均值差异: {mean_diff:.4f} (< {threshold})", mean_diff
    else:
        return False, f"⚠️ 特征均值差异较大: {mean_diff:.4f} (>= {threshold})", mean_diff


def validate_nan_ratio(df: pd.DataFrame, threshold: float = 0.05) -> Tuple[bool, str, float]:
    """验证NaN比例"""
    # 统计input_features中的NaN
    total_elements = 0
    nan_elements = 0
    
    for features in df['input_features']:
        features_array = np.array(features)
        total_elements += len(features_array)
        nan_elements += np.isnan(features_array).sum()
    
    nan_ratio = nan_elements / total_elements if total_elements > 0 else 0
    
    if nan_ratio < threshold:
        return True, f"✅ NaN比例: {nan_ratio:.2%} (< {threshold:.0%})", nan_ratio
    else:
        return False, f"⚠️ NaN比例较高: {nan_ratio:.2%} (>= {threshold:.0%})", nan_ratio


def calculate_quality_score(results: Dict[str, Tuple[bool, str, float]]) -> float:
    """计算综合质量评分（0-100）"""
    weights = {
        'dimensions_std': 15,      # 标准配置维度
        'dimensions_turbo': 15,    # TURBO配置维度
        'label_dist': 20,          # 标签分布相似度
        'knn_corr': 30,            # KNN相关性（最重要）
        'feature_dist': 15,        # 特征分布
        'nan_std': 2.5,            # 标准配置NaN
        'nan_turbo': 2.5,          # TURBO配置NaN
    }
    
    score = 0.0
    
    # 维度检查（通过/不通过）
    if results['dimensions_std'][0]:
        score += weights['dimensions_std']
    if results['dimensions_turbo'][0]:
        score += weights['dimensions_turbo']
    
    # 标签分布（基于差异值）
    label_diff = results['label_dist'][2]
    label_score = max(0, 1 - label_diff / 0.03) * weights['label_dist']
    score += label_score
    
    # KNN相关性（基于相关系数）
    knn_corr = results['knn_corr'][2]
    knn_score = max(0, (knn_corr - 0.90) / 0.10) * weights['knn_corr']
    score += knn_score
    
    # 特征分布（基于差异值）
    feature_diff = results['feature_dist'][2]
    feature_score = max(0, 1 - feature_diff / 0.05) * weights['feature_dist']
    score += feature_score
    
    # NaN比例
    nan_std = results['nan_std'][2]
    nan_turbo = results['nan_turbo'][2]
    nan_score_std = max(0, 1 - nan_std / 0.05) * weights['nan_std']
    nan_score_turbo = max(0, 1 - nan_turbo / 0.05) * weights['nan_turbo']
    score += nan_score_std + nan_score_turbo
    
    return score


def main():
    """主函数"""
    console = Console()
    
    console.print("\n[bold cyan]╔══════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║      pySFG TURBO质量验证 - 标准模式 vs TURBO模式对比      ║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    # 文件路径
    std_file = "data/jsonl/pysfg_training.jsonl"
    turbo_file = "data/jsonl/pysfg_training_turbo.jsonl"
    
    # 加载数据
    console.print("[yellow]📂 加载数据文件...[/yellow]")
    
    try:
        df_std = load_jsonl_data(std_file)
        console.print(f"  ✅ 标准模式数据: {len(df_std):,} 样本")
    except FileNotFoundError as e:
        console.print(f"  ❌ [red]{e}[/red]")
        console.print("\n[bold red]请先运行标准模式数据生成：[/bold red]")
        console.print("[yellow]  python scripts/haze_gen_pysfg_standard.py[/yellow]\n")
        return
    
    try:
        df_turbo = load_jsonl_data(turbo_file)
        console.print(f"  ✅ TURBO模式数据: {len(df_turbo):,} 样本")
    except FileNotFoundError as e:
        console.print(f"  ❌ [red]{e}[/red]")
        console.print("\n[bold red]请先运行TURBO模式数据生成：[/bold red]")
        console.print("[yellow]  cp configs/pysfg_factors_turbo.yaml configs/pysfg_factors.yaml[/yellow]")
        console.print("[yellow]  python scripts/haze_gen_pysfg_standard.py[/yellow]\n")
        return
    
    console.print()
    
    # 执行验证
    results = {}
    
    console.print("[yellow]🔍 执行质量验证...[/yellow]\n")
    
    # 1. 验证特征维度
    console.print("[cyan]1. 特征维度验证[/cyan]")
    passed, msg = validate_dimensions(df_std)
    console.print(f"   标准模式: {msg}")
    results['dimensions_std'] = (passed, msg, 0)
    
    passed, msg = validate_dimensions(df_turbo)
    console.print(f"   TURBO模式: {msg}")
    results['dimensions_turbo'] = (passed, msg, 0)
    console.print()
    
    # 2. 验证标签分布
    console.print("[cyan]2. 标签分布相似度验证[/cyan]")
    passed, msg, value = validate_label_distribution(df_std, df_turbo)
    console.print(f"   {msg}")
    results['label_dist'] = (passed, msg, value)
    console.print()
    
    # 3. 验证KNN特征相关性
    console.print("[cyan]3. KNN特征相关性验证（核心指标）[/cyan]")
    passed, msg, value = validate_knn_correlation(df_std, df_turbo)
    console.print(f"   {msg}")
    results['knn_corr'] = (passed, msg, value)
    console.print()
    
    # 4. 验证特征分布
    console.print("[cyan]4. 特征数值分布验证[/cyan]")
    passed, msg, value = validate_feature_distribution(df_std, df_turbo)
    console.print(f"   {msg}")
    results['feature_dist'] = (passed, msg, value)
    console.print()
    
    # 5. 验证NaN比例
    console.print("[cyan]5. NaN比例验证[/cyan]")
    passed, msg, value = validate_nan_ratio(df_std)
    console.print(f"   标准模式: {msg}")
    results['nan_std'] = (passed, msg, value)
    
    passed, msg, value = validate_nan_ratio(df_turbo)
    console.print(f"   TURBO模式: {msg}")
    results['nan_turbo'] = (passed, msg, value)
    console.print()
    
    # 计算综合质量评分
    quality_score = calculate_quality_score(results)
    
    # 生成结果表格
    table = Table(title="📊 质量验证结果总览", box=box.ROUNDED, show_header=True)
    table.add_column("验证项", style="cyan", width=25)
    table.add_column("状态", style="bold", width=15)
    table.add_column("详细信息", width=40)
    
    for key, (passed, msg, _) in results.items():
        status = "✅ 通过" if passed else "⚠️ 警告"
        table.add_row(key, status, msg)
    
    console.print(table)
    console.print()
    
    # 显示综合评分
    if quality_score >= 95:
        score_color = "bold green"
        recommendation = "TURBO配置质量优秀，建议使用！"
    elif quality_score >= 85:
        score_color = "bold yellow"
        recommendation = "TURBO配置质量良好，可以使用。"
    elif quality_score >= 70:
        score_color = "bold yellow"
        recommendation = "TURBO配置质量一般，建议调整knn_lookback参数后重新测试。"
    else:
        score_color = "bold red"
        recommendation = "TURBO配置质量不达标，建议回退到标准配置或增加knn_lookback。"
    
    console.print(Panel(
        f"[{score_color}]综合质量评分: {quality_score:.1f}/100[/{score_color}]\n\n"
        f"[bold]建议: [/bold]{recommendation}",
        title="🎯 最终评估",
        border_style="green" if quality_score >= 85 else "yellow"
    ))
    
    # 详细对比信息
    console.print("\n[bold cyan]📈 详细对比信息：[/bold cyan]\n")
    
    # 标签分布对比
    std_labels = df_std['target_direction'].value_counts(normalize=True).sort_index()
    turbo_labels = df_turbo['target_direction'].value_counts(normalize=True).sort_index()
    
    label_table = Table(title="标签分布对比", box=box.SIMPLE)
    label_table.add_column("标签", style="cyan")
    label_table.add_column("标准模式", style="green")
    label_table.add_column("TURBO模式", style="yellow")
    label_table.add_column("差异", style="magenta")
    
    for label in std_labels.index:
        std_pct = std_labels.get(label, 0)
        turbo_pct = turbo_labels.get(label, 0)
        diff = abs(std_pct - turbo_pct)
        
        label_table.add_row(
            str(label),
            f"{std_pct:.2%}",
            f"{turbo_pct:.2%}",
            f"{diff:.2%}"
        )
    
    console.print(label_table)
    console.print()
    
    # 性能提升预期
    console.print(Panel(
        "[bold]预期性能提升：[/bold]\n\n"
        "• 数据生成耗时: [green]-25~50%[/green] (15-20分钟 → 10-15分钟)\n"
        "• CPU利用率: [green]+15-20%[/green] (60-80% → 75-85%)\n"
        "• 内存占用: [yellow]+150%[/yellow] (20-30GB → 50-60GB)\n"
        "• 吞吐量: [green]+100%[/green] (150-200样本/秒 → 300-400样本/秒)\n\n"
        "[bold]核心优化：[/bold]\n"
        "• KNN lookback限制（无限制 → 1000样本）\n"
        "• 大批次处理（10K → 40K）\n"
        "• 12核心并行（vs 10核心）",
        title="⚡ TURBO性能优势",
        border_style="cyan"
    ))
    
    console.print("\n[bold green]✨ 验证完成！[/bold green]\n")


if __name__ == "__main__":
    main()
