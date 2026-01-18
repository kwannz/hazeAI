"""
数据质量验证工具模块

作用：
    提供数据质量检查、清洗和验证功能，用于确保训练数据的高质量标准。

核心功能：
    1. validate_dataframe_quality() - 多层级NaN质量检查
    2. handle_inf_values() - 智能Inf值处理（根据指标类型选择策略）
    3. validate_label_distribution() - 标签分布验证和不平衡检测
    4. comprehensive_quality_report() - 综合质量报告生成

输入输出：
    输入：pandas DataFrame，包含特征和标签列
    输出：质量报告字典 + 清洗后的DataFrame

使用示例：
    >>> from haze.utils.data_quality import (
    ...     validate_dataframe_quality,
    ...     handle_inf_values,
    ...     validate_label_distribution,
    ...     comprehensive_quality_report
    ... )
    >>> quality_report = validate_dataframe_quality(df)
    >>> df_cleaned = handle_inf_values(df, config)
    >>> label_report = validate_label_distribution(df)
    >>> full_report = comprehensive_quality_report(df, config)
"""

import logging
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

logger = logging.getLogger(__name__)
console = Console()


def validate_dataframe_quality(
    df: pd.DataFrame,
    overall_nan_threshold: float = 0.05,
    per_column_nan_threshold: float = 0.10,
    max_consecutive_nan: int = 20,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    多层级数据质量检查

    参数:
        df: 待验证的DataFrame
        overall_nan_threshold: 整体NaN率阈值（默认5%）
        per_column_nan_threshold: 单列NaN率阈值（默认10%）
        max_consecutive_nan: 最大连续NaN数（默认20）
        verbose: 是否打印详细报告

    返回:
        质量报告字典，包含：
        - overall_nan_ratio: 整体NaN率
        - pass_overall: 是否通过整体检查
        - problematic_columns: 问题列字典（列名 -> NaN率）
        - max_consecutive_nan: 每列最大连续NaN数
        - pass_quality: 是否通过所有质量检查
        - recommendation: 建议
    """

    # 1. 整体NaN率检查
    total_cells = df.shape[0] * df.shape[1]
    total_nans = df.isna().sum().sum()
    overall_nan_ratio = total_nans / total_cells if total_cells > 0 else 0.0

    pass_overall = overall_nan_ratio < overall_nan_threshold

    # 2. 单列NaN率检查
    per_column_nan = df.isna().sum() / len(df)
    problematic_columns = per_column_nan[per_column_nan > per_column_nan_threshold].to_dict()

    # 3. 连续NaN检测
    consecutive_nan_dict = {}
    for col in df.columns:
        if df[col].isna().any():
            # 使用cumsum()技巧检测连续NaN
            consecutive = (
                df[col].isna()
                .astype(int)
                .groupby(df[col].notna().cumsum())
                .sum()
                .max()
            )
            if consecutive > max_consecutive_nan:
                consecutive_nan_dict[col] = int(consecutive)

    # 综合判断
    pass_quality = (
        pass_overall
        and len(problematic_columns) == 0
        and len(consecutive_nan_dict) == 0
    )

    # 生成建议
    recommendation = []
    if not pass_overall:
        recommendation.append(
            f"❌ 整体NaN率过高：{overall_nan_ratio*100:.2f}% > {overall_nan_threshold*100:.1f}%，"
            f"建议增加数据下载时间范围或检查指标计算逻辑"
        )

    if problematic_columns:
        col_names = ', '.join(list(problematic_columns.keys())[:5])
        recommendation.append(
            f"⚠️  {len(problematic_columns)}个列NaN率超标（前5个：{col_names}），"
            f"建议检查这些指标的计算逻辑或增加warm-up期"
        )

    if consecutive_nan_dict:
        col_names = ', '.join(list(consecutive_nan_dict.keys())[:3])
        recommendation.append(
            f"⚠️  {len(consecutive_nan_dict)}个列存在长连续NaN（前3个：{col_names}），"
            f"可能是数据缺失或计算失败"
        )

    if pass_quality:
        recommendation.append("✅ 数据质量优秀，通过所有NaN检查")

    quality_report = {
        'overall_nan_ratio': overall_nan_ratio,
        'pass_overall': pass_overall,
        'problematic_columns': problematic_columns,
        'max_consecutive_nan': consecutive_nan_dict,
        'pass_quality': pass_quality,
        'recommendation': recommendation,
    }

    # 打印详细报告
    if verbose:
        _print_quality_report(quality_report, df.shape)

    return quality_report


def handle_inf_values(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    智能Inf值处理（根据指标类型选择替换策略）

    参数:
        df: 待处理的DataFrame
        config: 配置字典（可选），可指定特定列的处理策略
        verbose: 是否打印处理报告

    返回:
        处理后的DataFrame（副本）

    处理策略：
        - RSI类指标：+Inf→100, -Inf→0
        - MACD类指标：±Inf→±10倍ATR中位数
        - 波动率类指标（ATR/BB）：+Inf→99.9%分位数, -Inf→0.1%分位数
        - 成交量类指标：+Inf→99.9%分位数, -Inf→0
        - 其他指标：±Inf→99.9%/0.1%分位数
    """

    df_clean = df.copy()
    inf_report = {
        'columns_with_inf': [],
        'inf_counts': {},
        'replacement_strategy': {},
    }

    for col in df_clean.columns:
        # 跳过非数值列
        if not pd.api.types.is_numeric_dtype(df_clean[col]):
            continue

        pos_inf_mask = df_clean[col] == np.inf
        neg_inf_mask = df_clean[col] == -np.inf
        inf_count = pos_inf_mask.sum() + neg_inf_mask.sum()

        if inf_count == 0:
            continue

        inf_report['columns_with_inf'].append(col)
        inf_report['inf_counts'][col] = int(inf_count)

        col_lower = col.lower()

        # 策略1：RSI类指标
        if 'rsi' in col_lower or 'mfi' in col_lower:
            df_clean.loc[pos_inf_mask, col] = 100.0
            df_clean.loc[neg_inf_mask, col] = 0.0
            inf_report['replacement_strategy'][col] = 'RSI策略：+Inf→100, -Inf→0'

        # 策略2：MACD类指标（需要ATR参考）
        elif 'macd' in col_lower or 'histogram' in col_lower:
            # 尝试获取ATR列用于边界计算
            atr_col = None
            for potential_atr in df_clean.columns:
                if 'atr' in potential_atr.lower() and 'natr' not in potential_atr.lower():
                    atr_col = potential_atr
                    break

            if atr_col is not None and not df_clean[atr_col].isna().all():
                bound = df_clean[atr_col].median() * 10
                df_clean.loc[pos_inf_mask, col] = bound
                df_clean.loc[neg_inf_mask, col] = -bound
                inf_report['replacement_strategy'][col] = f'MACD策略：±Inf→±{bound:.2f} (10倍ATR中位数)'
            else:
                # 回退到分位数策略
                upper = df_clean[col].quantile(0.999)
                lower = df_clean[col].quantile(0.001)
                df_clean.loc[pos_inf_mask, col] = upper
                df_clean.loc[neg_inf_mask, col] = lower
                inf_report['replacement_strategy'][col] = f'分位数策略：+Inf→{upper:.2f}, -Inf→{lower:.2f}'

        # 策略3：波动率类指标（ATR/BB/STDDEV）
        elif any(x in col_lower for x in ['atr', 'bb', 'stddev', 'natr', 'trange']):
            upper = df_clean[col].quantile(0.999)
            # 波动率不应为负数
            df_clean.loc[pos_inf_mask, col] = upper
            df_clean.loc[neg_inf_mask, col] = max(df_clean[col].quantile(0.001), 0)
            inf_report['replacement_strategy'][col] = f'波动率策略：+Inf→{upper:.2f}, -Inf→0'

        # 策略4：成交量类指标
        elif any(x in col_lower for x in ['volume', 'obv', 'ad', 'cmf', 'vwap']):
            upper = df_clean[col].quantile(0.999)
            df_clean.loc[pos_inf_mask, col] = upper
            df_clean.loc[neg_inf_mask, col] = 0.0
            inf_report['replacement_strategy'][col] = f'成交量策略：+Inf→{upper:.2f}, -Inf→0'

        # 策略5：通用策略（99.9%/0.1%分位数）
        else:
            upper = df_clean[col].quantile(0.999)
            lower = df_clean[col].quantile(0.001)
            df_clean.loc[pos_inf_mask, col] = upper
            df_clean.loc[neg_inf_mask, col] = lower
            inf_report['replacement_strategy'][col] = f'通用策略：+Inf→{upper:.2f}, -Inf→{lower:.2f}'

    # 打印处理报告
    if verbose and inf_report['columns_with_inf']:
        _print_inf_report(inf_report)
    elif verbose:
        logger.info("✅ 未检测到Inf值")

    return df_clean


def validate_label_distribution(
    df: pd.DataFrame,
    direction_col: str = 'target_direction',
    return_col: str = 'target_return',
    balance_threshold: float = 0.6,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    验证标签分布（方向分类 + 回报回归）

    参数:
        df: 待验证的DataFrame
        direction_col: 方向标签列名
        return_col: 回报标签列名
        balance_threshold: 不平衡阈值（最大类别占比）
        verbose: 是否打印报告

    返回:
        标签分布报告字典，包含：
        - direction_distribution: 方向分布字典
        - is_balanced: 是否平衡
        - dominant_class: 主导类别
        - return_stats: 回报统计字典
        - warning: 警告信息
    """

    report = {
        'direction_distribution': {},
        'is_balanced': True,
        'dominant_class': None,
        'return_stats': {},
        'warning': [],
    }

    # 1. 方向标签分布检查
    if direction_col in df.columns:
        direction_dist = df[direction_col].value_counts(normalize=True).to_dict()
        report['direction_distribution'] = {
            int(k): float(v) for k, v in direction_dist.items()
        }

        if direction_dist:
            max_ratio = max(direction_dist.values())
            report['is_balanced'] = max_ratio < balance_threshold
            report['dominant_class'] = max(direction_dist, key=direction_dist.get)

            if not report['is_balanced']:
                report['warning'].append(
                    f"⚠️  标签不平衡：{report['dominant_class']}类占比 {max_ratio*100:.1f}% > {balance_threshold*100:.0f}%，"
                    f"建议使用类别权重（class_weight）或重采样（SMOTE/under-sampling）"
                )

    # 2. 回报标签统计检查
    if return_col in df.columns:
        valid_returns = df[return_col].dropna()
        if len(valid_returns) > 0:
            report['return_stats'] = {
                'mean': float(valid_returns.mean()),
                'std': float(valid_returns.std()),
                'min': float(valid_returns.min()),
                'max': float(valid_returns.max()),
                'median': float(valid_returns.median()),
                'q25': float(valid_returns.quantile(0.25)),
                'q75': float(valid_returns.quantile(0.75)),
            }

            # 检查异常值
            q1 = valid_returns.quantile(0.25)
            q3 = valid_returns.quantile(0.75)
            iqr = q3 - q1
            outliers = valid_returns[
                (valid_returns < q1 - 3*iqr) | (valid_returns > q3 + 3*iqr)
            ]

            if len(outliers) > 0:
                outlier_ratio = len(outliers) / len(valid_returns)
                if outlier_ratio > 0.05:
                    report['warning'].append(
                        f"⚠️  回报标签存在{len(outliers)}个异常值（{outlier_ratio*100:.1f}%），"
                        f"范围：[{outliers.min():.4f}, {outliers.max():.4f}]，"
                        f"建议检查是否为数据错误或使用Winsorization"
                    )

    if not report['warning']:
        report['warning'].append("✅ 标签分布良好，无明显问题")

    # 打印报告
    if verbose:
        _print_label_report(report)

    return report


def comprehensive_quality_report(
    df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    生成综合数据质量报告

    参数:
        df: 待评估的DataFrame
        config: 配置字典（可选）

    返回:
        综合报告字典，包含：
        - nan_quality: NaN质量报告
        - inf_quality: Inf检测报告
        - label_quality: 标签分布报告
        - overall_pass: 是否通过所有检查
        - critical_issues: 严重问题列表
    """

    config = config or {}

    # 1. NaN质量检查
    nan_threshold = config.get('nan_threshold', 0.05)
    nan_report = validate_dataframe_quality(
        df,
        overall_nan_threshold=nan_threshold,
        verbose=False
    )

    # 2. Inf检测
    inf_count = 0
    for col in df.select_dtypes(include=[np.number]).columns:
        inf_count += (df[col] == np.inf).sum() + (df[col] == -np.inf).sum()

    inf_report = {
        'has_inf': inf_count > 0,
        'total_inf_count': int(inf_count),
    }

    # 3. 标签分布检查
    label_report = validate_label_distribution(df, verbose=False)

    # 4. 综合判断
    critical_issues = []

    if not nan_report['pass_quality']:
        critical_issues.append("NaN质量不达标")

    if inf_report['has_inf']:
        critical_issues.append(f"存在{inf_count}个Inf值")

    if not label_report['is_balanced']:
        critical_issues.append("标签分布不平衡")

    overall_pass = len(critical_issues) == 0

    comprehensive_report = {
        'nan_quality': nan_report,
        'inf_quality': inf_report,
        'label_quality': label_report,
        'overall_pass': overall_pass,
        'critical_issues': critical_issues,
        'data_shape': df.shape,
        'memory_usage_mb': float(df.memory_usage(deep=True).sum() / 1024 / 1024),
    }

    # 打印综合报告
    _print_comprehensive_report(comprehensive_report)

    return comprehensive_report


# ========== 内部辅助函数：报告打印 ==========

def _print_quality_report(report: Dict[str, Any], shape: tuple):
    """打印NaN质量报告"""

    table = Table(title="📊 数据质量报告 - NaN检查", show_header=True, header_style="bold cyan")
    table.add_column("检查项", style="cyan", width=30)
    table.add_column("结果", style="white", width=50)

    # 整体NaN率
    pass_icon = "✅" if report['pass_overall'] else "❌"
    table.add_row(
        "整体NaN率",
        f"{pass_icon} {report['overall_nan_ratio']*100:.2f}% (阈值: 5%)"
    )

    # 问题列
    if report['problematic_columns']:
        prob_cols = ', '.join([
            f"{k}({v*100:.1f}%)"
            for k, v in list(report['problematic_columns'].items())[:5]
        ])
        table.add_row("问题列（前5个）", f"⚠️  {prob_cols}")
    else:
        table.add_row("问题列", "✅ 无")

    # 连续NaN
    if report['max_consecutive_nan']:
        consec = ', '.join([
            f"{k}({v}根K线)"
            for k, v in list(report['max_consecutive_nan'].items())[:3]
        ])
        table.add_row("长连续NaN（前3个）", f"⚠️  {consec}")
    else:
        table.add_row("长连续NaN", "✅ 无")

    # 数据形状
    table.add_row("数据形状", f"{shape[0]} 行 × {shape[1]} 列")

    console.print(table)

    # 打印建议
    for rec in report['recommendation']:
        if "✅" in rec:
            logger.info(rec)
        else:
            logger.warning(rec)


def _print_inf_report(report: Dict[str, Any]):
    """打印Inf处理报告"""

    table = Table(title="♾️  Inf值处理报告", show_header=True, header_style="bold yellow")
    table.add_column("列名", style="cyan", width=30)
    table.add_column("Inf数量", style="white", width=10)
    table.add_column("处理策略", style="green", width=50)

    for col in report['columns_with_inf'][:10]:  # 只显示前10个
        table.add_row(
            col,
            str(report['inf_counts'][col]),
            report['replacement_strategy'][col]
        )

    if len(report['columns_with_inf']) > 10:
        table.add_row("...", "...", f"（还有{len(report['columns_with_inf'])-10}个列）")

    console.print(table)
    logger.info(f"✅ 已处理{len(report['columns_with_inf'])}个列的Inf值")


def _print_label_report(report: Dict[str, Any]):
    """打印标签分布报告"""

    # 方向分布表格
    if report['direction_distribution']:
        dir_table = Table(title="🎯 标签分布报告 - 方向分类", show_header=True, header_style="bold magenta")
        dir_table.add_column("类别", style="cyan", width=15)
        dir_table.add_column("占比", style="white", width=20)
        dir_table.add_column("状态", style="green", width=15)

        class_names = {1: "多头", 0: "中性", -1: "空头"}
        for cls, ratio in sorted(report['direction_distribution'].items()):
            status = "⚠️  主导" if cls == report['dominant_class'] and not report['is_balanced'] else "✅"
            dir_table.add_row(
                class_names.get(cls, str(cls)),
                f"{ratio*100:.1f}%",
                status
            )

        console.print(dir_table)

    # 回报统计表格
    if report['return_stats']:
        ret_table = Table(title="📈 标签分布报告 - 回报回归", show_header=True, header_style="bold blue")
        ret_table.add_column("统计量", style="cyan", width=15)
        ret_table.add_column("值", style="white", width=20)

        stats = report['return_stats']
        ret_table.add_row("均值", f"{stats['mean']:.4f}")
        ret_table.add_row("标准差", f"{stats['std']:.4f}")
        ret_table.add_row("中位数", f"{stats['median']:.4f}")
        ret_table.add_row("最小值", f"{stats['min']:.4f}")
        ret_table.add_row("最大值", f"{stats['max']:.4f}")
        ret_table.add_row("25%分位数", f"{stats['q25']:.4f}")
        ret_table.add_row("75%分位数", f"{stats['q75']:.4f}")

        console.print(ret_table)

    # 打印警告
    for warn in report['warning']:
        if "✅" in warn:
            logger.info(warn)
        else:
            logger.warning(warn)


def _print_comprehensive_report(report: Dict[str, Any]):
    """打印综合质量报告"""

    overall_icon = "✅ 通过" if report['overall_pass'] else "❌ 未通过"
    title = f"🔍 综合数据质量报告 - {overall_icon}"

    panel_content = f"""
[bold]数据形状:[/bold] {report['data_shape'][0]:,} 行 × {report['data_shape'][1]:,} 列
[bold]内存占用:[/bold] {report['memory_usage_mb']:.2f} MB

[bold cyan]NaN质量检查:[/bold cyan]
  • 整体NaN率: {report['nan_quality']['overall_nan_ratio']*100:.2f}%
  • 问题列数量: {len(report['nan_quality']['problematic_columns'])}
  • 通过状态: {'✅ 通过' if report['nan_quality']['pass_quality'] else '❌ 未通过'}

[bold yellow]Inf值检查:[/bold yellow]
  • Inf值总数: {report['inf_quality']['total_inf_count']}
  • 存在Inf: {'⚠️  是' if report['inf_quality']['has_inf'] else '✅ 否'}

[bold magenta]标签分布检查:[/bold magenta]
  • 分布平衡: {'✅ 平衡' if report['label_quality']['is_balanced'] else '⚠️  不平衡'}
  • 主导类别: {report['label_quality'].get('dominant_class', 'N/A')}
  • 回报均值: {report['label_quality']['return_stats'].get('mean', 0):.4f}

[bold red]严重问题:[/bold red]
"""

    if report['critical_issues']:
        for issue in report['critical_issues']:
            panel_content += f"  ❌ {issue}\n"
    else:
        panel_content += "  ✅ 无严重问题\n"

    panel = Panel(
        panel_content,
        title=title,
        border_style="bold green" if report['overall_pass'] else "bold red"
    )

    console.print(panel)
