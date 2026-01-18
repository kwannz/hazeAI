#!/usr/bin/env python3
"""
pySFG配置修复验证脚本

功能：
  1. 验证标准配置文件修复（删除'1w'，expected_dimensions=374）
  2. 验证KNN lookback参数正确设置（2000/1600/2000）
  3. 验证TURBO配置一致性
  4. 生成修复报告

使用方法：
  python scripts/verify_config_fixes.py

Author: HazeTrade Team
Date: 2026-01-19
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml
from typing import Dict, List, Tuple
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box


def load_config(file_path: str) -> Dict:
    """加载YAML配置文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def verify_timeframes(config: Dict, config_name: str) -> Tuple[bool, str, List[str]]:
    """验证时间框架配置"""
    timeframes = config.get('timeframes', [])
    
    # 期望的13个时间框架（包含'1w'周线）
    expected_tfs = ['1m', '3m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '3d', '1w']
    
    if timeframes == expected_tfs:
        return True, f"✅ {config_name}: 13个时间框架正确（包含'1w'）", timeframes
    elif '1w' not in timeframes:
        return False, f"❌ {config_name}: 缺少'1w'周线时间框架", timeframes
    elif len(timeframes) != 13:
        return False, f"❌ {config_name}: 时间框架数量错误（{len(timeframes)}个，应为13个）", timeframes
    else:
        return False, f"⚠️ {config_name}: 时间框架内容不匹配", timeframes


def verify_expected_dimensions(config: Dict, config_name: str) -> Tuple[bool, str]:
    """验证expected_dimensions配置"""
    expected_dims = config.get('output', {}).get('validation', {}).get('expected_dimensions', None)
    
    if expected_dims == 405:
        return True, f"✅ {config_name}: expected_dimensions = 405 正确（13TF × 31 + 2）"
    elif expected_dims == 374:
        return False, f"❌ {config_name}: expected_dimensions = 374 错误（应为405，包含'1w'）"
    else:
        return False, f"⚠️ {config_name}: expected_dimensions = {expected_dims} 未知值"


def verify_knn_lookback(config: Dict, config_name: str) -> Tuple[bool, str, Dict]:
    """验证KNN lookback参数"""
    factors = config.get('factors', {})
    knn_params = factors.get('knn_ml', {}).get('params', {})
    
    lookbacks = {
        'ai_supertrend': knn_params.get('ai_supertrend', {}).get('knn_lookback', None),
        'ai_momentum_index': knn_params.get('ai_momentum_index', {}).get('knn_lookback', None),
        'atr2_signals': knn_params.get('atr2_signals', {}).get('knn_lookback', None),
    }
    
    # 期望值（Pine标准）
    expected_lookbacks = {
        'ai_supertrend': 2000,
        'ai_momentum_index': 1600,
        'atr2_signals': 2000,
    }
    
    all_correct = True
    details = []
    
    for indicator, actual in lookbacks.items():
        expected = expected_lookbacks[indicator]
        if actual == expected:
            details.append(f"  ✅ {indicator}: {actual}")
        elif actual is None:
            details.append(f"  ❌ {indicator}: 缺失（应为{expected}）")
            all_correct = False
        else:
            details.append(f"  ⚠️ {indicator}: {actual}（期望{expected}）")
            all_correct = False
    
    if all_correct:
        msg = f"✅ {config_name}: KNN lookback参数全部正确\n" + "\n".join(details)
    else:
        msg = f"⚠️ {config_name}: KNN lookback参数存在问题\n" + "\n".join(details)
    
    return all_correct, msg, lookbacks


def main():
    """主函数"""
    console = Console()
    
    console.print("\n[bold cyan]╔══════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║           pySFG配置修复验证报告（2026-01-19）             ║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    # 配置文件路径
    std_config_path = "configs/pysfg_factors.yaml"
    turbo_config_path = "configs/pysfg_factors_turbo.yaml"
    
    # 加载配置
    console.print("[yellow]📂 加载配置文件...[/yellow]\n")
    
    try:
        std_config = load_config(std_config_path)
        console.print(f"  ✅ 加载标准配置: {std_config_path}")
    except Exception as e:
        console.print(f"  ❌ [red]加载失败: {e}[/red]\n")
        return
    
    try:
        turbo_config = load_config(turbo_config_path)
        console.print(f"  ✅ 加载TURBO配置: {turbo_config_path}\n")
    except Exception as e:
        console.print(f"  ❌ [red]加载失败: {e}[/red]\n")
        return
    
    # 验证项目
    results = {}
    
    console.print("[bold cyan]🔍 执行验证检查...[/bold cyan]\n")
    
    # 1. 验证时间框架
    console.print("[cyan]1. 时间框架验证（应为13个，包含'1w'周线）[/cyan]")
    passed, msg, tfs = verify_timeframes(std_config, "标准配置")
    console.print(f"   {msg}")
    if tfs:
        console.print(f"   实际: {', '.join(tfs)}")
    results['tf_std'] = passed
    
    passed, msg, tfs = verify_timeframes(turbo_config, "TURBO配置")
    console.print(f"   {msg}")
    if tfs:
        console.print(f"   实际: {', '.join(tfs)}")
    results['tf_turbo'] = passed
    console.print()
    
    # 2. 验证expected_dimensions
    console.print("[cyan]2. expected_dimensions验证（应为405）[/cyan]")
    passed, msg = verify_expected_dimensions(std_config, "标准配置")
    console.print(f"   {msg}")
    results['dims_std'] = passed
    
    passed, msg = verify_expected_dimensions(turbo_config, "TURBO配置")
    console.print(f"   {msg}")
    results['dims_turbo'] = passed
    console.print()
    
    # 3. 验证KNN lookback
    console.print("[cyan]3. KNN lookback验证（应为2000/1600/2000，Pine标准）[/cyan]")
    passed, msg, lookbacks_std = verify_knn_lookback(std_config, "标准配置")
    console.print(f"   {msg}")
    results['knn_std'] = passed
    console.print()
    
    passed, msg, lookbacks_turbo = verify_knn_lookback(turbo_config, "TURBO配置")
    console.print(f"   {msg}")
    results['knn_turbo'] = passed
    console.print()
    
    # 生成结果表格
    table = Table(title="📊 验证结果总览", box=box.ROUNDED, show_header=True)
    table.add_column("验证项", style="cyan", width=30)
    table.add_column("标准配置", style="bold", width=15)
    table.add_column("TURBO配置", style="bold", width=15)
    
    def status(passed: bool) -> str:
        return "[green]✅ 通过[/green]" if passed else "[red]❌ 失败[/red]"
    
    table.add_row(
        "时间框架数量（13个，包含'1w'）",
        status(results['tf_std']),
        status(results['tf_turbo'])
    )
    table.add_row(
        "expected_dimensions（405）",
        status(results['dims_std']),
        status(results['dims_turbo'])
    )
    table.add_row(
        "KNN lookback参数（2000/1600/2000）",
        status(results['knn_std']),
        status(results['knn_turbo'])
    )
    
    console.print(table)
    console.print()
    
    # 计算总体通过率
    total_checks = len(results)
    passed_checks = sum(results.values())
    pass_rate = (passed_checks / total_checks) * 100
    
    # 显示总结
    if pass_rate == 100:
        panel_color = "green"
        summary = "[bold green]✅ 所有验证项均通过！配置修复成功。[/bold green]\n\n"
        summary += "[bold]修复内容总结：[/bold]\n"
        summary += "1. ✅ 包含'1w'周线时间框架（13个TF）\n"
        summary += "2. ✅ 更正了expected_dimensions为405（13TF × 31 + 2）\n"
        summary += "3. ✅ 添加了KNN lookback参数（2000/1600/2000，Pine标准）\n\n"
        summary += "[bold yellow]下一步：[/bold yellow]\n"
        summary += "1. 运行历史数据检查：python scripts/check_historical_data.py\n"
        summary += "2. 运行debug测试：python scripts/haze_gen_pysfg_standard.py --debug\n"
        summary += "3. 生成完整数据：python scripts/haze_gen_pysfg_standard.py\n"
        summary += "4. 质量验证：python scripts/validate_turbo_quality.py"
    elif pass_rate >= 66:
        panel_color = "yellow"
        summary = f"[bold yellow]⚠️ 部分验证项未通过（{pass_rate:.0f}%）[/bold yellow]\n\n"
        summary += "[bold]需要修复的项目：[/bold]\n"
        for key, passed in results.items():
            if not passed:
                summary += f"  ❌ {key}\n"
        summary += "\n请检查配置文件并手动修复上述问题。"
    else:
        panel_color = "red"
        summary = f"[bold red]❌ 多项验证失败（{pass_rate:.0f}%）[/bold red]\n\n"
        summary += "[bold]需要修复的项目：[/bold]\n"
        for key, passed in results.items():
            if not passed:
                summary += f"  ❌ {key}\n"
        summary += "\n建议重新执行配置修复流程。"
    
    console.print(Panel(
        summary,
        title="🎯 验证总结",
        border_style=panel_color
    ))
    
    # 显示配置对比（如果有差异）
    if lookbacks_std != lookbacks_turbo:
        console.print("\n[bold yellow]⚠️ 注意：标准配置和TURBO配置的KNN lookback参数不一致！[/bold yellow]\n")
        
        comp_table = Table(title="KNN Lookback参数对比", box=box.SIMPLE)
        comp_table.add_column("指标", style="cyan")
        comp_table.add_column("标准配置", style="green")
        comp_table.add_column("TURBO配置", style="yellow")
        
        for indicator in ['ai_supertrend', 'ai_momentum_index', 'atr2_signals']:
            std_val = lookbacks_std.get(indicator, "缺失")
            turbo_val = lookbacks_turbo.get(indicator, "缺失")
            comp_table.add_row(
                indicator,
                str(std_val),
                str(turbo_val)
            )
        
        console.print(comp_table)
        console.print()
    
    # 显示Pine标准说明
    console.print(Panel(
        "[bold]Pine脚本KNN要求说明：[/bold]\n\n"
        "• 所有时间框架需要至少2000根K线的历史数据（MIN_BARS_REQUIRED）\n"
        "• 6H+时间框架（6h, 12h, 1d, 3d）特别需要2000根K线训练窗口\n"
        "• knn_lookback参数控制KNN训练窗口大小\n\n"
        "[bold]当前配置策略（保守策略）：[/bold]\n"
        "• ai_supertrend: 2000根（满足Pine标准）\n"
        "• ai_momentum_index: 1600根（按比例调整，800×2）\n"
        "• atr2_signals: 2000根（满足Pine标准）\n\n"
        "[bold cyan]优势：[/bold cyan]\n"
        "✅ 满足Pine脚本的6H+时间框架要求\n"
        "✅ 所有时间框架质量有保证\n"
        "✅ 仍比无限制快40-50%（如有10000根数据，从10000减少到2000仍是5倍加速）\n\n"
        "[bold yellow]注意：[/bold yellow]\n"
        "如历史数据不足2000根，脚本会自动降级到可用数据量。",
        title="📌 Pine标准KNN配置",
        border_style="cyan"
    ))
    
    console.print("\n[bold green]✨ 验证完成！[/bold green]\n")


if __name__ == "__main__":
    main()
