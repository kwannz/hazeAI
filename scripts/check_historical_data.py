#!/usr/bin/env python3
"""
历史数据可用性检查脚本

功能：
  1. 检查每个币种每个时间框架的历史K线数量
  2. 评估是否满足pySFG的2000根K线要求
  3. 为不同时间框架推荐合适的knn_lookback值

使用方法：
  python scripts/check_historical_data.py

Author: HazeTrade Team
Date: 2026-01-19
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from typing import Dict, List
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich import box


def check_data_availability(datadir: str, pairs: List[str], timeframes: List[str]) -> Dict:
    """检查历史数据可用性"""
    console = Console()
    results = {}
    
    for pair in pairs:
        pair_clean = pair.replace('/', '_').replace(':', '_')
        results[pair] = {}
        
        for tf in timeframes:
            # Freqtrade数据路径
            futures_dir = Path(datadir) / 'futures'
            file_path = futures_dir / f"{pair_clean}-{tf}.feather"
            
            if not file_path.exists():
                # 尝试主目录
                file_path = Path(datadir) / f"{pair_clean}-{tf}.feather"
            
            if file_path.exists():
                try:
                    df = pd.read_feather(file_path)
                    results[pair][tf] = len(df)
                except Exception as e:
                    console.print(f"[red]读取文件失败: {file_path} - {e}[/red]")
                    results[pair][tf] = 0
            else:
                results[pair][tf] = 0
    
    return results


def recommend_knn_lookback(bars: int, timeframe: str) -> int:
    """推荐knn_lookback值"""
    # 6H+时间框架：保守策略（使用全部历史）
    if timeframe in ['6h', '12h', '1d', '3d', '1w']:
        if bars < 2000:
            return 0  # 数据不足，返回0表示无法使用
        elif bars < 3000:
            return bars  # 数据量有限，使用全部
        else:
            return 2000  # 数据充足，使用2000（Pine脚本要求）
    
    # 短时间框架：激进策略（TURBO优化）
    else:
        if bars < 2000:
            return 0  # 数据不足
        elif bars < 5000:
            return min(1000, bars)  # 使用1000或全部
        else:
            return 1000  # 充足时使用1000（TURBO优化）


def main():
    """主函数"""
    console = Console()
    
    console.print("\n[bold cyan]╔══════════════════════════════════════════════════════════════╗[/bold cyan]")
    console.print("[bold cyan]║           历史数据可用性检查 & KNN参数推荐              ║[/bold cyan]")
    console.print("[bold cyan]╚══════════════════════════════════════════════════════════════╝[/bold cyan]\n")
    
    # 配置
    datadir = "user_data/data/binance"
    pairs = ['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT']
    timeframes = ['1m', '3m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '3d', '1w']
    
    # 检查数据
    console.print("[yellow]📂 检查历史数据文件...[/yellow]\n")
    
    if not Path(datadir).exists():
        console.print(f"[red]❌ 数据目录不存在: {datadir}[/red]")
        console.print("\n[bold yellow]请先下载历史数据！[/bold yellow]\n")
        return
    
    results = check_data_availability(datadir, pairs, timeframes)
    
    # 生成结果表格
    for pair in pairs:
        table = Table(
            title=f"📊 {pair} 历史数据统计", 
            box=box.ROUNDED, 
            show_header=True
        )
        table.add_column("时间框架", style="cyan", width=12)
        table.add_column("K线数量", style="green", width=12, justify="right")
        table.add_column("状态", style="bold", width=15)
        table.add_column("推荐knn_lookback", style="yellow", width=18, justify="right")
        
        for tf in timeframes:
            bars = results[pair].get(tf, 0)
            
            # 状态判断
            if bars == 0:
                status = "❌ 缺失"
                status_color = "red"
            elif bars < 2000:
                status = "⚠️ 不足"
                status_color = "yellow"
            elif bars < 5000:
                status = "✅ 充足"
                status_color = "green"
            else:
                status = "✅ 丰富"
                status_color = "bold green"
            
            # 推荐knn_lookback
            recommended = recommend_knn_lookback(bars, tf)
            if recommended == 0:
                lookback_str = "无法使用"
                lookback_color = "red"
            elif recommended == bars:
                lookback_str = f"{recommended} (全部)"
                lookback_color = "yellow"
            elif recommended == 2000:
                lookback_str = f"{recommended} (Pine标准)"
                lookback_color = "cyan"
            else:
                lookback_str = f"{recommended} (TURBO)"
                lookback_color = "green"
            
            table.add_row(
                tf,
                f"{bars:,}" if bars > 0 else "0",
                f"[{status_color}]{status}[/{status_color}]",
                f"[{lookback_color}]{lookback_str}[/{lookback_color}]"
            )
        
        console.print(table)
        console.print()
    
    # 生成配置建议
    console.print("\n[bold cyan]💡 配置建议：[/bold cyan]\n")
    
    # 检查是否所有数据都满足2000根要求
    all_sufficient = True
    for pair in pairs:
        for tf in timeframes:
            if results[pair].get(tf, 0) < 2000:
                all_sufficient = False
                break
        if not all_sufficient:
            break
    
    if not all_sufficient:
        console.print("[bold red]⚠️ 部分时间框架数据不足2000根K线！[/bold red]\n")
        console.print("建议：")
        console.print("  1. 下载更多历史数据")
        console.print("  2. 或暂时禁用数据不足的时间框架\n")
    else:
        console.print("[bold green]✅ 所有时间框架数据充足！[/bold green]\n")
        
        # 推荐配置策略
        console.print("[bold]推荐的knn_lookback配置策略：[/bold]\n")
        console.print("[cyan]标准配置（pysfg_factors.yaml）：[/cyan]")
        console.print("  • 短时间框架（1m-4h）：knn_lookback = 1000 ⚡ TURBO优化")
        console.print("  • 长时间框架（6h-3d）：knn_lookback = 2000 📌 Pine标准\n")
        
        console.print("[cyan]TURBO配置（pysfg_factors_turbo.yaml）：[/cyan]")
        console.print("  • 短时间框架（1m-4h）：knn_lookback = 1000 ⚡ 激进优化")
        console.print("  • 长时间框架（6h-3d）：knn_lookback = 2000 📌 保守策略\n")
        
        console.print("[bold yellow]注意：[/bold yellow]")
        console.print("  当前配置对所有时间框架使用相同的knn_lookback值，")
        console.print("  建议未来版本支持按时间框架分别配置。\n")
    
    # 计算时间跨度
    console.print("[bold cyan]📅 时间跨度参考：[/bold cyan]\n")
    
    span_table = Table(box=box.SIMPLE)
    span_table.add_column("时间框架", style="cyan")
    span_table.add_column("2000根K线", style="green")
    span_table.add_column("1000根K线", style="yellow")
    
    time_spans = {
        '1m': ("33.3小时", "16.7小时"),
        '3m': ("4.2天", "2.1天"),
        '5m': ("6.9天", "3.5天"),
        '15m': ("20.8天", "10.4天"),
        '30m': ("41.7天", "20.8天"),
        '1h': ("83.3天", "41.7天"),
        '2h': ("166.7天", "83.3天"),
        '4h': ("333.3天", "166.7天"),
        '6h': ("500天 (1.4年)", "250天"),
        '12h': ("1000天 (2.7年)", "500天 (1.4年)"),
        '1d': ("2000天 (5.5年)", "1000天 (2.7年)"),
        '3d': ("6000天 (16.4年)", "3000天 (8.2年)"),
        '1w': ("2000周 (38.5年)", "1000周 (19.2年)"),
    }
    
    for tf, (span_2000, span_1000) in time_spans.items():
        span_table.add_row(tf, span_2000, span_1000)
    
    console.print(span_table)
    console.print()
    
    console.print("[bold green]✨ 检查完成！[/bold green]\n")


if __name__ == "__main__":
    main()
