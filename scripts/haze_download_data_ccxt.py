#!/usr/bin/env python3
"""
数据下载脚本 - 使用CCXT直接下载（8个币种 + 1w时间框架）
================================================================

功能：
- 直接使用ccxt下载Binance期货OHLCV数据
- 8个币种：BTC, ETH, SOL, BNB, UNI, 1000PEPE, DOGE, LTC
- 13个时间框架：1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 3d, 1w
- 数据存储为feather格式（与freqtrade兼容）

输入：无（参数硬编码在脚本中）
输出：user_data/data/binance/futures/*.feather

Author: HazeTrade Team
Date: 2026-01-19
"""

import sys
import time
from pathlib import Path
from datetime import datetime, timedelta
import ccxt
import pandas as pd
from tqdm import tqdm

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def download_ohlcv_data(
    exchange: ccxt.binance,
    symbol: str,
    timeframe: str,
    since_days: int = 365
) -> pd.DataFrame:
    """
    下载单个币种单个时间框架的OHLCV数据

    Args:
        exchange: ccxt交易所实例
        symbol: 交易对（如 'BTC/USDT:USDT'）
        timeframe: 时间框架（如 '1h'）
        since_days: 下载过去N天的数据

    Returns:
        包含OHLCV数据的DataFrame
    """
    # 计算起始时间（毫秒时间戳）
    since = int((datetime.now() - timedelta(days=since_days)).timestamp() * 1000)

    all_ohlcv = []
    current_since = since

    # 分批下载（ccxt限制单次最多返回1000条）
    pbar = tqdm(desc=f"  {symbol} {timeframe}", unit="batch", leave=False)
    while True:
        try:
            ohlcv = exchange.fetch_ohlcv(
                symbol,
                timeframe,
                since=current_since,
                limit=1000
            )

            if not ohlcv:
                break

            all_ohlcv.extend(ohlcv)
            pbar.update(1)

            # 更新起始时间为最后一根K线的时间+1
            last_timestamp = ohlcv[-1][0]
            if last_timestamp <= current_since:
                break  # 防止无限循环
            current_since = last_timestamp + 1

            # 如果最后一根K线已经是当前时间，停止下载
            if last_timestamp >= int(datetime.now().timestamp() * 1000):
                break

            # 限速（Binance API限制）
            time.sleep(exchange.rateLimit / 1000)

        except Exception as e:
            print(f"\n⚠️  下载 {symbol} {timeframe} 出错: {e}")
            break

    pbar.close()

    if not all_ohlcv:
        return pd.DataFrame()

    # 转换为DataFrame
    df = pd.DataFrame(
        all_ohlcv,
        columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
    )

    # 转换时间戳为datetime
    df['date'] = pd.to_datetime(df['timestamp'], unit='ms')

    # 去重（以timestamp为准）
    df = df.drop_duplicates(subset=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    return df


def save_to_feather(df: pd.DataFrame, output_path: Path):
    """
    保存数据为feather格式

    Args:
        df: 数据DataFrame
        output_path: 输出文件路径
    """
    # 确保输出目录存在
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 保存为feather格式
    df.to_feather(output_path)


def main():
    """主函数：下载8个币种 × 13个时间框架的数据"""

    print("=" * 80)
    print("📥 HazeTrade 数据下载 - CCXT直接下载")
    print("=" * 80)

    # 配置参数
    pairs = [
        "BTC/USDT:USDT",      # Bitcoin
        "ETH/USDT:USDT",      # Ethereum
        "SOL/USDT:USDT",      # Solana
        "BNB/USDT:USDT",      # Binance Coin
        "UNI/USDT:USDT",      # Uniswap
        "1000PEPE/USDT:USDT", # Pepe (1000倍合约)
        "DOGE/USDT:USDT",     # Dogecoin
        "LTC/USDT:USDT"       # Litecoin
    ]

    timeframes = [
        "1m", "3m", "5m", "15m", "30m",  # 分钟级
        "1h", "2h", "4h", "6h", "12h",    # 小时级
        "1d", "3d"                         # 日级
    ]

    since_days = 365  # 下载过去365天数据

    print(f"交易对 ({len(pairs)}个):")
    for pair in pairs:
        print(f"  - {pair}")
    print(f"\n时间框架 ({len(timeframes)}个): {', '.join(timeframes)}")
    print(f"时间范围: 过去 {since_days} 天")
    print(f"预期文件数: {len(pairs)} × {len(timeframes)} = {len(pairs) * len(timeframes)} 个文件")
    print("=" * 80)

    # 初始化Binance期货交易所
    print("\n🔗 连接 Binance Futures 交易所...")
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {
            'defaultType': 'future'
        }
    })
    print("✅ 连接成功！")

    # 输出目录
    output_dir = project_root / "user_data" / "data" / "binance" / "futures"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 输出目录: {output_dir}")

    # 开始下载
    print("\n🚀 开始下载数据...")
    print("⚠️  预计耗时: 30-60分钟（视网络速度而定）")
    print("=" * 80)

    total_files = len(pairs) * len(timeframes)
    downloaded_files = 0
    failed_files = []

    # 外层进度条（总体进度）
    with tqdm(total=total_files, desc="总体进度", unit="文件") as pbar_total:
        for pair in pairs:
            # 转换交易对格式（BTC/USDT:USDT -> BTC_USDT_USDT）
            pair_filename = pair.replace("/", "_").replace(":", "_")

            print(f"\n📊 下载 {pair} 的数据...")

            for timeframe in timeframes:
                try:
                    # 下载数据
                    df = download_ohlcv_data(exchange, pair, timeframe, since_days)

                    if df.empty:
                        print(f"  ⚠️  {pair} {timeframe}: 无数据")
                        failed_files.append(f"{pair} {timeframe}")
                    else:
                        # 保存为feather格式
                        filename = f"{pair_filename}-{timeframe}-futures.feather"
                        output_path = output_dir / filename
                        save_to_feather(df, output_path)

                        downloaded_files += 1
                        print(f"  ✅ {pair} {timeframe}: {len(df)} 条记录 -> {filename}")

                except Exception as e:
                    print(f"  ❌ {pair} {timeframe}: 下载失败 - {e}")
                    failed_files.append(f"{pair} {timeframe}")

                pbar_total.update(1)

    # 下载完成总结
    print("\n" + "=" * 80)
    print("✅ 数据下载完成！")
    print("=" * 80)
    print(f"成功下载: {downloaded_files}/{total_files} 个文件")
    if failed_files:
        print(f"失败: {len(failed_files)} 个")
        print("失败列表:")
        for failed in failed_files[:10]:  # 只显示前10个
            print(f"  - {failed}")
        if len(failed_files) > 10:
            print(f"  ... 还有 {len(failed_files) - 10} 个失败")
    print(f"\n数据位置: {output_dir}")
    print(f"文件格式: *-*-futures.feather")


if __name__ == "__main__":
    main()
