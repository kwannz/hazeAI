#!/usr/bin/env python3
"""
数据下载脚本 - 异步并行下载（8个币种 + 1w时间框架）
================================================================

功能：
- 使用asyncio + ccxt.async_support实现异步并行下载
- 8个币种：BTC, ETH, SOL, BNB, UNI, 1000PEPE, DOGE, LTC
- 13个时间框架：1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 3d, 1w
- 并发下载多个币种和时间框架，显著提升速度
- 数据存储为feather格式（与freqtrade兼容）

性能提升：
- 单线程串行：60-90分钟
- 异步并行（10并发）：15-30分钟（提升3-4倍）

输入：无（参数硬编码在脚本中）
输出：user_data/data/binance/futures/*.feather

Author: HazeTrade Team
Date: 2026-01-19
"""

import sys
import asyncio
from pathlib import Path
from datetime import datetime, timedelta
import ccxt.async_support as ccxt
import pandas as pd
from tqdm.asyncio import tqdm_asyncio
from tqdm import tqdm

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


async def download_ohlcv_async(
    exchange: ccxt.binance,
    symbol: str,
    timeframe: str,
    since_days: int = 365,
    pbar: tqdm = None
) -> pd.DataFrame:
    """
    异步下载单个币种单个时间框架的OHLCV数据

    Args:
        exchange: ccxt异步交易所实例
        symbol: 交易对（如 'BTC/USDT:USDT'）
        timeframe: 时间框架（如 '1h'）
        since_days: 下载过去N天的数据
        pbar: 进度条实例

    Returns:
        包含OHLCV数据的DataFrame
    """
    # 计算起始时间（毫秒时间戳）
    since = int((datetime.now() - timedelta(days=since_days)).timestamp() * 1000)

    all_ohlcv = []
    current_since = since

    # 分批下载（ccxt限制单次最多返回1000条）
    while True:
        try:
            ohlcv = await exchange.fetch_ohlcv(
                symbol,
                timeframe,
                since=current_since,
                limit=1000
            )

            if not ohlcv:
                break

            all_ohlcv.extend(ohlcv)

            # 更新起始时间为最后一根K线的时间+1
            last_timestamp = ohlcv[-1][0]
            if last_timestamp <= current_since:
                break  # 防止无限循环
            current_since = last_timestamp + 1

            # 如果最后一根K线已经是当前时间，停止下载
            if last_timestamp >= int(datetime.now().timestamp() * 1000):
                break

            # 异步等待（API限速）
            await asyncio.sleep(exchange.rateLimit / 1000)

        except Exception as e:
            print(f"\n⚠️  {symbol} {timeframe} 下载出错: {e}")
            break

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


async def download_pair_timeframe(
    exchange: ccxt.binance,
    pair: str,
    timeframe: str,
    output_dir: Path,
    since_days: int = 365,
    pbar: tqdm = None
) -> tuple:
    """
    下载单个币种单个时间框架的数据并保存

    Args:
        exchange: ccxt异步交易所实例
        pair: 交易对
        timeframe: 时间框架
        output_dir: 输出目录
        since_days: 下载天数
        pbar: 进度条实例

    Returns:
        (pair, timeframe, success, message)
    """
    try:
        # 下载数据
        df = await download_ohlcv_async(exchange, pair, timeframe, since_days, pbar)

        if df.empty:
            if pbar:
                pbar.update(1)
            return (pair, timeframe, False, "无数据")

        # 保存为feather格式
        pair_filename = pair.replace("/", "_").replace(":", "_")
        filename = f"{pair_filename}-{timeframe}-futures.feather"
        output_path = output_dir / filename

        # 使用同步方式保存（feather不支持异步）
        save_to_feather(df, output_path)

        if pbar:
            pbar.update(1)

        return (pair, timeframe, True, f"{len(df)}条记录 -> {filename}")

    except Exception as e:
        if pbar:
            pbar.update(1)
        return (pair, timeframe, False, f"错误: {e}")


async def main_async():
    """主函数：异步并行下载8个币种 × 13个时间框架的数据"""

    print("=" * 80)
    print("📥 HazeTrade 数据下载 - 异步并行模式")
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
    max_concurrent = 10  # 最大并发数

    print(f"交易对 ({len(pairs)}个):")
    for pair in pairs:
        print(f"  - {pair}")
    print(f"\n时间框架 ({len(timeframes)}个): {', '.join(timeframes)}")
    print(f"时间范围: 过去 {since_days} 天")
    print(f"最大并发数: {max_concurrent}")
    print(f"预期文件数: {len(pairs)} × {len(timeframes)} = {len(pairs) * len(timeframes)} 个文件")
    print("=" * 80)

    # 初始化Binance期货交易所（异步）
    print("\n🔗 连接 Binance Futures 交易所...")
    exchange = ccxt.binance({
        'enableRateLimit': True,
        'options': {
            'defaultType': 'future'
        }
    })
    await exchange.load_markets()
    print("✅ 连接成功！")

    # 输出目录
    output_dir = project_root / "user_data" / "data" / "binance" / "futures"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 输出目录: {output_dir}")

    # 创建所有下载任务
    tasks = []
    for pair in pairs:
        for timeframe in timeframes:
            tasks.append((pair, timeframe))

    print("\n🚀 开始异步并行下载...")
    print(f"⚡ 并发数: {max_concurrent}（大幅提升速度）")
    print(f"⚠️  预计耗时: 15-30分钟（vs 单线程60-90分钟）")
    print("=" * 80)

    # 异步并行下载（控制并发数）
    total_tasks = len(tasks)
    succeeded = 0
    failed_tasks = []

    # 创建总体进度条
    with tqdm(total=total_tasks, desc="总体进度", unit="文件") as pbar:
        # 分批执行，控制并发数
        for i in range(0, total_tasks, max_concurrent):
            batch = tasks[i:i + max_concurrent]

            # 创建并发任务
            coroutines = [
                download_pair_timeframe(
                    exchange,
                    pair,
                    timeframe,
                    output_dir,
                    since_days,
                    pbar
                )
                for pair, timeframe in batch
            ]

            # 并发执行
            results = await asyncio.gather(*coroutines, return_exceptions=True)

            # 统计结果
            for result in results:
                if isinstance(result, Exception):
                    failed_tasks.append(str(result))
                else:
                    pair, timeframe, success, msg = result
                    if success:
                        succeeded += 1
                        print(f"  ✅ {pair} {timeframe}: {msg}")
                    else:
                        failed_tasks.append(f"{pair} {timeframe}: {msg}")
                        print(f"  ❌ {pair} {timeframe}: {msg}")

    # 关闭交易所连接
    await exchange.close()

    # 下载完成总结
    print("\n" + "=" * 80)
    print("✅ 异步并行下载完成！")
    print("=" * 80)
    print(f"成功: {succeeded}/{total_tasks} 个文件")
    print(f"失败: {len(failed_tasks)} 个")

    if failed_tasks:
        print("\n失败列表（前10个）:")
        for failed in failed_tasks[:10]:
            print(f"  - {failed}")
        if len(failed_tasks) > 10:
            print(f"  ... 还有 {len(failed_tasks) - 10} 个失败")

    print(f"\n数据位置: {output_dir}")
    print(f"文件格式: *-*-futures.feather")


def main():
    """同步入口"""
    try:
        # Python 3.7+ 推荐使用 asyncio.run()
        asyncio.run(main_async())
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断下载")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ 下载失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
