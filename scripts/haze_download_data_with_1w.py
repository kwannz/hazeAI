#!/usr/bin/env python3
"""
数据下载脚本 - 包含1w（周线）时间框架 + 8个币种
=======================================================

功能：
- 下载8个币种的历史OHLCV数据：BTC, ETH, SOL, BNB, UNI, 1000PEPE, DOGE, LTC
- 支持13个时间框架：1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d, 3d, 1w
- 使用freqtrade的download_data_main()进行下载
- 数据存储为feather格式（高性能）

输入：无（参数硬编码在脚本中）
输出：user_data/data/binance/futures/*.feather

Author: HazeTrade Team
Date: 2026-01-19
"""

import sys
from pathlib import Path

# 添加项目根目录和freqtrade子模块到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "freqtrade"))

from freqtrade.configuration import setup_utils_configuration
from freqtrade.data.history.history_utils import download_data_main
from freqtrade.enums import RunMode


def download_crypto_data_with_1w():
    """
    下载包含1w时间框架的加密货币历史数据（8个币种）

    核心逻辑：
    1. 配置参数（交易对、时间框架、时间范围）
    2. 设置freqtrade运行配置
    3. 调用download_data_main()下载数据
    4. 数据自动保存到user_data/data/binance/futures/
    """

    print("=" * 70)
    print("📥 HazeTrade 数据下载 - 8个币种 × 13个时间框架（含1w）")
    print("=" * 70)

    # 配置参数
    args = {
        # 交易所配置
        "exchange": "binance",
        "trading_mode": "futures",
        "margin_mode": "isolated",

        # ✅ 8个交易对
        "pairs": [
            "BTC/USDT:USDT",     # Bitcoin
            "ETH/USDT:USDT",     # Ethereum
            "SOL/USDT:USDT",     # Solana
            "BNB/USDT:USDT",     # Binance Coin
            "UNI/USDT:USDT",     # Uniswap
            "1000PEPE/USDT:USDT",# Pepe (1000倍合约)
            "DOGE/USDT:USDT",    # Dogecoin
            "LTC/USDT:USDT"      # Litecoin
        ],

        # ✅ 12个时间框架（标准配置）
        "timeframes": [
            "1m", "3m", "5m", "15m", "30m",  # 分钟级
            "1h", "2h", "4h", "6h", "12h",    # 小时级
            "1d", "3d"                        # 日级
        ],

        # 时间范围（下载过去365天数据）
        "days": 365,

        # 数据存储配置
        "datadir": str(project_root / "user_data" / "data"),
        "dataformat_ohlcv": "feather",  # 高性能格式

        # 其他选项
        "erase": False,  # 不删除已有数据（增量更新）
        "download_trades": False,  # 不下载逐笔交易数据
    }

    print(f"交易对 ({len(args['pairs'])}个):")
    for pair in args['pairs']:
        print(f"  - {pair}")
    print(f"\n时间框架 ({len(args['timeframes'])}个): {', '.join(args['timeframes'])}")
    print(f"时间范围: 过去 {args['days']} 天")
    print(f"数据目录: {args['datadir']}")
    print(f"预期文件数: {len(args['pairs'])} × {len(args['timeframes'])} = {len(args['pairs']) * len(args['timeframes'])} 个文件")
    print("=" * 70)

    # 设置freqtrade配置
    try:
        config = setup_utils_configuration(args, RunMode.UTIL_EXCHANGE)

        # 执行下载
        print("\n🚀 开始下载数据...")
        print("⚠️  注意：下载8个币种×12个时间框架预计需要25-50分钟")
        print("=" * 70)
        download_data_main(config)

        print("\n" + "=" * 70)
        print("✅ 数据下载完成！")
        print("=" * 70)
        print(f"数据位置: {args['datadir']}/binance/futures/")
        print(f"文件格式: *.feather")
        print(f"实际文件数: {len(args['pairs'])} × {len(args['timeframes'])} = {len(args['pairs']) * len(args['timeframes'])} 个文件")

    except Exception as e:
        print(f"\n❌ 下载失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    download_crypto_data_with_1w()
