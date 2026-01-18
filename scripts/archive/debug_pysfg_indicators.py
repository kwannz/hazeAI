"""
pySFG 指标计算调试脚本

用于诊断和修复指标计算问题（特征全为 0）

作者: HazeTrade Team
日期: 2026-01-18
"""

import sys
from pathlib import Path
import pandas as pd
import logging

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from haze.indicators.registry import IndicatorRegistry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_indicator_calculation():
    """测试指标计算功能"""

    print("=" * 80)
    print("🔍 pySFG 指标计算诊断")
    print("=" * 80)

    # 1. 加载测试数据
    print("\n📊 步骤 1: 加载测试数据...")
    loader = MultiTimeframeDataLoader()

    # 尝试加载 BTC 数据
    df = loader.load_single_timeframe(
        pair='BTC/USDT:USDT',
        timeframe='5m',
        datadir=Path('./user_data/data/binance')
    )

    if df is None or len(df) == 0:
        print("❌ 无法加载数据，请检查数据目录")
        return

    print(f"✅ 加载成功: {len(df)} 条K线数据")
    print(f"   列: {df.columns.tolist()}")
    print(f"   前5行:\n{df.head()}")

    # 2. 测试指标注册表
    print("\n📊 步骤 2: 初始化指标注册表...")
    registry = IndicatorRegistry()

    available_indicators = registry.list_indicators()
    print(f"✅ 可用指标: {len(available_indicators)} 个")
    if isinstance(available_indicators, dict):
        for name in list(available_indicators.keys())[:5]:
            print(f"   - {name}")
    else:
        for name in available_indicators[:5]:
            print(f"   - {name}")

    # 3. 测试单个指标计算
    print("\n📊 步骤 3: 测试 AI SuperTrend 计算...")
    try:
        ai_st = registry.get_indicator('ai_supertrend')
        print(f"✅ 获取指标实例: {type(ai_st).__name__}")

        # 调用 calculate 方法
        print("\n调用 calculate() 方法...")
        st_result = ai_st.calculate(df)

        print(f"✅ 计算成功")
        print(f"   返回类型: {type(st_result)}")
        print(f"   返回列: {st_result.columns.tolist()}")
        print(f"   形状: {st_result.shape}")
        print(f"\n   前5行:\n{st_result.head()}")

        # 检查是否有 'direction' 列
        if 'direction' in st_result.columns:
            print(f"\n✅ 找到 'direction' 列")
            print(f"   唯一值: {st_result['direction'].unique()}")
            print(f"   非零数量: {(st_result['direction'] != 0).sum()}")
        else:
            print(f"\n⚠️  未找到 'direction' 列")
            print(f"   可用列: {st_result.columns.tolist()}")

    except Exception as e:
        print(f"❌ 计算失败: {e}")
        import traceback
        traceback.print_exc()

    # 4. 测试 Market Structure FVG
    print("\n📊 步骤 4: 测试 Market Structure FVG 计算...")
    try:
        ms_fvg = registry.get_indicator('market_structure_fvg')
        fvg_result = ms_fvg.calculate(df)

        print(f"✅ 计算成功")
        print(f"   返回列: {fvg_result.columns.tolist()}")
        print(f"\n   前5行:\n{fvg_result.head()}")

        # 检查可能的列名
        fvg_cols = [c for c in fvg_result.columns if 'fvg' in c.lower()]
        if fvg_cols:
            print(f"\n✅ 找到 FVG 相关列: {fvg_cols}")
            for col in fvg_cols:
                print(f"   {col}: {fvg_result[col].describe()}")
        else:
            print(f"\n⚠️  未找到 FVG 相关列")

    except Exception as e:
        print(f"❌ 计算失败: {e}")

    # 5. 测试 AI Momentum Index
    print("\n📊 步骤 5: 测试 AI Momentum Index 计算...")
    try:
        momentum = registry.get_indicator('ai_momentum_index')
        momentum_result = momentum.calculate(df)

        print(f"✅ 计算成功")
        print(f"   返回列: {momentum_result.columns.tolist()}")
        print(f"\n   前5行:\n{momentum_result.head()}")

        # 检查可能的列名
        momentum_cols = [c for c in momentum_result.columns if 'momentum' in c.lower() or 'mi' in c.lower()]
        if momentum_cols:
            print(f"\n✅ 找到 Momentum 相关列: {momentum_cols}")
            for col in momentum_cols:
                print(f"   {col}: {momentum_result[col].describe()}")
        else:
            print(f"\n⚠️  未找到 Momentum 相关列")

    except Exception as e:
        print(f"❌ 计算失败: {e}")

    print("\n" + "=" * 80)
    print("🎯 诊断完成")
    print("=" * 80)


if __name__ == "__main__":
    test_indicator_calculation()
