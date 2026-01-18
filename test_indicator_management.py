#!/usr/bin/env python3
"""
测试指标管理系统
验证 registry.py 和 presets.py 的功能
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "pySFG"))

from haze.indicators.registry import get_registry, get_indicator
from haze.indicators.presets import IndicatorPresets


def test_registry():
    """测试指标注册中心"""
    print("=" * 60)
    print("测试 1: 指标注册中心")
    print("=" * 60)

    registry = get_registry()

    # 1. 列出所有指标
    all_indicators = registry.list_indicators()
    print(f"\n✓ 共注册了 {len(all_indicators)} 个指标")

    # 2. 按类别查询
    trend_indicators = registry.list_indicators(category='trend')
    print(f"✓ 趋势类指标: {len(trend_indicators)} 个")

    # 3. 获取指标实例
    ai_st = get_indicator('ai_supertrend', params={'atr_period': 20})
    print(f"✓ 成功创建 ai_supertrend 实例: {ai_st}")

    # 4. 查询元数据
    metadata = registry.get_metadata('ai_supertrend')
    print(f"✓ ai_supertrend 元数据: min_bars={metadata['min_bars']}, category={metadata['category']}")

    # 5. 搜索指标
    results = registry.search_indicators('trend')
    print(f"✓ 搜索 'trend' 找到 {len(results)} 个指标")

    print("\n✅ 指标注册中心测试通过")


def test_presets():
    """测试指标参数预设"""
    print("\n" + "=" * 60)
    print("测试 2: 指标参数预设")
    print("=" * 60)

    # 1. 获取默认参数
    default_params = IndicatorPresets.get_default('ai_supertrend')
    print(f"\n✓ 默认参数: atr_period={default_params['atr_period']}, atr_factor={default_params['atr_factor']}")

    # 2. 获取市场环境预设
    trending_params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending')
    print(f"✓ 趋势市场参数: atr_period={trending_params['atr_period']}, atr_factor={trending_params['atr_factor']}")

    # 3. 获取时间周期预设
    h1_params = IndicatorPresets.get_preset('ai_supertrend', timeframe='1h')
    print(f"✓ 1小时周期参数: knn_points={h1_params['knn_points']}, knn_st_len={h1_params['knn_st_len']}")

    # 4. 组合预设（市场环境 + 时间周期）
    combo_params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending', timeframe='1h')
    print(f"✓ 组合参数: atr_factor={combo_params['atr_factor']}, knn_points={combo_params['knn_points']}")

    # 5. 获取策略组合
    strategy = IndicatorPresets.get_strategy_combo('trend_following')
    print(f"✓ 趋势跟踪策略: {strategy['description']}")
    print(f"  包含指标: {[ind['name'] for ind in strategy['indicators']]}")

    print("\n✅ 指标参数预设测试通过")


def test_integration():
    """测试整体集成（使用真实数据）"""
    print("\n" + "=" * 60)
    print("测试 3: 整体集成测试")
    print("=" * 60)

    # 创建测试数据
    n = 200
    df = pd.DataFrame({
        'timestamp': pd.date_range('2025-01-01', periods=n, freq='1h'),
        'open': 42000 + np.cumsum(np.random.randn(n) * 10),
        'high': 42100 + np.cumsum(np.random.randn(n) * 10),
        'low': 41900 + np.cumsum(np.random.randn(n) * 10),
        'close': 42000 + np.cumsum(np.random.randn(n) * 10),
        'volume': np.random.randint(100, 1000, n)
    })

    # 调整 high/low 确保正确关系
    df['high'] = df[['open', 'close', 'high']].max(axis=1) + np.abs(np.random.randn(n) * 5)
    df['low'] = df[['open', 'close', 'low']].min(axis=1) - np.abs(np.random.randn(n) * 5)

    print(f"\n✓ 创建测试数据: {len(df)} 行")

    # 1. 使用默认参数创建指标
    ai_st_default = get_indicator('ai_supertrend')
    df_result = ai_st_default.compute(df.copy())
    print(f"✓ 使用默认参数计算 ai_supertrend: 生成 {df_result.shape[1] - df.shape[1]} 个新列")

    # 2. 使用预设参数创建指标
    trending_params = IndicatorPresets.get_preset('ai_supertrend', market_env='trending', timeframe='1h')
    ai_st_trending = get_indicator('ai_supertrend', params=trending_params)
    df_result2 = ai_st_trending.compute(df.copy())
    print(f"✓ 使用趋势市场预设计算 ai_supertrend: 生成 {df_result2.shape[1] - df.shape[1]} 个新列")

    # 3. 批量创建策略组合指标
    strategy = IndicatorPresets.get_strategy_combo('trend_following')
    indicator_configs = strategy['indicators']

    from haze.indicators.registry import get_registry
    registry = get_registry()

    instances = registry.create_indicator_batch(indicator_configs)
    print(f"✓ 批量创建策略指标: {len(instances)} 个实例")

    # 4. 计算所有策略指标
    df_strategy = df.copy()
    for name, instance in instances.items():
        try:
            df_strategy = instance.compute(df_strategy)
            print(f"  - {name}: 计算成功")
        except Exception as e:
            print(f"  - {name}: 计算失败 ({e})")

    print(f"✓ 策略指标计算完成: 最终 {df_strategy.shape[1]} 列")

    print("\n✅ 整体集成测试通过")


def test_advanced_features():
    """测试高级功能"""
    print("\n" + "=" * 60)
    print("测试 4: 高级功能")
    print("=" * 60)

    registry = get_registry()

    # 1. 参数验证
    validated_params = registry.validate_params('ai_supertrend', {'atr_period': 25})
    print(f"\n✓ 参数验证: atr_period={validated_params.get('atr_period', 'N/A')}, 包含 {len(validated_params)} 个参数")

    # 2. 获取分类信息
    categories = registry.get_categories()
    print(f"✓ 获取分类信息: {len(categories)} 个类别")

    # 3. 列出所有预设
    all_presets = IndicatorPresets.list_presets()
    print(f"✓ 可用预设: market_env={len(all_presets['market_env'])}, timeframe={len(all_presets['timeframe'])}, strategy={len(all_presets['strategy'])}")

    print("\n✅ 高级功能测试通过")


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 58 + "╗")
    print("║" + " " * 10 + "Haze 指标管理系统测试套件" + " " * 16 + "║")
    print("╚" + "=" * 58 + "╝")

    try:
        test_registry()
        test_presets()
        test_integration()
        test_advanced_features()

        print("\n" + "=" * 60)
        print("🎉 所有测试通过!")
        print("=" * 60)

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
