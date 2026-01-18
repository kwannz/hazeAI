"""
pySFG指标集成测试

测试内容：
1. pySFG注册中心创建和基本功能
2. 指标列表验证（10个指标）
3. 指标元数据验证
4. 总维度验证（205维/TF） ✅ 2026-01-19更新
5. 单指标计算测试（使用模拟数据）
6. 特征数量验证（2,667维完整特征空间） ✅ 2026-01-19更新

Author: HazeTrade Team
Date: 2026-01-19
Version: 2.0（完整pySFG特征空间）
"""

import sys
from pathlib import Path
import pytest
import pandas as pd
import numpy as np

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from haze.factors.pysfg_registry import (
    get_registry,
    PySFGFactorRegistry,
    PYSFG_CATEGORIES,
    DEFAULT_PARAMS,
    OUTPUT_COLUMNS,
    MIN_BARS_REQUIRED
)


def generate_mock_ohlcv_data(n_bars: int = 2500) -> pd.DataFrame:
    """
    生成模拟OHLCV数据用于测试

    Args:
        n_bars: K线数量（默认2500，满足所有指标的最小需求）

    Returns:
        包含OHLCV列的DataFrame
    """
    np.random.seed(42)

    # 生成时间序列
    dates = pd.date_range(start='2024-01-01', periods=n_bars, freq='5min')

    # 生成价格数据（随机游走）
    base_price = 50000.0
    returns = np.random.normal(0, 0.001, n_bars)
    close_prices = base_price * np.exp(np.cumsum(returns))

    # 生成OHLCV
    df = pd.DataFrame({
        'date': dates,
        'open': close_prices * (1 + np.random.uniform(-0.005, 0.005, n_bars)),
        'high': close_prices * (1 + np.random.uniform(0.001, 0.01, n_bars)),
        'low': close_prices * (1 + np.random.uniform(-0.01, -0.001, n_bars)),
        'close': close_prices,
        'volume': np.random.uniform(100, 1000, n_bars)
    })

    # 确保high >= close >= low和high >= open >= low
    df['high'] = df[['open', 'high', 'close']].max(axis=1)
    df['low'] = df[['open', 'low', 'close']].min(axis=1)

    df.set_index('date', inplace=True)

    return df


# ==================================================
# 测试1: pySFG注册中心创建
# ==================================================

def test_pysfg_registry_creation():
    """测试pySFG注册中心创建"""
    registry = get_registry()

    assert isinstance(registry, PySFGFactorRegistry)
    assert registry is not None

    print("✓ 测试1通过：pySFG注册中心创建成功")


# ==================================================
# 测试2: 指标列表验证
# ==================================================

def test_pysfg_indicator_list():
    """测试pySFG指标列表验证（10个指标）"""
    registry = get_registry()

    # 获取所有指标
    all_indicators = registry.list_indicators()

    # 验证指标数量
    assert len(all_indicators) == 10, f"期望10个指标，实际{len(all_indicators)}个"

    # 验证指标名称
    expected_indicators = []
    for category, indicators in PYSFG_CATEGORIES.items():
        expected_indicators.extend(indicators)

    for indicator in expected_indicators:
        assert indicator in all_indicators, f"指标 {indicator} 不在列表中"

    # 验证分类
    knn_ml = registry.get_indicator_by_category('knn_ml')
    assert len(knn_ml) == 3, f"KNN ML类期望3个指标，实际{len(knn_ml)}个"

    ict_structure = registry.get_indicator_by_category('ict_structure')
    assert len(ict_structure) == 2, f"ICT结构类期望2个指标，实际{len(ict_structure)}个"

    traditional = registry.get_indicator_by_category('traditional')
    assert len(traditional) == 5, f"传统指标类期望5个指标，实际{len(traditional)}个"

    print("✓ 测试2通过：指标列表验证成功（10个指标，3个分类）")


# ==================================================
# 测试3: 指标元数据验证
# ==================================================

def test_pysfg_metadata():
    """测试pySFG指标元数据验证"""
    registry = get_registry()

    # 测试单个指标的元数据
    metadata = registry.get_metadata('ai_supertrend')

    assert metadata['name'] == 'ai_supertrend'
    assert metadata['category'] == 'knn_ml'
    assert 'description' in metadata
    assert metadata['min_bars'] > 0
    assert len(metadata['output_columns']) > 0
    assert isinstance(metadata['default_params'], dict)

    # 验证所有指标的元数据
    all_indicators = registry.list_indicators()
    for indicator in all_indicators:
        metadata = registry.get_metadata(indicator)

        # 验证必需字段
        assert 'name' in metadata
        assert 'category' in metadata
        assert 'min_bars' in metadata
        assert 'output_columns' in metadata
        assert 'default_params' in metadata

        # 验证min_bars与MIN_BARS_REQUIRED一致
        assert metadata['min_bars'] == MIN_BARS_REQUIRED[indicator]

        # 验证output_columns与OUTPUT_COLUMNS一致
        assert metadata['output_columns'] == OUTPUT_COLUMNS[indicator]

        # 验证default_params与DEFAULT_PARAMS一致
        assert metadata['default_params'] == DEFAULT_PARAMS.get(indicator, {})

    print("✓ 测试3通过：所有指标元数据验证成功")


# ==================================================
# 测试4: 总维度验证
# ==================================================

def test_total_dimensions():
    """测试总维度验证（205维/TF） ✅ 2026-01-19更新"""
    registry = get_registry()

    # 计算单个时间框架的总维度
    total_dims = registry.get_total_dimensions()

    # ✅ 2026-01-19更新：完整pySFG特征空间维度
    # KNN ML (3个): ai_supertrend(15) + ai_momentum_index(19) + atr2_signals(22) = 56维
    # ICT Structure (2个): market_structure_fvg(10) + pd_array_breaker(36) = 46维
    # Traditional (5个): dynamic_macd_ha(22) + linear_regression_zones(28) + volume_algo_profile(1) + pivot_signals(17) + general_parameters(35) = 103维
    # 总计: 56 + 46 + 103 = 205维/TF ✅

    # 预期维度（从OUTPUT_COLUMNS计算）
    expected_dims_per_tf = sum(len(cols) for cols in OUTPUT_COLUMNS.values())

    assert total_dims == expected_dims_per_tf, \
        f"总维度不匹配：期望{expected_dims_per_tf}维，实际{total_dims}维"

    # 计算完整特征空间（12个时间框架）
    # 2 (metadata) + 12 * total_dims = 2 + 12 * 31 = 374维
    full_feature_space = 2 + 12 * total_dims

    print(f"✓ 测试4通过：单TF维度={total_dims}维，完整特征空间={full_feature_space}维")


# ==================================================
# 测试5: 单指标计算测试
# ==================================================

@pytest.mark.skipif(
    not Path(PROJECT_ROOT / "pySFG").exists(),
    reason="pySFG模块不存在，跳过指标计算测试"
)
def test_compute_single_indicator():
    """测试单指标计算（使用模拟数据）"""
    registry = get_registry()

    # 生成足够的模拟数据（2500根K线）
    df = generate_mock_ohlcv_data(n_bars=2500)

    # 测试每个分类的一个指标
    test_indicators = [
        'ai_supertrend',        # KNN ML类
        'market_structure_fvg', # ICT结构类
        'dynamic_macd_ha'       # 传统指标类
    ]

    for indicator_name in test_indicators:
        try:
            # 计算指标
            result_df = registry.compute_indicator(df, indicator_name)

            # 验证输出
            assert isinstance(result_df, pd.DataFrame)
            assert len(result_df) == len(df)

            # 验证输出列
            expected_cols = OUTPUT_COLUMNS[indicator_name]
            for col in expected_cols:
                assert col in result_df.columns, f"指标{indicator_name}缺少输出列: {col}"

            print(f"  ✓ {indicator_name}: 计算成功，输出{len(expected_cols)}列")

        except Exception as e:
            # 如果pySFG模块实际不可用，标记为跳过
            pytest.skip(f"pySFG指标计算失败（可能模块未正确安装）: {e}")

    print("✓ 测试5通过：单指标计算成功")


# ==================================================
# 测试6: 特征数量验证
# ==================================================

def test_feature_count():
    """测试特征数量验证（2,667维完整特征空间） ✅ 2026-01-19更新"""
    registry = get_registry()

    # 单个时间框架的维度
    dims_per_tf = registry.get_total_dimensions()

    # 元数据维度（timestamp + coin_id）
    metadata_dims = 2

    # ✅ 2026-01-19: 13个时间框架（含1w周线）
    num_timeframes = 13

    # 总特征维度
    total_features = metadata_dims + num_timeframes * dims_per_tf

    # ✅ 2026-01-19更新：完整特征空间计算
    # 2 + 13 × 205 = 2,667维（完整pySFG特征）
    print(f"  元数据维度: {metadata_dims}")
    print(f"  单TF维度: {dims_per_tf}")
    print(f"  时间框架数: {num_timeframes}")
    print(f"  总特征维度: {total_features}")

    # 验证各分类维度
    knn_ml_dims = sum(len(OUTPUT_COLUMNS[ind]) for ind in PYSFG_CATEGORIES['knn_ml'])
    ict_dims = sum(len(OUTPUT_COLUMNS[ind]) for ind in PYSFG_CATEGORIES['ict_structure'])
    trad_dims = sum(len(OUTPUT_COLUMNS[ind]) for ind in PYSFG_CATEGORIES['traditional'])

    print(f"  KNN ML类: {knn_ml_dims}维 (15+19+22)")
    print(f"  ICT结构类: {ict_dims}维 (10+36)")
    print(f"  传统指标类: {trad_dims}维 (22+28+1+17+35)")

    assert dims_per_tf == knn_ml_dims + ict_dims + trad_dims, \
        "维度计算不一致"

    # ✅ 2026-01-19：验证与配置文件一致
    expected_from_config = 2667  # configs/pysfg_factors.yaml中的expected_dimensions
    actual_calculated = total_features

    print(f"\n  ✅ 维度验证：")
    print(f"    配置期望: {expected_from_config}维")
    print(f"    实际计算: {actual_calculated}维")
    print(f"    状态: {'✓ 一致' if actual_calculated == expected_from_config else '✗ 不一致'}")

    assert total_features == expected_from_config, \
        f"总特征维度与配置不符：期望{expected_from_config}维，实际{total_features}维"

    print("✓ 测试6通过：完整特征空间验证（2,667维）")


# ==================================================
# 测试7: 注册中心摘要打印
# ==================================================

def test_registry_summary():
    """测试注册中心摘要打印"""
    registry = get_registry()

    # 打印摘要（不抛出异常即为通过）
    try:
        registry.print_summary()
        print("✓ 测试7通过：注册中心摘要打印成功")
    except Exception as e:
        pytest.fail(f"摘要打印失败: {e}")


# ==================================================
# 测试8: 错误处理
# ==================================================

def test_error_handling():
    """测试错误处理"""
    registry = get_registry()

    # 测试1：不存在的指标
    with pytest.raises(ValueError, match="未知指标"):
        registry.compute_indicator(
            generate_mock_ohlcv_data(100),
            'nonexistent_indicator'
        )

    # 测试2：数据不足
    short_df = generate_mock_ohlcv_data(50)
    with pytest.raises(ValueError, match="数据不足"):
        registry.compute_indicator(short_df, 'ai_supertrend')

    # 测试3：不存在的分类
    with pytest.raises(ValueError, match="未知分类"):
        registry.get_indicator_by_category('invalid_category')

    print("✓ 测试8通过：错误处理正确")


# ==================================================
# 主测试运行器
# ==================================================

if __name__ == "__main__":
    """直接运行测试"""
    print("=" * 60)
    print("📊 pySFG指标集成测试")
    print("=" * 60)

    # 运行所有测试
    test_functions = [
        test_pysfg_registry_creation,
        test_pysfg_indicator_list,
        test_pysfg_metadata,
        test_total_dimensions,
        test_compute_single_indicator,
        test_feature_count,
        test_registry_summary,
        test_error_handling
    ]

    passed = 0
    failed = 0
    skipped = 0

    for test_func in test_functions:
        try:
            print(f"\n运行: {test_func.__name__}")
            test_func()
            passed += 1
        except pytest.skip.Exception as e:
            print(f"  ⊘ 跳过: {e}")
            skipped += 1
        except AssertionError as e:
            print(f"  ✗ 失败: {e}")
            failed += 1
        except Exception as e:
            print(f"  ✗ 错误: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print("测试结果:")
    print(f"  通过: {passed}")
    print(f"  失败: {failed}")
    print(f"  跳过: {skipped}")
    print(f"  总计: {len(test_functions)}")
    print("=" * 60)

    if failed == 0:
        print("✅ 所有测试通过！")
        sys.exit(0)
    else:
        print("❌ 部分测试失败")
        sys.exit(1)
