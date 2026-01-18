#!/usr/bin/env python3
"""
📋 pySFG数据生成完整性审核脚本

审核内容：
1. 数据下载完整性（8币种 × 13时间框架）
2. 配置文件一致性（pysfg_factors.yaml）
3. OUTPUT_COLUMNS维度一致性（205列/TF）
4. 总维度计算一致性（2,667维）
5. pySFG指标模块可用性

Author: HazeTrade Team
Date: 2026-01-19
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple
import yaml

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from haze.factors.pysfg_registry import (
    OUTPUT_COLUMNS,
    PYSFG_CATEGORIES,
    DEFAULT_PARAMS,
    MIN_BARS_REQUIRED,
    get_registry
)


def check_data_files() -> Tuple[bool, Dict]:
    """
    检查数据文件完整性

    Returns:
        (is_complete, report_dict)
    """
    print("=" * 80)
    print("📁 审核 1/5: 数据文件完整性")
    print("=" * 80)

    config_path = PROJECT_ROOT / 'configs' / 'pysfg_factors.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    pairs = config['pairs']
    timeframes = config['timeframes']
    datadir = Path(config['data']['datadir'])

    report = {
        'total_pairs': len(pairs),
        'total_timeframes': len(timeframes),
        'expected_files': len(pairs) * len(timeframes),
        'found_files': 0,
        'missing_files': []
    }

    print(f"预期币种: {len(pairs)}个")
    print(f"预期时间框架: {len(timeframes)}个")
    print(f"预期文件数: {report['expected_files']}个")
    print()

    for pair in pairs:
        pair_clean = pair.replace('/', '_').replace(':', '_')
        missing_tfs = []

        for tf in timeframes:
            # 检查feather文件（优先检查futures子目录，然后回退到根目录）
            futures_path = datadir / 'futures' / f"{pair_clean}-{tf}-futures.feather"
            fallback_path = datadir / f"{pair_clean}-{tf}.feather"

            if futures_path.exists() or fallback_path.exists():
                report['found_files'] += 1
            else:
                missing_tfs.append(tf)
                report['missing_files'].append(f"{pair} - {tf}")

        if missing_tfs:
            print(f"⚠️  {pair}: 缺失 {len(missing_tfs)} 个TF - {missing_tfs}")
        else:
            print(f"✓ {pair}: 完整 ({len(timeframes)} 个TF)")

    is_complete = len(report['missing_files']) == 0
    coverage = report['found_files'] / report['expected_files'] * 100

    print()
    print(f"{'✅' if is_complete else '❌'} 数据文件覆盖率: {report['found_files']}/{report['expected_files']} ({coverage:.1f}%)")

    if not is_complete:
        print(f"⚠️  缺失文件: {len(report['missing_files'])}个")

    return is_complete, report


def check_config_consistency() -> Tuple[bool, Dict]:
    """
    检查配置文件内部一致性

    Returns:
        (is_consistent, report_dict)
    """
    print()
    print("=" * 80)
    print("⚙️  审核 2/5: 配置文件一致性")
    print("=" * 80)

    config_path = PROJECT_ROOT / 'configs' / 'pysfg_factors.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    report = {
        'pairs': len(config['pairs']),
        'timeframes': len(config['timeframes']),
        'expected_dimensions': config['output']['validation']['expected_dimensions'],
        'enabled_indicators': [],
        'issues': []
    }

    # 检查启用的指标
    for category, cat_config in config['factors'].items():
        if cat_config['enabled']:
            report['enabled_indicators'].extend(cat_config['indicators'])

    print(f"币种数量: {report['pairs']}")
    print(f"时间框架数量: {report['timeframes']}")
    print(f"启用指标数量: {len(report['enabled_indicators'])}")
    print(f"配置的总维度: {report['expected_dimensions']}")
    print()

    # 检查时间框架列表
    expected_tfs = ['1m', '3m', '5m', '15m', '30m', '1h', '2h', '4h', '6h', '12h', '1d', '3d', '1w']
    actual_tfs = config['timeframes']

    if actual_tfs == expected_tfs:
        print(f"✓ 时间框架列表正确: {len(actual_tfs)}个")
    else:
        report['issues'].append("时间框架列表不符合预期")
        print(f"❌ 时间框架列表不一致")
        print(f"   预期: {expected_tfs}")
        print(f"   实际: {actual_tfs}")

    # 检查币种ID映射
    expected_coin_ids = {pair: i for i, pair in enumerate(config['pairs'])}
    actual_coin_ids = config['coin_ids']

    if actual_coin_ids == expected_coin_ids:
        print(f"✓ 币种ID映射正确: {len(actual_coin_ids)}个")
    else:
        report['issues'].append("币种ID映射不一致")
        print(f"❌ 币种ID映射不一致")

    is_consistent = len(report['issues']) == 0
    print()
    print(f"{'✅' if is_consistent else '❌'} 配置文件一致性检查: {'通过' if is_consistent else '失败'}")

    return is_consistent, report


def check_output_columns_consistency() -> Tuple[bool, Dict]:
    """
    检查OUTPUT_COLUMNS维度一致性

    Returns:
        (is_consistent, report_dict)
    """
    print()
    print("=" * 80)
    print("📊 审核 3/5: OUTPUT_COLUMNS维度一致性")
    print("=" * 80)

    report = {
        'total_indicators': len(OUTPUT_COLUMNS),
        'per_indicator_dims': {},
        'total_dims_per_tf': 0,
        'issues': []
    }

    # 预期维度（根据我们的修复）
    expected_dims = {
        'ai_supertrend': 15,
        'ai_momentum_index': 19,
        'atr2_signals': 22,
        'market_structure_fvg': 10,
        'pd_array_breaker': 36,
        'dynamic_macd_ha': 22,
        'linear_regression_zones': 28,
        'volume_algo_profile': 1,
        'pivot_signals': 17,
        'general_parameters': 35
    }

    print(f"指标总数: {report['total_indicators']}")
    print()
    print("各指标维度检查：")

    for indicator, expected_dim in expected_dims.items():
        actual_cols = OUTPUT_COLUMNS.get(indicator, [])
        actual_dim = len(actual_cols)
        report['per_indicator_dims'][indicator] = actual_dim
        report['total_dims_per_tf'] += actual_dim

        status = "✓" if actual_dim == expected_dim else "❌"
        print(f"  {status} {indicator:30s}: {actual_dim:3d}维 (预期{expected_dim:3d}维)")

        if actual_dim != expected_dim:
            report['issues'].append(f"{indicator}: 维度不匹配 ({actual_dim} != {expected_dim})")

    # 分类统计
    print()
    print("分类维度统计：")
    knn_ml_dims = sum(len(OUTPUT_COLUMNS[ind]) for ind in PYSFG_CATEGORIES['knn_ml'])
    ict_dims = sum(len(OUTPUT_COLUMNS[ind]) for ind in PYSFG_CATEGORIES['ict_structure'])
    trad_dims = sum(len(OUTPUT_COLUMNS[ind]) for ind in PYSFG_CATEGORIES['traditional'])

    print(f"  KNN ML类:    {knn_ml_dims}维 (15+19+22, 预期56维)")
    print(f"  ICT结构类:   {ict_dims}维 (10+36, 预期46维)")
    print(f"  传统指标类:  {trad_dims}维 (22+28+1+17+35, 预期103维)")

    expected_total_per_tf = 205
    actual_total_per_tf = report['total_dims_per_tf']

    print()
    print(f"单TF总维度: {actual_total_per_tf}维 (预期{expected_total_per_tf}维)")

    if actual_total_per_tf != expected_total_per_tf:
        report['issues'].append(f"单TF总维度不匹配: {actual_total_per_tf} != {expected_total_per_tf}")

    is_consistent = len(report['issues']) == 0
    print()
    print(f"{'✅' if is_consistent else '❌'} OUTPUT_COLUMNS一致性检查: {'通过' if is_consistent else '失败'}")

    return is_consistent, report


def check_dimension_calculation() -> Tuple[bool, Dict]:
    """
    检查总维度计算一致性

    Returns:
        (is_consistent, report_dict)
    """
    print()
    print("=" * 80)
    print("🔢 审核 4/5: 总维度计算一致性")
    print("=" * 80)

    # 从配置读取
    config_path = PROJECT_ROOT / 'configs' / 'pysfg_factors.yaml'
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    config_expected_dims = config['output']['validation']['expected_dimensions']

    # 从OUTPUT_COLUMNS计算
    single_tf_dims = sum(len(cols) for cols in OUTPUT_COLUMNS.values())
    num_timeframes = len(config['timeframes'])
    metadata_dims = 2  # timestamp + coin_id

    calculated_total_dims = metadata_dims + num_timeframes * single_tf_dims

    report = {
        'metadata_dims': metadata_dims,
        'single_tf_dims': single_tf_dims,
        'num_timeframes': num_timeframes,
        'calculated_total': calculated_total_dims,
        'config_expected': config_expected_dims,
        'match': calculated_total_dims == config_expected_dims
    }

    print(f"元数据维度: {metadata_dims}维 (timestamp + coin_id)")
    print(f"单TF维度: {single_tf_dims}维")
    print(f"时间框架数: {num_timeframes}个")
    print(f"计算公式: {metadata_dims} + {num_timeframes} × {single_tf_dims} = {calculated_total_dims}维")
    print()
    print(f"配置期望维度: {config_expected_dims}维")
    print(f"实际计算维度: {calculated_total_dims}维")

    is_consistent = report['match']
    print()
    print(f"{'✅' if is_consistent else '❌'} 维度计算一致性: {'匹配' if is_consistent else '不匹配'}")

    return is_consistent, report


def check_pysfg_modules() -> Tuple[bool, Dict]:
    """
    检查pySFG指标模块可用性

    Returns:
        (all_available, report_dict)
    """
    print()
    print("=" * 80)
    print("🔌 审核 5/5: pySFG指标模块可用性")
    print("=" * 80)

    report = {
        'total_indicators': 10,
        'available_indicators': [],
        'unavailable_indicators': [],
        'issues': []
    }

    try:
        registry = get_registry()
        all_indicators = registry.list_indicators()

        for indicator in all_indicators:
            try:
                metadata = registry.get_metadata(indicator)
                report['available_indicators'].append(indicator)
                print(f"✓ {indicator:30s}: 可用 (最小K线数={metadata['min_bars']})")
            except Exception as e:
                report['unavailable_indicators'].append(indicator)
                report['issues'].append(f"{indicator}: {str(e)}")
                print(f"❌ {indicator:30s}: 不可用 - {e}")

        all_available = len(report['unavailable_indicators']) == 0

        print()
        print(f"可用指标: {len(report['available_indicators'])}/{report['total_indicators']}")

        if all_available:
            print(f"✅ 所有pySFG指标模块可用")
        else:
            print(f"❌ {len(report['unavailable_indicators'])}个指标不可用")

        return all_available, report

    except Exception as e:
        report['issues'].append(f"Registry初始化失败: {str(e)}")
        print(f"❌ pySFG注册中心初始化失败: {e}")
        return False, report


def main():
    """主审核函数"""
    print()
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "pySFG数据生成完整性审核" + " " * 34 + "║")
    print("╚" + "=" * 78 + "╝")
    print()

    results = {}

    # 执行5项审核
    results['data_files'] = check_data_files()
    results['config'] = check_config_consistency()
    results['output_columns'] = check_output_columns_consistency()
    results['dimensions'] = check_dimension_calculation()
    results['modules'] = check_pysfg_modules()

    # 汇总报告
    print()
    print("=" * 80)
    print("📋 审核汇总报告")
    print("=" * 80)

    all_passed = all(result[0] for result in results.values())

    print()
    print("审核项目结果：")
    print(f"  1. 数据文件完整性:         {'✅ 通过' if results['data_files'][0] else '❌ 失败'}")
    print(f"  2. 配置文件一致性:         {'✅ 通过' if results['config'][0] else '❌ 失败'}")
    print(f"  3. OUTPUT_COLUMNS一致性:   {'✅ 通过' if results['output_columns'][0] else '❌ 失败'}")
    print(f"  4. 总维度计算一致性:       {'✅ 通过' if results['dimensions'][0] else '❌ 失败'}")
    print(f"  5. pySFG模块可用性:        {'✅ 通过' if results['modules'][0] else '❌ 失败'}")

    print()
    print("=" * 80)
    if all_passed:
        print("✅ 所有审核项目通过！pySFG数据生成配置完全一致。")
    else:
        print("❌ 部分审核项目失败，请查看上方详细信息。")
    print("=" * 80)
    print()

    # 详细统计
    print("详细统计：")

    # 数据文件
    data_report = results['data_files'][1]
    print(f"  数据文件: {data_report['found_files']}/{data_report['expected_files']}个 "
          f"({data_report['found_files']/data_report['expected_files']*100:.1f}%)")

    # 维度计算
    dim_report = results['dimensions'][1]
    print(f"  总维度: {dim_report['calculated_total']}维 "
          f"(配置期望{dim_report['config_expected']}维)")
    print(f"    └─ 元数据: {dim_report['metadata_dims']}维")
    print(f"    └─ 特征: {dim_report['num_timeframes']} TF × {dim_report['single_tf_dims']}维 = "
          f"{dim_report['num_timeframes'] * dim_report['single_tf_dims']}维")

    # 指标模块
    module_report = results['modules'][1]
    print(f"  可用指标: {len(module_report['available_indicators'])}/{module_report['total_indicators']}个")

    print()

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
