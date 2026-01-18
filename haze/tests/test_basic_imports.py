"""
基础导入测试

验证 Haze 核心模块可以正确导入
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def test_adapter_import():
    """测试指标适配器导入"""
    try:
        from haze.indicators.adapter import IndicatorAdapter
        print("✓ IndicatorAdapter 导入成功")
        return True
    except Exception as e:
        print(f"✗ IndicatorAdapter 导入失败: {e}")
        return False


def test_utils_import():
    """测试工具模块导入"""
    try:
        from haze.utils.logger import setup_logger, PerformanceMonitor
        from haze.utils.validator import DataFrameValidator, ConfigValidator
        print("✓ Utils 模块导入成功")
        return True
    except Exception as e:
        print(f"✗ Utils 模块导入失败: {e}")
        return False


def test_pysfg_import():
    """测试 pySFG 指标导入"""
    try:
        sys.path.insert(0, str(project_root / 'pySFG' / 'sfg_auto_trading'))
        from indicators.ai_supertrend import AISuperTrend
        from indicators.market_structure_fvg import MarketStructureFVG
        from indicators.pd_array_breaker import PDArrayBreaker
        print("✓ pySFG 指标导入成功")
        return True
    except Exception as e:
        print(f"✗ pySFG 指标导入失败: {e}")
        return False


def test_config_validity():
    """测试配置文件有效性"""
    import json

    try:
        # 测试主配置
        config_path = project_root / 'haze' / 'config' / 'config.haze.json'
        with open(config_path, 'r') as f:
            config = json.load(f)

        assert 'exchange' in config
        assert 'timeframe' in config
        assert config['timeframe'] == '5m'
        print("✓ config.haze.json 有效")

        # 测试 Bitget 配置
        bitget_config_path = project_root / 'haze' / 'config' / 'config.bitget.testnet.json'
        with open(bitget_config_path, 'r') as f:
            bitget_config = json.load(f)

        assert bitget_config['exchange']['name'] == 'bitget'
        assert bitget_config['exchange']['sandbox'] == True
        print("✓ config.bitget.testnet.json 有效")

        return True
    except Exception as e:
        print(f"✗ 配置文件验证失败: {e}")
        return False


def test_strategy_syntax():
    """测试策略文件语法"""
    import ast

    try:
        strategy_path = project_root / 'haze' / 'strategy' / 'haze_strategy.py'
        with open(strategy_path, 'r') as f:
            code = f.read()

        # 检查语法
        ast.parse(code)

        # 检查关键方法存在
        assert 'def populate_indicators' in code
        assert 'def populate_entry_trend' in code
        assert 'def populate_exit_trend' in code
        assert 'def custom_stoploss' in code

        print("✓ haze_strategy.py 语法正确")
        return True
    except SyntaxError as e:
        print(f"✗ 策略文件语法错误: {e}")
        return False
    except Exception as e:
        print(f"✗ 策略文件验证失败: {e}")
        return False


def main():
    """运行所有测试"""
    print("=" * 60)
    print("Haze 基础导入测试")
    print("=" * 60)
    print()

    results = []

    # 运行测试
    results.append(("Adapter导入", test_adapter_import()))
    results.append(("Utils导入", test_utils_import()))
    results.append(("pySFG导入", test_pysfg_import()))
    results.append(("配置文件", test_config_validity()))
    results.append(("策略语法", test_strategy_syntax()))

    # 汇总结果
    print()
    print("=" * 60)
    print("测试汇总")
    print("=" * 60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for name, result in results:
        status = "✓ 通过" if result else "✗ 失败"
        print(f"{name:20s} {status}")

    print()
    print(f"通过: {passed}/{total} ({passed/total*100:.1f}%)")

    if passed == total:
        print("\n🎉 所有测试通过！")
        return 0
    else:
        print(f"\n⚠️  {total - passed} 个测试失败")
        return 1


if __name__ == '__main__':
    exit(main())
