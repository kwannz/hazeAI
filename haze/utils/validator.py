"""
Haze 数据验证工具

验证配置、DataFrame、指标参数等
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class DataFrameValidator:
    """
    DataFrame 验证器

    验证 OHLCV 数据完整性和有效性
    """

    REQUIRED_COLUMNS = ['open', 'high', 'low', 'close', 'volume']
    OPTIONAL_COLUMNS = ['date']

    @staticmethod
    def validate_ohlcv(df: pd.DataFrame, raise_on_error: bool = True) -> bool:
        """
        验证 OHLCV DataFrame

        参数：
            df: 待验证的 DataFrame
            raise_on_error: 是否在验证失败时抛出异常

        返回：
            验证是否通过

        抛出：
            ValueError: 如果 raise_on_error=True 且验证失败
        """
        errors = []

        # 检查必需列
        missing_cols = [
            col for col in DataFrameValidator.REQUIRED_COLUMNS
            if col not in df.columns
        ]
        if missing_cols:
            errors.append(f"缺少必需列: {missing_cols}")

        # 检查数据量
        if len(df) == 0:
            errors.append("DataFrame 为空")

        # 检查数值类型
        for col in DataFrameValidator.REQUIRED_COLUMNS:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                errors.append(f"列 '{col}' 不是数值类型")

        # 检查 OHLC 逻辑关系
        if all(col in df.columns for col in ['open', 'high', 'low', 'close']):
            # High >= Low
            if (df['high'] < df['low']).any():
                errors.append("存在 high < low 的无效行")

            # High >= Open, Close
            if ((df['high'] < df['open']) | (df['high'] < df['close'])).any():
                errors.append("存在 high 低于 open/close 的无效行")

            # Low <= Open, Close
            if ((df['low'] > df['open']) | (df['low'] > df['close'])).any():
                errors.append("存在 low 高于 open/close 的无效行")

        # 检查负值
        for col in DataFrameValidator.REQUIRED_COLUMNS:
            if col in df.columns and (df[col] < 0).any():
                errors.append(f"列 '{col}' 存在负值")

        # 检查 NaN 值
        for col in DataFrameValidator.REQUIRED_COLUMNS:
            if col in df.columns and df[col].isna().any():
                nan_count = df[col].isna().sum()
                errors.append(f"列 '{col}' 存在 {nan_count} 个 NaN 值")

        # 检查无穷值
        for col in DataFrameValidator.REQUIRED_COLUMNS:
            if col in df.columns and np.isinf(df[col]).any():
                errors.append(f"列 '{col}' 存在无穷值")

        if errors:
            error_msg = "DataFrame 验证失败:\n" + "\n".join(f"  - {e}" for e in errors)
            if raise_on_error:
                raise ValueError(error_msg)
            else:
                logger.warning(error_msg)
                return False

        return True

    @staticmethod
    def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
        """
        检查数据质量，返回质量报告

        返回：
            {
                'total_rows': int,
                'nan_counts': dict,
                'zero_volume_count': int,
                'price_jumps': list,  # 异常价格跳跃
                'quality_score': float  # 0-1，1为最佳
            }
        """
        report = {
            'total_rows': len(df),
            'nan_counts': {},
            'zero_volume_count': 0,
            'price_jumps': [],
            'quality_score': 1.0
        }

        # NaN 统计
        for col in DataFrameValidator.REQUIRED_COLUMNS:
            if col in df.columns:
                report['nan_counts'][col] = int(df[col].isna().sum())

        # 零成交量
        if 'volume' in df.columns:
            report['zero_volume_count'] = int((df['volume'] == 0).sum())

        # 价格异常跳跃（> 20%）
        if 'close' in df.columns and len(df) > 1:
            price_change_pct = df['close'].pct_change().abs()
            jumps = price_change_pct[price_change_pct > 0.20]
            if len(jumps) > 0:
                report['price_jumps'] = jumps.index.tolist()

        # 计算质量分数
        quality_deductions = 0.0

        # NaN 扣分
        total_nans = sum(report['nan_counts'].values())
        if total_nans > 0:
            quality_deductions += min(0.3, total_nans / len(df) * 2)

        # 零成交量扣分
        if report['zero_volume_count'] > 0:
            quality_deductions += min(0.2, report['zero_volume_count'] / len(df))

        # 价格跳跃扣分
        if len(report['price_jumps']) > 0:
            quality_deductions += min(0.2, len(report['price_jumps']) / len(df) * 10)

        report['quality_score'] = max(0.0, 1.0 - quality_deductions)

        return report


class ConfigValidator:
    """
    配置验证器

    验证 Haze 配置文件的完整性
    """

    REQUIRED_EXCHANGE_KEYS = ['name', 'key', 'secret']
    REQUIRED_STRATEGY_KEYS = ['timeframe', 'stake_currency']

    @staticmethod
    def validate_config(config: Dict[str, Any], raise_on_error: bool = True) -> bool:
        """
        验证配置字典

        参数：
            config: 配置字典
            raise_on_error: 是否在验证失败时抛出异常

        返回：
            验证是否通过
        """
        errors = []

        # 验证交易所配置
        if 'exchange' not in config:
            errors.append("缺少 'exchange' 配置节")
        else:
            exchange_config = config['exchange']
            missing_keys = [
                key for key in ConfigValidator.REQUIRED_EXCHANGE_KEYS
                if key not in exchange_config
            ]
            if missing_keys:
                errors.append(f"exchange 配置缺少: {missing_keys}")

        # 验证策略配置
        missing_strategy = [
            key for key in ConfigValidator.REQUIRED_STRATEGY_KEYS
            if key not in config
        ]
        if missing_strategy:
            errors.append(f"策略配置缺少: {missing_strategy}")

        # 验证风险参数
        if 'stoploss' in config:
            if not isinstance(config['stoploss'], (int, float)):
                errors.append("stoploss 必须是数值类型")
            elif config['stoploss'] >= 0:
                errors.append("stoploss 必须为负值")

        if errors:
            error_msg = "配置验证失败:\n" + "\n".join(f"  - {e}" for e in errors)
            if raise_on_error:
                raise ValueError(error_msg)
            else:
                logger.warning(error_msg)
                return False

        return True


class IndicatorParamsValidator:
    """
    指标参数验证器
    """

    @staticmethod
    def validate_params(params: Dict[str, Any], schema: Dict[str, Dict]) -> bool:
        """
        根据schema验证参数

        参数：
            params: 参数字典
            schema: 参数schema
                {
                    'param_name': {
                        'type': int/float/str/bool,
                        'min': value,  # 可选
                        'max': value,  # 可选
                        'required': True/False
                    }
                }

        返回：
            验证是否通过
        """
        errors = []

        # 检查必需参数
        for param_name, param_schema in schema.items():
            if param_schema.get('required', False):
                if param_name not in params:
                    errors.append(f"缺少必需参数: {param_name}")
                    continue

            # 跳过未提供的可选参数
            if param_name not in params:
                continue

            value = params[param_name]
            expected_type = param_schema.get('type')

            # 类型检查
            if expected_type and not isinstance(value, expected_type):
                errors.append(
                    f"参数 '{param_name}' 类型错误: "
                    f"期望 {expected_type.__name__}, 实际 {type(value).__name__}"
                )
                continue

            # 范围检查
            if 'min' in param_schema:
                if value < param_schema['min']:
                    errors.append(
                        f"参数 '{param_name}' 值 {value} 小于最小值 {param_schema['min']}"
                    )

            if 'max' in param_schema:
                if value > param_schema['max']:
                    errors.append(
                        f"参数 '{param_name}' 值 {value} 大于最大值 {param_schema['max']}"
                    )

        if errors:
            logger.error("参数验证失败:\n" + "\n".join(f"  - {e}" for e in errors))
            return False

        return True
