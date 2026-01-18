"""
JSONL数据生成器 - 通用工具模块

提供DataFrame序列化、日志工具等通用功能
"""

from typing import Dict, Any
import pandas as pd
import numpy as np


def serialize_dataframe(df: pd.DataFrame, preserve_timezone: bool = True) -> Dict[str, Any]:
    """
    将DataFrame序列化为可JSON序列化的字典（用于multiprocessing传递）

    Args:
        df: 要序列化的DataFrame
        preserve_timezone: 是否保留时区信息（默认True）

    Returns:
        dict: 包含columns, data, index和可选的timezone信息
    """
    serialized = {
        'columns': df.columns.tolist(),
        'data': df.values.tolist(),
    }

    # 处理索引
    if isinstance(df.index, pd.DatetimeIndex):
        # 保存为Unix纳秒时间戳（避免timezone丢失）
        serialized['index'] = df.index.astype(np.int64).tolist()
        serialized['index_type'] = 'datetime'

        # 保存时区信息
        if preserve_timezone and df.index.tz is not None:
            serialized['timezone'] = str(df.index.tz)
        else:
            serialized['timezone'] = None
    else:
        # 其他索引类型直接转换
        serialized['index'] = df.index.tolist()
        serialized['index_type'] = 'default'
        serialized['timezone'] = None

    return serialized


def deserialize_dataframe(df_dict: Dict[str, Any]) -> pd.DataFrame:
    """
    从字典反序列化DataFrame

    Args:
        df_dict: 由serialize_dataframe生成的字典

    Returns:
        pd.DataFrame: 反序列化的DataFrame
    """
    # 重建DataFrame
    df = pd.DataFrame(
        data=df_dict['data'],
        columns=df_dict['columns']
    )

    # 重建索引
    index_type = df_dict.get('index_type', 'default')

    if index_type == 'datetime':
        # 从Unix纳秒时间戳重建DatetimeIndex
        timezone = df_dict.get('timezone')

        if timezone:
            # 有时区：先创建UTC时间，再转换
            index = pd.to_datetime(df_dict['index'], unit='ns', utc=True)
            if timezone != 'UTC':
                index = index.tz_convert(timezone)
        else:
            # 无时区：直接创建
            index = pd.to_datetime(df_dict['index'], unit='ns')

        df.index = index
    else:
        # 默认索引
        df.index = pd.Index(df_dict['index'])

    return df


def validate_dataframe_shape(
    df: pd.DataFrame,
    expected_rows: int = None,
    expected_cols: int = None,
    name: str = "DataFrame"
) -> bool:
    """
    验证DataFrame的形状

    Args:
        df: 要验证的DataFrame
        expected_rows: 期望的行数（可选）
        expected_cols: 期望的列数（可选）
        name: DataFrame名称（用于错误消息）

    Returns:
        bool: 验证是否通过

    Raises:
        ValueError: 如果形状不匹配
    """
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(
            f"{name}: 行数不匹配。期望 {expected_rows}, 实际 {len(df)}"
        )

    if expected_cols is not None and len(df.columns) != expected_cols:
        raise ValueError(
            f"{name}: 列数不匹配。期望 {expected_cols}, 实际 {len(df.columns)}"
        )

    return True
