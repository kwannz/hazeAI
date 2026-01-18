"""
JSONL数据生成器 - JSONL写入模块

负责将处理好的特征数据写入JSONL格式文件
"""

import json
import logging
from pathlib import Path
from typing import List, Dict

import pandas as pd


logger = logging.getLogger(__name__)


class JSONLWriter:
    """
    JSONL写入器

    将DataFrame格式的特征数据转换为JSONL格式并写入文件
    """

    def __init__(self, output_path: Path):
        """
        初始化JSONL写入器

        Args:
            output_path: 输出文件路径
        """
        self.output_path = Path(output_path)

    def dataframe_to_jsonl_records(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        metadata_cols: List[str] = ['timestamp', 'coin_id']
    ) -> List[Dict]:
        """
        将DataFrame转换为JSONL记录列表

        Args:
            df: 包含所有特征和标签的DataFrame
            feature_cols: 特征列名列表（120个指标特征）
            metadata_cols: 元数据列名列表（默认：['timestamp', 'coin_id']）

        Returns:
            List[Dict]: JSONL记录列表，每条记录格式：
                {
                    "input_features": [timestamp, coin_id, feat1, feat2, ..., feat120],
                    "target_direction": int (-1/0/1),
                    "target_return": float
                }
        """
        required_cols = metadata_cols + feature_cols + ['target_direction', 'target_return']
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame缺少必需列: {missing_cols}")

        records = []

        for _, row in df.iterrows():
            # 构建input_features列表：[timestamp, coin_id, feat1, ..., feat120]
            input_features = []

            # 1. 添加元数据特征
            for meta_col in metadata_cols:
                input_features.append(float(row[meta_col]))

            # 2. 添加指标特征
            for feat_col in feature_cols:
                input_features.append(float(row[feat_col]))

            # 3. 构建完整记录
            record = {
                "input_features": input_features,
                "target_direction": int(row['target_direction']),
                "target_return": float(row['target_return'])
            }

            records.append(record)

        return records

    def write_jsonl(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        metadata_cols: List[str] = ['timestamp', 'coin_id'],
        append: bool = False
    ) -> int:
        """
        将DataFrame写入JSONL文件

        Args:
            df: 包含所有特征和标签的DataFrame
            feature_cols: 特征列名列表
            metadata_cols: 元数据列名列表
            append: 是否追加模式（默认False，覆盖写入）

        Returns:
            int: 写入的记录数量
        """
        # 转换为JSONL记录
        records = self.dataframe_to_jsonl_records(df, feature_cols, metadata_cols)

        if not records:
            logger.warning("⚠️ 没有记录可写入")
            return 0

        # 确保输出目录存在
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # 写入文件
        mode = 'a' if append else 'w'
        with open(self.output_path, mode, encoding='utf-8') as f:
            for record in records:
                json_line = json.dumps(record, ensure_ascii=False)
                f.write(json_line + '\n')

        logger.info(f"✅ 写入 {len(records)} 条记录到 {self.output_path}")
        return len(records)

    def write_batch_jsonl(
        self,
        records_list: List[List[Dict]],
        append: bool = False
    ) -> int:
        """
        批量写入多个记录列表

        Args:
            records_list: 多个JSONL记录列表
            append: 是否追加模式

        Returns:
            int: 总写入记录数
        """
        # 合并所有记录
        all_records = []
        for records in records_list:
            all_records.extend(records)

        if not all_records:
            logger.warning("⚠️ 没有记录可写入")
            return 0

        # 确保输出目录存在
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # 写入文件
        mode = 'a' if append else 'w'
        with open(self.output_path, mode, encoding='utf-8') as f:
            for record in all_records:
                json_line = json.dumps(record, ensure_ascii=False)
                f.write(json_line + '\n')

        logger.info(f"✅ 批量写入 {len(all_records)} 条记录到 {self.output_path}")
        return len(all_records)

    def write_lag_llama_jsonl(
        self,
        records: List[Dict],
        append: bool = False
    ) -> int:
        """
        写入Lag-Llama时序窗口格式的JSONL文件

        Args:
            records: Lag-Llama格式的JSONL记录列表（已由LagLlamaFormatter生成）
            append: 是否追加模式（默认False，覆盖写入）

        Returns:
            int: 写入的记录数量
        """
        if not records:
            logger.warning("⚠️ 没有记录可写入")
            return 0

        # 确保输出目录存在
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # 写入文件
        mode = 'a' if append else 'w'
        with open(self.output_path, mode, encoding='utf-8') as f:
            for record in records:
                json_line = json.dumps(record, ensure_ascii=False)
                f.write(json_line + '\n')

        logger.info(f"✅ 写入 {len(records)} 条Lag-Llama格式记录到 {self.output_path}")
        return len(records)

    def validate_jsonl(self, sample_size: int = 10) -> bool:
        """
        验证JSONL文件格式正确性

        Args:
            sample_size: 抽样验证的记录数量

        Returns:
            bool: 文件是否有效
        """
        if not self.output_path.exists():
            logger.error(f"❌ 文件不存在: {self.output_path}")
            return False

        try:
            with open(self.output_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if i >= sample_size:
                        break

                    # 尝试解析JSON
                    record = json.loads(line)

                    # 验证必需字段
                    required_fields = ['input_features', 'target_direction', 'target_return']
                    for field in required_fields:
                        if field not in record:
                            logger.error(f"❌ 第 {i+1} 行缺少字段: {field}")
                            return False

                    # 验证input_features长度
                    if not isinstance(record['input_features'], list):
                        logger.error(f"❌ 第 {i+1} 行 input_features 不是列表")
                        return False

                    # 验证target_direction取值
                    if record['target_direction'] not in [-1, 0, 1]:
                        logger.error(f"❌ 第 {i+1} 行 target_direction 值无效: {record['target_direction']}")
                        return False

            logger.info(f"✅ JSONL文件格式验证通过（抽样 {sample_size} 条）")
            return True

        except Exception as e:
            logger.error(f"❌ JSONL文件验证失败: {e}")
            return False

    def get_file_stats(self) -> Dict:
        """
        获取JSONL文件统计信息

        Returns:
            Dict: 包含行数、文件大小等信息的字典
        """
        if not self.output_path.exists():
            return {"exists": False}

        line_count = 0
        with open(self.output_path, 'r', encoding='utf-8') as f:
            for _ in f:
                line_count += 1

        file_size_mb = self.output_path.stat().st_size / (1024 * 1024)

        return {
            "exists": True,
            "path": str(self.output_path),
            "line_count": line_count,
            "file_size_mb": round(file_size_mb, 2)
        }
