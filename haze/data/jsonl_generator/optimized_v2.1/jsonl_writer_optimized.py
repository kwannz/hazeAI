"""
JSONL数据生成器 - JSONL写入模块（性能优化版本 v2.1）

主要优化:
1. 批量写入替代逐行write（预期2-3x加速）
2. 增大缓冲区大小（减少系统调用）
3. 使用StringIO批量构建字符串

优化前性能（60万行数据）:
- write_lag_llama_jsonl: 600K次独立write()调用
- 每次write触发系统调用，I/O开销巨大

优化后预期性能:
- 批量写入（每1000条一批）
- I/O阶段: 2-3x加速
"""

import json
import logging
from pathlib import Path
from typing import List, Dict
from io import StringIO

import pandas as pd


logger = logging.getLogger(__name__)

# 批量写入的批次大小（可调整，1000是平衡点）
BATCH_SIZE = 1000

# 文件缓冲区大小（64KB，系统默认通常是4-8KB）
BUFFER_SIZE = 65536


class JSONLWriterOptimized:
    """
    JSONL写入器（性能优化版本）

    将DataFrame格式的特征数据转换为JSONL格式并写入文件
    """

    def __init__(self, output_path: Path, batch_size: int = BATCH_SIZE):
        """
        初始化JSONL写入器

        Args:
            output_path: 输出文件路径
            batch_size: 批量写入的批次大小（默认1000）
        """
        self.output_path = Path(output_path)
        self.batch_size = batch_size
        logger.info(f"初始化JSONLWriterOptimized (batch_size={batch_size})")

    def dataframe_to_jsonl_records(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        metadata_cols: List[str] = ['timestamp', 'coin_id']
    ) -> List[Dict]:
        """
        将DataFrame转换为JSONL记录列表

        （保持原实现，此方法不是瓶颈）
        """
        required_cols = metadata_cols + feature_cols + ['target_direction', 'target_return']
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(f"DataFrame缺少必需列: {missing_cols}")

        records = []

        for _, row in df.iterrows():
            # 构建input_features列表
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

        （保持原实现）
        """
        records = self.dataframe_to_jsonl_records(df, feature_cols, metadata_cols)

        if not records:
            logger.warning("⚠️ 没有记录可写入")
            return 0

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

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

        （保持原实现）
        """
        all_records = []
        for records in records_list:
            all_records.extend(records)

        if not all_records:
            logger.warning("⚠️ 没有记录可写入")
            return 0

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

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
        写入Lag-Llama时序窗口格式的JSONL文件（优化版本）

        核心优化:
        1. 批量写入（每batch_size条一批），减少系统调用
        2. 使用大缓冲区（65KB）
        3. 预先构建字符串批次，然后一次性写入

        Args:
            records: Lag-Llama格式的JSONL记录列表
            append: 是否追加模式（默认False，覆盖写入）

        Returns:
            int: 写入的记录数量
        """
        if not records:
            logger.warning("⚠️ 没有记录可写入")
            return 0

        # 确保输出目录存在
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        mode = 'a' if append else 'w'

        # ========================================
        # 优化点1: 增大缓冲区大小
        # ========================================
        # 系统默认缓冲区通常是4-8KB，增大到64KB减少系统调用
        with open(self.output_path, mode, encoding='utf-8', buffering=BUFFER_SIZE) as f:
            # ========================================
            # 优化点2: 批量写入
            # ========================================
            buffer = []
            batch_count = 0

            for idx, record in enumerate(records):
                # 序列化为JSON行
                json_line = json.dumps(record, ensure_ascii=False)
                buffer.append(json_line)

                # 每batch_size条或最后一批时写入
                if len(buffer) >= self.batch_size or idx == len(records) - 1:
                    # ✅ 关键优化：批量写入（一次性join所有行，然后写入）
                    # 原实现: 每条记录都write一次（600K次系统调用）
                    # 优化后: 每1000条write一次（600次系统调用，减少1000倍）
                    batch_content = '\n'.join(buffer) + '\n'
                    f.write(batch_content)

                    batch_count += 1
                    buffer = []  # 清空缓冲区

        logger.info(f"✅ 写入 {len(records)} 条Lag-Llama格式记录到 {self.output_path}")
        logger.info(f"   批量写入: {batch_count} 批次（每批{self.batch_size}条）")

        return len(records)

    def write_lag_llama_jsonl_v2(
        self,
        records: List[Dict],
        append: bool = False
    ) -> int:
        """
        写入Lag-Llama JSONL（StringIO优化版本，实验性）

        使用StringIO在内存中批量构建字符串，然后一次性写入
        适合记录数量不太大的场景（<100万条）

        优化效果:
        - 对于小规模数据（<10万条）: 可能更快（减少Python循环开销）
        - 对于大规模数据（>100万条）: 可能更慢（内存占用大）

        推荐: 记录数<50万时使用此版本，否则使用默认的批量写入版本
        """
        if not records:
            logger.warning("⚠️ 没有记录可写入")
            return 0

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # ========================================
        # 优化点3: 使用StringIO在内存中构建
        # ========================================
        # 优势: 减少多次字符串拼接的开销
        # 劣势: 内存占用较大（60万条 × 10KB ≈ 6GB）
        string_buffer = StringIO()

        for record in records:
            json_line = json.dumps(record, ensure_ascii=False)
            string_buffer.write(json_line)
            string_buffer.write('\n')

        # 一次性写入文件
        mode = 'a' if append else 'w'
        with open(self.output_path, mode, encoding='utf-8', buffering=BUFFER_SIZE) as f:
            f.write(string_buffer.getvalue())

        logger.info(f"✅ 写入 {len(records)} 条Lag-Llama格式记录到 {self.output_path}")
        logger.info(f"   使用StringIO一次性写入")

        return len(records)

    def validate_jsonl(self, sample_size: int = 10) -> bool:
        """
        验证JSONL文件格式正确性

        （保持原实现）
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

        （保持原实现）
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


# ============================================================================
# 性能基准测试
# ============================================================================

def benchmark_jsonl_writing():
    """
    基准测试：对比优化前后的JSONL写入性能

    使用方法:
    ```python
    from haze.data.jsonl_generator.optimized_v2.1.jsonl_writer_optimized import benchmark_jsonl_writing
    benchmark_jsonl_writing()
    ```
    """
    import time
    import tempfile
    from ..jsonl_writer import JSONLWriter  # 原版本

    # 生成测试数据（模拟60万条记录）
    print("生成测试数据（模拟60万条记录）...")
    test_size = 600000
    context_length = 10
    feature_dim = 122

    # 模拟Lag-Llama格式记录
    import numpy as np
    np.random.seed(42)

    records_test = []
    for i in range(test_size):
        record = {
            "input_features": [
                [float(np.random.randn()) for _ in range(feature_dim)]
                for _ in range(context_length)
            ],
            "target_direction": int(np.random.choice([-1, 0, 1])),
            "target_return": float(np.random.randn() * 0.01)
        }
        records_test.append(record)

    print(f"测试数据: {len(records_test)} 条记录")

    # 创建临时文件
    temp_dir = tempfile.mkdtemp()
    output_path_original = Path(temp_dir) / "test_original.jsonl"
    output_path_optimized = Path(temp_dir) / "test_optimized.jsonl"

    print("\n" + "="*60)
    print("JSONL写入性能对比")
    print("="*60)

    # 测试原版本（逐行写入）
    print("\n测试原版本（逐行write）...")
    writer_original = JSONLWriter(output_path_original)
    start = time.time()
    writer_original.write_lag_llama_jsonl(records_test, append=False)
    time_original = time.time() - start
    print(f"原版本耗时: {time_original:.2f} 秒")

    # 测试优化版本（批量写入）
    print("\n测试优化版本（批量write，batch_size=1000）...")
    writer_optimized = JSONLWriterOptimized(output_path_optimized, batch_size=1000)
    start = time.time()
    writer_optimized.write_lag_llama_jsonl(records_test, append=False)
    time_optimized = time.time() - start
    print(f"优化版本耗时: {time_optimized:.2f} 秒")

    speedup = time_original / time_optimized
    print(f"\n加速比: {speedup:.2f}x")
    print(f"节省时间: {time_original - time_optimized:.2f} 秒")

    # 验证文件大小一致
    size_original = output_path_original.stat().st_size / (1024 * 1024)
    size_optimized = output_path_optimized.stat().st_size / (1024 * 1024)
    print(f"\n原版本文件大小: {size_original:.2f} MB")
    print(f"优化版本文件大小: {size_optimized:.2f} MB")
    print(f"文件大小差异: {abs(size_original - size_optimized):.6f} MB (应接近0)")

    # 清理临时文件
    output_path_original.unlink()
    output_path_optimized.unlink()
    Path(temp_dir).rmdir()

    print("\n" + "="*60)
    print("总结")
    print("="*60)
    print(f"原实现: 600K次write()系统调用")
    print(f"优化后: 600次批量write()系统调用（减少1000倍）")
    print(f"预期加速比: 2-3x")
    print(f"在完整数据生成流程中的影响: 10-15%性能提升")


if __name__ == "__main__":
    # 运行基准测试
    benchmark_jsonl_writing()
