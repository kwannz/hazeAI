"""
分块 JSONL 加载器

高效处理大型 JSONL 文件（支持 89GB+ 数据），提供流式加载和分层采样功能。
"""

import json
import random
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Dict, Any, Optional, Generator
from collections import defaultdict

import pandas as pd
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn


# Constants
DEFAULT_CHUNK_SIZE = 100000
MAX_FILE_SIZE_GB = 100  # Maximum file size for load_full() in GB
BYTES_PER_GB = 1024 ** 3


class ChunkedJSONLLoader:
    """
    大文件分块加载器

    功能：
    - 流式迭代：避免一次性加载 89GB 到内存
    - 分层采样：按 coin_id 保持比例
    - 快速行计数：使用系统命令
    """

    def __init__(self, jsonl_path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE):
        """
        初始化加载器

        Args:
            jsonl_path: JSONL 文件路径
            chunk_size: 每批加载的样本数
        """
        self.jsonl_path = Path(jsonl_path)
        self.chunk_size = chunk_size
        self._total_lines: Optional[int] = None
        self._file_size_bytes: Optional[int] = None

        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"JSONL 文件不存在: {self.jsonl_path}")

    @contextmanager
    def _create_progress_bar(self, description: str, total: int) -> Generator[tuple, None, None]:
        """Context manager for progress bar to ensure proper cleanup."""
        prog = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        )
        task = prog.add_task(description, total=total)
        prog.start()
        try:
            yield prog, task
        finally:
            prog.stop()

    def count_lines(self) -> int:
        """快速行计数（使用 wc -l）"""
        if self._total_lines is not None:
            return self._total_lines

        try:
            result = subprocess.run(
                ["wc", "-l", str(self.jsonl_path)],
                capture_output=True,
                text=True,
                check=True
            )
            self._total_lines = int(result.stdout.split()[0])
        except Exception as e:
            # 降级到 Python 计数 (with proper file handle cleanup)
            print(f"警告: wc -l 失败，使用 Python 计数: {e}")
            with open(self.jsonl_path, "r") as f:
                self._total_lines = sum(1 for _ in f)

        return self._total_lines

    def get_file_size_bytes(self) -> int:
        """Get file size in bytes (cached)."""
        if self._file_size_bytes is None:
            self._file_size_bytes = self.jsonl_path.stat().st_size
        return self._file_size_bytes

    def iter_chunks(self, progress: bool = True) -> Iterator[pd.DataFrame]:
        """
        流式迭代数据块

        Args:
            progress: 是否显示进度条

        Yields:
            DataFrame: 每批 chunk_size 个样本
        """
        total_lines = self.count_lines()
        chunk_data: List[Dict[str, Any]] = []

        if progress:
            with self._create_progress_bar(f"加载 {self.jsonl_path.name}", total_lines) as (prog, task):
                with open(self.jsonl_path, "r") as f:
                    for i, line in enumerate(f, 1):
                        try:
                            chunk_data.append(json.loads(line))

                            if len(chunk_data) >= self.chunk_size:
                                yield pd.DataFrame(chunk_data)
                                chunk_data = []

                            prog.update(task, completed=i)

                        except json.JSONDecodeError as e:
                            print(f"警告: 行 {i} JSON 解析失败: {e}")
                            continue

                # 处理最后一批数据
                if chunk_data:
                    yield pd.DataFrame(chunk_data)
        else:
            with open(self.jsonl_path, "r") as f:
                for i, line in enumerate(f, 1):
                    try:
                        chunk_data.append(json.loads(line))

                        if len(chunk_data) >= self.chunk_size:
                            yield pd.DataFrame(chunk_data)
                            chunk_data = []

                    except json.JSONDecodeError as e:
                        print(f"警告: 行 {i} JSON 解析失败: {e}")
                        continue

            # 处理最后一批数据
            if chunk_data:
                yield pd.DataFrame(chunk_data)

    def stratified_sample(
        self,
        sample_size: int,
        stratify_column: str = "coin_id",
        random_seed: int = 42,
    ) -> pd.DataFrame:
        """
        分层采样（按 coin_id 保持比例）

        使用水库采样算法（Reservoir Sampling），适合大文件。

        Args:
            sample_size: 目标采样数量
            stratify_column: 分层列名（"coin_id"表示input_features[1]）
            random_seed: 随机种子

        Returns:
            DataFrame: 采样后的数据
        """
        random.seed(random_seed)
        total_lines = self.count_lines()

        # 第一遍：统计每个分层的样本数
        print(f"第 1/2 步: 统计 {stratify_column} 分布...")
        strata_counts = defaultdict(int)

        with open(self.jsonl_path, "r") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    # coin_id在input_features的第二个元素（索引1）
                    if stratify_column == "coin_id" and "input_features" in data:
                        coin_id = int(data["input_features"][1])
                        strata_counts[coin_id] += 1
                    elif stratify_column in data:
                        strata_counts[data[stratify_column]] += 1
                except (json.JSONDecodeError, KeyError, IndexError, ValueError):
                    continue

        # 计算每个分层的采样数量
        total_count = sum(strata_counts.values())
        strata_sample_sizes = {
            stratum: max(1, int(count / total_count * sample_size))
            for stratum, count in strata_counts.items()
        }

        print(f"分层采样目标:")
        for stratum, size in strata_sample_sizes.items():
            print(f"  {stratum}: {size:,} / {strata_counts[stratum]:,}")

        # 第二遍：水库采样
        print(f"\n第 2/2 步: 水库采样 (目标 {sample_size:,} 样本)...")
        reservoirs: Dict[str, List[Dict[str, Any]]] = {stratum: [] for stratum in strata_counts}
        strata_seen: Dict[str, int] = {stratum: 0 for stratum in strata_counts}

        with self._create_progress_bar("采样中", total_lines) as (prog, task):
            with open(self.jsonl_path, "r") as f:
                for i, line in enumerate(f, 1):
                    try:
                        data = json.loads(line)
                        # 从input_features中提取coin_id
                        if stratify_column == "coin_id" and "input_features" in data:
                            stratum = int(data["input_features"][1])
                        elif stratify_column in data:
                            stratum = data[stratify_column]
                        else:
                            continue

                        strata_seen[stratum] += 1

                        reservoir = reservoirs[stratum]
                        target_size = strata_sample_sizes[stratum]

                        if len(reservoir) < target_size:
                            # 水库未满，直接添加
                            reservoir.append(data)
                        else:
                            # 水库已满，概率性替换
                            j = random.randint(1, strata_seen[stratum])
                            if j <= target_size:
                                reservoir[j - 1] = data

                        prog.update(task, completed=i)

                    except (json.JSONDecodeError, KeyError, IndexError, ValueError):
                        continue

        # 合并所有分层的采样结果并展开input_features
        print(f"\n第 3/3 步: 展开特征数组...")
        expanded_data = []

        # 币种名称映射（用于更友好的显示）
        coin_names = {0: "BTC/USDT:USDT", 1: "ETH/USDT:USDT", 2: "SOL/USDT:USDT"}

        total_samples = sum(len(reservoir) for reservoir in reservoirs.values())

        with self._create_progress_bar("展开特征", total_samples) as (prog, task):
            processed = 0
            for stratum, reservoir in reservoirs.items():
                coin_name = coin_names.get(stratum, f"币种_{stratum}")
                print(f"  {coin_name} (ID={stratum}): 采样 {len(reservoir):,} 样本")

                for record in reservoir:
                    # 展开input_features: [timestamp, coin_id, feat1, ..., feat588]
                    features = record["input_features"]
                    row = {
                        "timestamp": features[0],
                        "coin_id": int(features[1]),
                        "target_direction": record["target_direction"],
                        "target_return": record["target_return"],
                    }
                    # 添加特征列
                    for i, feat_val in enumerate(features[2:], start=0):
                        row[f"feature_{i}"] = feat_val

                    expanded_data.append(row)
                    processed += 1
                    prog.update(task, completed=processed)

        df = pd.DataFrame(expanded_data)
        print(f"\n✅ 采样完成: {len(df):,} 样本, {len(df.columns):,} 列 (timestamp + coin_id + {len(df.columns)-4} 特征 + 2 标签)")

        return df

    def random_sample(self, sample_size: int, random_seed: int = 42) -> pd.DataFrame:
        """
        简单随机采样

        Args:
            sample_size: 目标采样数量
            random_seed: 随机种子

        Returns:
            DataFrame: 采样后的数据
        """
        random.seed(random_seed)
        total_lines = self.count_lines()

        # 水库采样
        reservoir: List[Dict[str, Any]] = []

        with self._create_progress_bar(f"随机采样 (目标 {sample_size:,})", total_lines) as (prog, task):
            with open(self.jsonl_path, "r") as f:
                for i, line in enumerate(f, 1):
                    try:
                        data = json.loads(line)

                        if len(reservoir) < sample_size:
                            reservoir.append(data)
                        else:
                            j = random.randint(1, i)
                            if j <= sample_size:
                                reservoir[j - 1] = data

                        prog.update(task, completed=i)

                    except json.JSONDecodeError:
                        continue

        df = pd.DataFrame(reservoir)
        print(f"✅ 采样完成: {len(df):,} 样本")

        return df

    def load_full(self, max_size_gb: float = MAX_FILE_SIZE_GB) -> pd.DataFrame:
        """
        加载完整数据（仅用于小文件或测试）

        Args:
            max_size_gb: 最大允许文件大小（GB），超过此大小将抛出错误

        Returns:
            DataFrame: 完整数据

        Raises:
            MemoryError: 如果文件超过最大大小限制
        """
        file_size_gb = self.get_file_size_bytes() / BYTES_PER_GB

        if file_size_gb > max_size_gb:
            raise MemoryError(
                f"文件大小 ({file_size_gb:.2f} GB) 超过限制 ({max_size_gb} GB)。"
                f"使用 stratified_sample() 或 random_sample() 进行采样加载。"
            )

        print(f"警告: 正在加载完整数据到内存 ({file_size_gb:.2f} GB)...")
        chunks = list(self.iter_chunks(progress=True))

        if not chunks:
            print("警告: 文件为空")
            return pd.DataFrame()

        df = pd.concat(chunks, ignore_index=True)
        print(f"✅ 加载完成: {len(df):,} 样本")
        return df

    def get_metadata(self) -> Dict[str, Any]:
        """获取文件元数据"""
        total_lines = self.count_lines()
        file_size = self.get_file_size_bytes()

        return {
            "file_path": str(self.jsonl_path),
            "file_size_bytes": file_size,
            "file_size_gb": round(file_size / BYTES_PER_GB, 2),
            "total_lines": total_lines,
        }
