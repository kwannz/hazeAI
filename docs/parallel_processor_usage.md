# ParallelProcessor 使用指南

## 概述

`ParallelProcessor` 是 HazeTrade 项目的通用多进程并行处理模块，针对 M4 Pro Max (16核心) 进行优化，提供高效的任务并行执行能力。

## 核心特性

1. **自动CPU核心分配**：自动为每个进程分配指定数量的CPU核心
2. **队列式任务分发**：大容量队列（默认500）减少进程阻塞
3. **批次处理优化**：支持批次处理（默认50000）减少I/O次数
4. **内存监控与GC**：自动内存管理，避免OOM
5. **进度实时显示**：集成tqdm进度条
6. **异常处理与重试**：自动捕获异常，支持任务失败重试

## 性能参数

### 推荐配置（M4 Pro Max 16核心）

| 场景 | num_processes | cpu_cores_per_process | 总核心 | 说明 |
|------|---------------|----------------------|--------|------|
| 轻量级任务 | 5 | 2 | 10 | 留余量给系统 |
| **标准配置** | **3** | **3** | **9** | **平衡性能与稳定性** |
| 重度计算 | 2 | 6 | 12 | 每进程更多资源 |
| 极限性能 | 4 | 4 | 16 | 满载CPU（风扇高速） |

## 基础用法

### 1. 基本示例

```python
from haze.utils.parallel_processor import ParallelProcessor

# 定义工作函数（必须是顶层函数，不能是lambda）
def process_symbol(symbol_data):
    """处理单个币种的数据"""
    symbol = symbol_data['symbol']
    df = symbol_data['dataframe']

    # 执行耗时计算
    result = compute_indicators(df)

    return {
        'symbol': symbol,
        'result': result,
    }

# 准备任务列表
tasks = [
    {'symbol': 'BTC/USDT:USDT', 'dataframe': btc_df},
    {'symbol': 'ETH/USDT:USDT', 'dataframe': eth_df},
    {'symbol': 'SOL/USDT:USDT', 'dataframe': sol_df},
]

# 创建并行处理器
processor = ParallelProcessor(
    num_processes=3,           # 3个进程
    cpu_cores_per_process=3,   # 每进程3核心
    queue_size=500,            # 队列大小
    batch_size=50000,          # 批次大小
)

# 并行处理
results = processor.process_tasks(
    tasks=tasks,
    worker_func=process_symbol,
    show_progress=True,        # 显示进度条
)

# 查看统计信息
stats = processor.get_stats()
print(f"完成 {stats['completed_tasks']}/{stats['total_tasks']} 任务")
print(f"耗时 {stats['elapsed_time']:.1f}秒，速度 {stats['speed']:.1f} 任务/秒")
```

### 2. 便捷函数 `parallel_map`

类似Python的 `map()`，但并行执行：

```python
from haze.utils.parallel_processor import parallel_map

def calculate_features(candle_data):
    """计算单根K线的特征"""
    return {
        'timestamp': candle_data['timestamp'],
        'features': compute_all_features(candle_data),
    }

# 并行计算（自动处理进程管理）
candles = [...]  # 60万根K线数据
results = parallel_map(
    func=calculate_features,
    tasks=candles,
    num_processes=3,
    cpu_cores_per_process=3,
    show_progress=True,
)
```

### 3. 便捷函数 `parallel_apply`

只执行，不返回结果（适用于副作用操作）：

```python
from haze.utils.parallel_processor import parallel_apply

def save_to_disk(data_chunk):
    """保存数据到磁盘"""
    filename = f"output_{data_chunk['id']}.parquet"
    df = data_chunk['dataframe']
    df.to_parquet(filename)

# 并行保存（无返回值）
data_chunks = [...]
parallel_apply(
    func=save_to_disk,
    tasks=data_chunks,
    num_processes=5,
)
```

## 高级用法

### 1. 自定义进度回调

```python
def my_progress_callback(completed, total, speed):
    """自定义进度回调"""
    percent = (completed / total) * 100
    print(f"进度: {percent:.1f}% ({completed}/{total}), 速度: {speed:.1f} 任务/秒")

processor = ParallelProcessor(num_processes=3)
results = processor.process_tasks(
    tasks=tasks,
    worker_func=my_func,
    progress_callback=my_progress_callback,
    show_progress=False,  # 关闭内置进度条
)
```

### 2. 任务失败重试

```python
processor = ParallelProcessor(
    num_processes=3,
    retry_on_failure=2,  # 失败后重试2次（共3次尝试）
)

results = processor.process_tasks(tasks, worker_func)
```

### 3. 任务超时控制

```python
processor = ParallelProcessor(
    num_processes=3,
    timeout=60.0,  # 单个任务超时60秒
)

results = processor.process_tasks(tasks, worker_func)
```

### 4. 禁用GC（极限性能）

```python
# 如果确定不会内存溢出，可禁用自动GC以提升性能
processor = ParallelProcessor(
    num_processes=3,
    enable_gc=False,  # 禁用自动GC
)
```

## 实际应用场景

### 场景1：多币种数据生成

```python
from haze.utils.parallel_processor import ParallelProcessor
from haze.utils.performance_optimizer import optimize_for_datagen

# 优化系统设置
optimize_for_datagen(cpu_cores=10)

def generate_symbol_data(symbol_config):
    """生成单个币种的训练数据"""
    symbol = symbol_config['symbol']
    timeframes = symbol_config['timeframes']

    # 下载历史数据
    data = download_ohlcv(symbol, timeframes)

    # 计算pySFG指标
    features = calculate_pysfg_features(data)

    # 生成JSONL
    output_file = f"data/train_{symbol.replace('/', '_')}.jsonl"
    save_to_jsonl(features, output_file)

    return {
        'symbol': symbol,
        'rows': len(features),
        'file': output_file,
    }

# 配置任务
symbol_configs = [
    {'symbol': 'BTC/USDT:USDT', 'timeframes': ['5m', '15m', '1h']},
    {'symbol': 'ETH/USDT:USDT', 'timeframes': ['5m', '15m', '1h']},
    {'symbol': 'SOL/USDT:USDT', 'timeframes': ['5m', '15m', '1h']},
]

# 并行生成（3币种 × 3核心 = 9核心）
processor = ParallelProcessor(
    num_processes=3,
    cpu_cores_per_process=3,
    queue_size=100,
)

results = processor.process_tasks(symbol_configs, generate_symbol_data)

# 汇总结果
total_rows = sum(r['rows'] for r in results)
print(f"✓ 生成完成: {total_rows} 行数据")
```

### 场景2：多时间框架并行I/O

```python
def download_timeframe_data(task):
    """下载单个时间框架的数据"""
    symbol = task['symbol']
    timeframe = task['timeframe']

    # 下载数据（I/O密集型）
    df = exchange.fetch_ohlcv(symbol, timeframe, limit=1000)

    # 保存到本地
    filename = f"cache/{symbol}_{timeframe}.parquet"
    pd.DataFrame(df).to_parquet(filename)

    return filename

# 准备任务（3币种 × 4时间框架 = 12任务）
tasks = []
for symbol in ['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT']:
    for tf in ['5m', '15m', '1h', '4h']:
        tasks.append({'symbol': symbol, 'timeframe': tf})

# 并行下载（I/O密集，可用更多进程）
results = parallel_map(
    func=download_timeframe_data,
    tasks=tasks,
    num_processes=6,  # I/O密集型任务可用更多进程
    cpu_cores_per_process=2,
)

print(f"✓ 下载完成: {len(results)} 个文件")
```

### 场景3：MLX训练数据预处理

```python
def preprocess_batch(batch_data):
    """预处理一批训练数据"""
    import numpy as np

    # 特征标准化
    features = np.array(batch_data['features'])
    features_normalized = (features - features.mean()) / features.std()

    # 标签编码
    labels = np.array(batch_data['labels'])
    labels_encoded = encode_labels(labels)

    return {
        'features': features_normalized,
        'labels': labels_encoded,
    }

# 加载原始数据
raw_data = load_jsonl("data/train_raw.jsonl")

# 拆分为批次
batch_size = 10000
batches = [raw_data[i:i+batch_size] for i in range(0, len(raw_data), batch_size)]

# 并行预处理
processed_batches = parallel_map(
    func=preprocess_batch,
    tasks=batches,
    num_processes=4,
    cpu_cores_per_process=3,
)

# 合并结果
all_features = np.concatenate([b['features'] for b in processed_batches])
all_labels = np.concatenate([b['labels'] for b in processed_batches])

print(f"✓ 预处理完成: {len(all_features)} 样本")
```

## 性能调优建议

### 1. 选择合适的进程数

| 任务类型 | 推荐配置 | 原因 |
|----------|----------|------|
| CPU密集型（Numba计算） | 3进程 × 3核心 | 每进程需要足够CPU资源 |
| I/O密集型（网络下载） | 6-8进程 × 1-2核心 | 多进程隐藏I/O延迟 |
| 混合型（计算+I/O） | 3-4进程 × 2-3核心 | 平衡配置 |

### 2. 队列大小（queue_size）

- **小任务（<1秒）**：queue_size=500-1000，减少进程等待
- **大任务（>10秒）**：queue_size=50-100，避免内存占用过高
- **内存密集型**：queue_size=10-50，防止OOM

### 3. 批次大小（batch_size）

- **磁盘I/O**：batch_size=50000-100000，减少写入次数
- **内存操作**：batch_size=10000-50000，平衡内存与性能
- **网络请求**：batch_size=100-1000，避免请求过载

### 4. GC策略

```python
# 内存充足（128GB）：禁用自动GC
processor = ParallelProcessor(enable_gc=False)

# 内存紧张（<32GB）：启用激进GC
processor = ParallelProcessor(enable_gc=True)

# 手动GC（在关键节点）
from haze.utils.performance_optimizer import PerformanceOptimizer
PerformanceOptimizer.aggressive_gc()
```

## 常见问题

### Q1: 为什么worker_func不能是lambda或类方法？

**A:** Python的 `multiprocessing` 要求工作函数必须可pickle（序列化），lambda和类方法无法序列化。

解决方案：
```python
# ❌ 错误：lambda
parallel_map(lambda x: x**2, tasks)

# ✅ 正确：顶层函数
def square(x):
    return x ** 2

parallel_map(square, tasks)
```

### Q2: 为什么CPU占用不到100%？

**A:** 可能原因：
1. **任务太小**：每个任务<1ms，进程开销大于计算时间
2. **I/O瓶颈**：等待磁盘/网络，CPU空闲
3. **GIL限制**：使用纯Python代码（用Numba/Cython加速）
4. **进程数不足**：增加 `num_processes`

### Q3: 内存占用过高怎么办？

**A:** 优化策略：
1. **减小队列大小**：`queue_size=50`
2. **减小批次大小**：`batch_size=10000`
3. **启用激进GC**：`enable_gc=True`
4. **减少进程数**：`num_processes=2`

### Q4: 进程卡死不退出？

**A:** 可能原因：
1. **任务函数死循环**：检查 `worker_func` 逻辑
2. **队列堵塞**：增大 `queue_size`
3. **资源竞争**：避免在 `worker_func` 中使用全局锁

解决方案：
```python
# 设置超时
processor = ParallelProcessor(timeout=60.0)
```

## 性能对比

### 单进程 vs 多进程（3进程）

测试场景：计算60万根K线的SuperTrend指标

| 配置 | 耗时 | 速度 | CPU占用 |
|------|------|------|---------|
| 单进程 | 120秒 | 5000样本/秒 | 10% (1核心) |
| 3进程 × 1核心 | 45秒 | 13333样本/秒 | 30% (3核心) |
| 3进程 × 3核心 | 15秒 | 40000样本/秒 | 90% (9核心) |

**结论**：3进程 × 3核心配置实现 **8倍加速**（vs 单进程）

## 最佳实践

1. **使用顶层函数**：避免lambda、类方法、闭包
2. **批次处理**：将小任务合并为批次，减少进程间通信
3. **内存监控**：定期检查内存使用，及时GC
4. **异常处理**：在 `worker_func` 中捕获异常，避免进程崩溃
5. **进度反馈**：启用 `show_progress=True`，实时监控
6. **日志记录**：在 `worker_func` 中使用 `logging`（而非 `print`）

## 总结

`ParallelProcessor` 提供了简单易用的并行处理接口，针对 M4 Pro Max 优化，适用于：
- 数据生成（币种级并行）
- 多时间框架I/O（并行下载）
- 特征计算（Numba并行）
- 模型推理（批次并行）

推荐配置：**3进程 × 3核心 = 9核心并行**，平衡性能与稳定性。
