# ParallelProcessor 模块说明

## 文件位置
- **模块文件**: `/Users/zhaoleon/Downloads/hazetrade/haze/utils/parallel_processor.py`
- **测试文件**: `/Users/zhaoleon/Downloads/hazetrade/tests/test_parallel_processor.py`
- **使用文档**: `/Users/zhaoleon/Downloads/hazetrade/docs/parallel_processor_usage.md`

## 模块概览

`ParallelProcessor` 是 HazeTrade 项目的通用多进程并行处理模块，专为 M4 Pro Max (16核心) 硬件环境优化。

### 核心功能

1. **自动CPU核心分配**
   - 自动为每个进程分配指定数量的CPU核心
   - 通过环境变量设置CPU亲和性（macOS优化）
   - 总核心数自动检查（防止超配）

2. **队列式任务分发**
   - 大容量队列（默认500）减少进程阻塞
   - 支持批次处理（默认50000）减少I/O次数
   - 任务自动分发到工作进程

3. **内存监控与GC管理**
   - 集成 `PerformanceOptimizer` 进行内存管理
   - 定期自动GC（可配置间隔）
   - 内存使用监控（需psutil）

4. **进度聚合功能**
   - 集成tqdm进度条（实时显示）
   - 支持自定义进度回调函数
   - 速度统计（任务/秒）

5. **异常处理与重试**
   - 自动捕获任务异常
   - 支持任务失败重试（可配置次数）
   - 失败任务详细日志记录

6. **超时控制**
   - 单个任务超时控制（可选）
   - 进程自动终止（防止死锁）

## 导出接口

### 类
- `ParallelProcessor`: 主处理器类

### 便捷函数
- `parallel_map(func, tasks, ...)`: 并行map（类似Python的map）
- `parallel_apply(func, tasks, ...)`: 并行apply（只执行，无返回值）

### 导入方式

```python
from haze.utils import ParallelProcessor, parallel_map, parallel_apply

# 或直接导入
from haze.utils.parallel_processor import ParallelProcessor
```

## 使用示例

### 基础用法

```python
from haze.utils import parallel_map

def calculate_features(candle):
    # 计算单根K线的特征
    return compute_supertrend(candle)

# 60万根K线数据
candles = load_ohlcv_data()

# 并行计算（3进程 × 3核心 = 9核心）
results = parallel_map(
    func=calculate_features,
    tasks=candles,
    num_processes=3,
    cpu_cores_per_process=3,
    show_progress=True,
)
```

### 高级用法

```python
from haze.utils import ParallelProcessor

# 创建处理器
processor = ParallelProcessor(
    num_processes=3,
    cpu_cores_per_process=3,
    queue_size=500,
    batch_size=50000,
    enable_gc=True,
    retry_on_failure=2,  # 失败重试2次
    timeout=60.0,        # 单任务超时60秒
)

# 并行处理
results = processor.process_tasks(
    tasks=task_list,
    worker_func=my_worker_function,
    progress_callback=my_callback,  # 可选
    show_progress=True,
)

# 获取统计信息
stats = processor.get_stats()
print(f"完成: {stats['completed_tasks']}/{stats['total_tasks']}")
print(f"速度: {stats['speed']:.1f} 任务/秒")
```

## 推荐配置

### M4 Pro Max (16核心) 推荐配置

| 场景 | num_processes | cpu_cores_per_process | 总核心 |
|------|---------------|----------------------|--------|
| **数据生成（标准）** | 3 | 3 | 9 |
| **I/O密集型** | 6 | 2 | 12 |
| **CPU密集型** | 2 | 6 | 12 |
| **极限性能** | 4 | 4 | 16 |

### 队列与批次配置

| 任务类型 | queue_size | batch_size | 说明 |
|---------|------------|------------|------|
| **小任务（<1秒）** | 500-1000 | 50000-100000 | 减少开销 |
| **中等任务（1-10秒）** | 100-500 | 10000-50000 | 平衡配置 |
| **大任务（>10秒）** | 50-100 | 1000-10000 | 避免内存占用 |

## 测试结果

### 功能测试（全部通过）

- ✅ 基础任务处理（10任务）
- ✅ 便捷函数 parallel_map（20任务）
- ✅ 异常处理（3失败/6成功）
- ✅ 实际应用场景（600根K线，384.7 K线/秒）
- ✅ 空任务列表（边界情况）
- ✅ 单任务（边界情况）
- ✅ 大规模任务（1000任务）

### 性能测试

测试环境：M4 Pro Max, 3进程 × 3核心 = 9核心

| 任务数 | 耗时 | 速度 | 说明 |
|--------|------|------|------|
| 100 | 1.4秒 | 70.7 任务/秒 | 小任务 |
| 600 | 1.6秒 | 384.8 任务/秒 | 中等任务 |
| 1000 | 1.5秒 | 650.1 任务/秒 | 大规模任务 |

**注意**：对于极小任务（<1ms），进程开销可能大于计算时间，导致加速比低于1。建议将小任务合并为批次处理。

## 已知限制

1. **Worker函数必须可pickle**
   - ❌ 不能使用lambda、闭包、类方法
   - ✅ 必须是顶层函数（top-level function）
   - 原因：Python multiprocessing要求序列化函数

2. **小任务性能**
   - 对于单个任务<1ms的场景，进程开销可能导致速度反而降低
   - 解决方案：将小任务合并为批次（batch）

3. **macOS特定**
   - CPU亲和性通过环境变量设置（非硬性绑定）
   - 实际核心调度由操作系统决定

## 应用场景

### 1. 数据生成（币种级并行）

```python
# 3币种 × 3核心/币种 = 9核心
symbols = ['BTC/USDT:USDT', 'ETH/USDT:USDT', 'SOL/USDT:USDT']
results = parallel_map(generate_training_data, symbols, num_processes=3)
```

### 2. 多时间框架I/O

```python
# 并行下载多个时间框架
timeframes = ['5m', '15m', '1h', '4h']
results = parallel_map(download_ohlcv, timeframes, num_processes=4)
```

### 3. 特征计算（Numba并行）

```python
# 60万根K线并行计算特征
candles = load_candles()  # 600000条
results = parallel_map(calculate_pysfg_features, candles, num_processes=3)
```

### 4. MLX训练数据预处理

```python
# 批次预处理
batches = split_into_batches(raw_data, batch_size=10000)
processed = parallel_map(preprocess_batch, batches, num_processes=4)
```

## 集成说明

### 与 PerformanceOptimizer 集成

`ParallelProcessor` 内部自动使用 `PerformanceOptimizer` 进行：
- CPU核心设置
- 激进GC管理
- 系统资源监控（可选，需psutil）

```python
from haze.utils import optimize_for_datagen, ParallelProcessor

# 系统级优化
optimize_for_datagen(cpu_cores=10)

# 并行处理
processor = ParallelProcessor(num_processes=3, enable_gc=True)
results = processor.process_tasks(tasks, worker_func)
```

### 与日志系统集成

模块使用标准Python logging：

```python
import logging

# 配置日志级别
logging.getLogger('haze.utils.parallel_processor').setLevel(logging.INFO)

# 或全局配置
logging.basicConfig(level=logging.INFO)
```

## 故障排查

### 问题1: PicklingError

**错误**: `Can't pickle local object '<lambda>' ...`

**原因**: Worker函数不可序列化（lambda、闭包、类方法）

**解决**:
```python
# ❌ 错误
parallel_map(lambda x: x**2, tasks)

# ✅ 正确
def square(x):
    return x ** 2

parallel_map(square, tasks)
```

### 问题2: 加速比低于1

**原因**: 任务太小（<1ms），进程开销大于计算时间

**解决**: 合并小任务为批次
```python
# 将1000个小任务合并为10个批次
batches = [tasks[i:i+100] for i in range(0, 1000, 100)]

def process_batch(batch):
    return [worker(t) for t in batch]

results = parallel_map(process_batch, batches)
```

### 问题3: 内存占用过高

**解决**:
1. 减小 `queue_size`: `queue_size=50`
2. 减小 `batch_size`: `batch_size=10000`
3. 启用GC: `enable_gc=True`
4. 减少进程数: `num_processes=2`

### 问题4: 进程卡死

**原因**: 任务函数内部死循环或资源竞争

**解决**:
1. 设置超时: `timeout=60.0`
2. 检查worker函数逻辑
3. 避免全局锁

## 性能优化建议

1. **选择合适的进程数**
   - CPU密集型：进程数 ≤ 物理核心数
   - I/O密集型：进程数可超过核心数

2. **批次处理**
   - 将小任务合并为批次
   - 减少进程间通信开销

3. **内存管理**
   - 启用自动GC（`enable_gc=True`）
   - 定期检查内存使用

4. **任务均衡**
   - 确保每个任务耗时相近
   - 避免个别任务成为瓶颈

## 版本历史

- **v1.0** (2026-01-18): 初始版本
  - 基础并行处理功能
  - M4 Pro Max优化
  - 集成PerformanceOptimizer
  - 完整测试套件

## 开发团队

- **作者**: HazeTrade Team
- **创建时间**: 2026-01-18
- **许可**: 项目内部使用

## 相关文档

- 详细使用指南: `/Users/zhaoleon/Downloads/hazetrade/docs/parallel_processor_usage.md`
- 性能优化器: `/Users/zhaoleon/Downloads/hazetrade/haze/utils/performance_optimizer.py`
- 项目架构: `/Users/zhaoleon/Downloads/hazetrade/docs/haze-architecture.md`
