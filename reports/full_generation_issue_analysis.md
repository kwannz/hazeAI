# 🐛 全量数据生成失败问题分析

**时间**: 2026-01-18 11:36-11:40
**状态**: 进程运行但输出文件为0字节

---

## 问题现象

### 观察到的症状
1. ✅ 3个worker进程成功启动
2. ✅ 数据加载成功(3币种×12时间框架)
3. ✅ 时间对齐完成(~3M行/币种)
4. ✅ 因子计算完成(42因子×12TF=588维)
5. ⚠️ **日志停在"构建特征矩阵"阶段**
6. ❌ **输出文件保持0字节**
7. ❌ **writer_process未收到任何数据**

### 日志最后状态
```
11:37:52 - ETH: 总特征维度 = 588 (预期588)
11:37:52 - ETH: 构建特征矩阵
11:37:53 - SOL: 总特征维度 = 588 (预期588)
11:37:53 - SOL: 构建特征矩阵
11:37:55 - BTC: 总特征维度 = 588 (预期588)
11:37:55 - BTC: 构建特征矩阵
[之后无日志输出]
```

---

## 问题根因分析

### 怀疑点1: 特征矩阵构建循环卡死
**代码位置**: Line 446-464

**问题**:
```python
for idx in range(n_samples):
    ts = base_df.index[idx].timestamp()
    features = build_feature_vector_for_sample(...)
    
    if features is not None:
        nan_ratio = np.isnan(features).sum() / len(features)
        if nan_ratio > 0.5:
            continue  # ⚠️ 无日志,无进度条
        feature_matrix.append(features)
```

**问题**:
- `n_samples` 在全量模式下 = 3,180,480 (BTC/ETH)
- 循环无进度条,无法知道是否卡死
- 可能内存不足导致append变慢
- 没有中间checkpoint

### 怀疑点2: build_feature_vector_for_sample性能问题
**代码位置**: Line 296-327

**问题**:
```python
def build_feature_vector_for_sample(idx, tf_dicts, timeframes, feature_cols_dict):
    features = []
    for tf in timeframes:  # 12次循环
        df = tf_dicts[tf]
        if idx >= len(df):  # ⚠️ 每次都检查
            return None
        row = df.iloc[idx]  # ⚠️ iloc性能问题
        tf_features = [row[col] for col in feature_cols_dict[tf]]
        features.extend(tf_features)
    return np.array(features, dtype=np.float32)
```

**性能问题**:
- 被调用3,180,480次(每个样本)
- `df.iloc[idx]` 性能差于索引访问
- 重复检查`idx >= len(df)`
- 列表append+extend效率低

### 怀疑点3: 内存爆炸导致GC频繁
**问题**:
- `feature_matrix` 是Python list
- 3,180,480行 × 588维 × 4字节 ≈ 7.5GB
- Python list overhead额外+50%
- 可能触发频繁GC,导致卡死

### 怀疑点4: 队列未收到数据
**问题**:
- writer_process日志无输出
- 可能worker进程崩溃但未报错
- 可能队列满但无法put

---

## 修复方案

### 方案1: 添加进度条和详细日志
```python
from tqdm import tqdm

for idx in tqdm(range(n_samples), desc=f"{pair} 构建特征"):
    # ... existing code ...
    if idx % 10000 == 0:
        logger.info(f"{pair}: 已处理 {idx}/{n_samples} ({idx/n_samples*100:.1f}%)")
```

### 方案2: 优化build_feature_vector_for_sample
```python
# 预先验证长度
min_len = min(len(tf_dicts[tf]) for tf in timeframes)
n_samples = min(n_samples, min_len)

# 使用.values直接访问
def build_feature_vector_for_sample_fast(idx, tf_values_dict, feature_indices):
    features = []
    for tf in timeframes:
        values = tf_values_dict[tf][idx, feature_indices[tf]]
        features.extend(values)
    return np.array(features, dtype=np.float32)
```

### 方案3: 分批处理避免内存爆炸
```python
batch_size = 100000
for batch_start in range(0, n_samples, batch_size):
    batch_end = min(batch_start + batch_size, n_samples)
    batch_features = []
    
    for idx in tqdm(range(batch_start, batch_end)):
        # ... build features ...
        batch_features.append(features)
    
    # 批量处理
    batch_array = np.array(batch_features)
    # ... normalize and create records ...
    del batch_features, batch_array
    gc.collect()
```

### 方案4: 添加超时和健康检查
```python
import signal

def timeout_handler(signum, frame):
    raise TimeoutError("特征构建超时")

signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(3600)  # 1小时超时

try:
    # ... build features ...
finally:
    signal.alarm(0)
```

---

## 优先级

| 优先级 | 修复项 | 预期效果 |
|--------|--------|----------|
| P0 | 添加进度条和日志 | 诊断当前卡住的位置 |
| P0 | 异常捕获和错误日志 | 避免静默失败 |
| P1 | 分批处理 | 避免内存爆炸 |
| P1 | 优化特征提取性能 | 加速3M次循环 |
| P2 | 添加checkpoint | 支持断点续传 |

---

**下一步**: Agent正在实施修复方案
