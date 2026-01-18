# 多时间框架数据生成设计文档

## 整体架构变化

### 原版本（单时间框架）
- 输入特征：12维
  - timestamp, coin_id
  - 10个指标（5m时间框架）
- 流程：加载5m → 计算10指标 → 生成JSONL

### 新版本（12时间框架）
- 输入特征：122维
  - timestamp, coin_id
  - 120个指标（12时间框架 × 10指标）
- 流程：加载12个TF → 对齐 → 计算120指标 → 生成JSONL

---

## 关键技术点

### 1. 时间对齐策略
```python
# 基准时间框架：5m（最细粒度）
# 其他时间框架 forward fill 到5m

例如：1h K线 → 填充到12根5m K线
10:00 1h K线 [open=100, close=110]
    → 5m: 10:00, 10:05, 10:10, ..., 10:55 都填充相同值
```

###2. 特征命名规范
```python
格式：{timeframe}_{indicator}

示例：
- 1m_supertrend_dir
- 5m_fvg_dist
- 1h_momentum
- 1d_macd_value
```

### 3. 特征向量结构（122维）
```python
input_features = [
    timestamp,          # 1
    coin_id,            # 1
   # 1m 时间框架（10个指标）
    1m_supertrend_dir,
    1m_fvg_dist,
    1m_momentum,
    1m_pd_level,
    1m_macd_value,
    1m_vol_poc,
    1m_lr_value,
    1m_pivot_signal,
    1m_atr_signal,
    1m_imbalance,
    # 5m 时间框架（10个指标）
    5m_supertrend_dir,
    ...
    # ... 其他10个时间框架
    # 1w 时间框架（10个指标）
    1w_imbalance
]
```

### 4. 数据流程图
```
1. 加载数据
   ├── load_multiple_timeframes(1m, 5m, ..., 1w)
   └── 获得 df_dict = {tf: DataFrame}

2. 时间对齐
   ├── align_timeframes_to_base(df_dict, '5m')
   └── 所有时间框架对齐到5m索引

3. 计算指标（双重循环）
   for timeframe in TIMEFRAMES:      # 12次
       for indicator in INDICATORS:   # 10次
           计算指标 → 提取值 → 命名特征

4. 组合特征
   ├── 合并成result DataFrame
   └── 120列特征 + timestamp + coin_id

5. 计算标签（基于5m时间框架）
   └── target_direction, target_return

6. 特征标准化
   ├── MinMax标准化120个特征
   └── 使用numba加速

7. 生成JSONL
   └── 每行122维特征向量
```

---

## 主要代码变化

### 文件头部
```python
# 新增常量
TIMEFRAMES = ['1m', '5m', ..., '1w']  # 12个
INDICATOR_NAMES = ['ai_supertrend', ...]  # 10个
BASE_TIMEFRAME = '5m'
```

### process_single_pair 函数
```python
# 旧签名
def process_single_pair(args):
    pair, timeframe, datadir, ...

# 新签名（去掉timeframe参数）
def process_single_pair(args):
    pair, datadir, ...  # 使用全局TIMEFRAMES
```

### 核心处理逻辑
```python
# 1. 加载12个时间框架
df_dict = loader.load_multiple_timeframes(pair, TIMEFRAMES, datadir)

# 2. 时间对齐
aligned_dict = align_timeframes_to_base(df_dict, '5m')

# 3. 为每个时间框架计算指标
result = aligned_dict[BASE_TIMEFRAME].copy()

for tf in TIMEFRAMES:
    logger.info(f"计算 {tf} 时间框架的10个指标...")

    # 异步并发计算10个指标
    loop = asyncio.new_event_loop()
    indicator_results = loop.run_until_complete(
        compute_indicators_async(aligned_dict[tf], INDICATOR_NAMES, loop)
    )
    loop.close()

    # 提取并命名特征
    for indicator_name, ind_result in indicator_results:
        feature_name = f"{tf}_{indicator_name}"
        value = extract_indicator_value(indicator_name, ind_result)

        if value is not None:
            result[feature_name] = value
        else:
            result[feature_name] = 0.0  # 默认值

# 4. 计算imbalance（每个时间框架）
for tf in TIMEFRAMES:
    tf_df = aligned_dict[tf]
    volume_ratio = tf_df['volume'].pct_change().fillna(0)
    result[f"{tf}_imbalance"] = volume_ratio.clip(-1, 1)

# 5. 标准化120个特征
feature_cols = []
for tf in TIMEFRAMES:
    for ind in INDICATOR_NAMES:
        feature_cols.append(f"{tf}_{ind}")
    feature_cols.append(f"{tf}_imbalance")

feature_matrix = result[feature_cols].values
scaled_features = minmax_scale_numba(feature_matrix)
result[feature_cols] = scaled_features

# 6. 生成JSONL（122维）
for idx, row in result.iterrows():
    input_features = [
        float(timestamp),
        float(coin_id)
    ]

    # 添加120个指标特征
    for feature_name in feature_cols:
        input_features.append(float(row[feature_name]))

    record = {
        "input_features": input_features,  # 122维
        "target_direction": int(row['target_direction']),
        "target_return": float(row['target_return'])
    }
```

---

## 性能优化

### 1. 内存优化
- 使用 del 及时释放不用的 DataFrame
- 对齐后立即删除原始 df_dict

### 2. 计算优化
- 保持异步并发计算指标
- 对12个时间框架串行处理（避免内存爆炸）
- Numba加速标准化（120维）

### 3. 日志优化
```python
logger.info(f"🔄 {pair}: 处理 {tf} 时间框架 ({i+1}/{len(TIMEFRAMES)})")
logger.info(f"✅ {pair}: {tf} 完成，10个指标已提取")
```

---

## 模型适配变化

### CustomLagLlama 模型需要更新
```python
# 旧模型
CustomLagLlama(input_features=12, ...)

# 新模型
CustomLagLlama(input_features=122, ...)
```

### 训练脚本需要同步更新
```python
# scripts/train_custom_lagllama.py
model = CustomLagLlama(
    input_features=122,  # 122维特征
    hidden_size=256,
    ...
)
```

---

## 预期效果

### 数据质量提升
- ✅ 捕捉多时间尺度信息（1分钟 → 1周）
- ✅ 更丰富的市场上下文
- ✅ 长短期趋势结合

### 性能预期
- 生成时间：10-15分钟（vs 原来3-5分钟）
- 文件大小：约300MB（vs 原来30MB）
- 样本数量：相同（基于5m粒度）

### 训练影响
- 输入维度大10倍：12 → 122
- 训练时间可能增加20-30%
- 模型容量需求增加

---

## 验收检查清单

- [ ] 加载12个时间框架无报错
- [ ] 时间对齐后行数一致（基于5m）
- [ ] 每个时间框架计算10个指标
- [ ] JSONL每行有122个input_features
- [ ] 特征命名正确（1m_supertrend_dir格式）
- [ ] 标准化后特征在[0,1]范围
- [ ] 标签计算基于BASE_TIMEFRAME(5m)
- [ ] 日志清晰显示12个时间框架进度

---

**总结：** 这是一次重大架构升级，从单时间框架（12维）→ 多时间框架（122维），预期能显著提升模型的预测能力，代价是数据生成时间增加2-3倍。
