# 数据审核报告
**生成时间**: 2026-01-19 00:03:40
---
## 1. 执行摘要
- **数据规模**: 917,089 样本
- **采样策略**: stratified
- **采样率**: 10.0%
- **质量评分**: 99/100 (✅ 通过)

**关键发现**:
- NaN 比率: 0.00%
- 重复样本: 0
- 类别不平衡比率: 167.35

## 2. 数据概览
- **总样本数**: 917,089
- **文件大小**: 88.89 GB
- **特征维度**: 588
- **币种数量**: 3
- **时间范围**: 1970-01-19 06:17:17.760000 ~ 1970-01-21 11:17:45
- **时间跨度**: 2 天

## 3. 数据质量评估
**维度检查**: ❌
- 预期维度: 590
- 实际维度: 588
- 不一致样本: 0

**NaN 比率**: ✅
- 总体 NaN 比率: 0.00%
- 高 NaN 特征 (>5%): 0

**重复检测**: ✅
- 精确重复: 0
- 近似重复: 0

**标签完整性**: ✅
- 无效标签: 0
- NaN 标签: 0
- 标签分布:
  - -1: 5,415 (0.59%)
  - 0: 906,179 (98.81%)
  - 1: 5,495 (0.60%)

**时序一致性**: ⚠️
- 时间戳单调性: 否

## 4. 统计分析
**异常值分析** (iqr 方法):
- 有异常值的特征: 262
- Top-10 异常值特征:
  - feature_179: 24.18%
  - feature_208: 23.68%
  - feature_178: 23.05%
  - feature_228: 19.53%
  - feature_287: 18.56%
  - feature_44: 16.96%
  - feature_501: 16.10%
  - feature_336: 15.87%
  - feature_130: 15.54%
  - feature_303: 15.38%

**相关性分析**:
- 高相关性对 (>0.95): 14438
- 示例高相关性对:
  - feature_0 ↔ feature_1: 1.000
  - feature_0 ↔ feature_2: 1.000
  - feature_0 ↔ feature_3: 1.000
  - feature_0 ↔ feature_4: 1.000
  - feature_0 ↔ feature_5: 1.000

**类别不平衡分析**:
- 不平衡比率: 167.35
- 推荐类别权重:
  - -1: 167.35
  - 0: 1.00
  - 1: 164.91
- 建议:
  - 严重类别不平衡（比率 > 10）
  - 推荐使用 SMOTE 或 ADASYN 过采样
  - 或使用 Focal Loss / Class Weights
  - 考虑使用 StratifiedKFold 交叉验证


## 5. 训练准备就绪
**数据划分建议** (time 策略):
- 训练集: 641,962 样本
- 验证集: 137,563 样本
- 测试集: 137,563 样本

**MLX 兼容性**: ✅
- 推荐批次大小: 128
- 每轮批次数: 7,165
- 数据内存占用: 2.01 GB

**类别权重**:
```python
class_weights = {-1: 167.35, 0: 1.0, 1: 164.91}
```


## 6. 可视化图表
### Label Distribution

![label_distribution](20260118_232507/visualizations/01_label_distribution.png)

### Feature Distributions

![feature_distributions](20260118_232507/visualizations/02_feature_distributions.png)

### Correlation Heatmap

![correlation_heatmap](20260118_232507/visualizations/03_correlation_heatmap.png)

### Nan Patterns

![nan_patterns](20260118_232507/visualizations/04_nan_patterns.png)

### Outlier Boxplots

![outlier_boxplots](20260118_232507/visualizations/05_outlier_boxplots.png)

### Time Series Trends

![time_series_trends](20260118_232507/visualizations/06_time_series_trends.png)


## 7. 推荐建议
- ⚠️ 严重类别不平衡，建议使用 SMOTE 或 Focal Loss
- ℹ️ 发现较多高相关性特征，考虑 PCA 降维
