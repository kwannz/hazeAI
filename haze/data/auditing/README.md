# 数据审核系统

全面的数据质量审核、统计分析和可视化报告系统，专为 hazetrade 项目的 89GB JSONL 训练数据设计。

## 功能特性

### 核心模块

1. **ChunkedJSONLLoader** - 大文件分块加载器
   - 流式加载，避免内存溢出
   - 支持分层采样（按币种保持比例）
   - 水库采样算法，适合超大文件

2. **DataQualityAuditor** - 数据质量审核器
   - 特征维度验证（590 维）
   - NaN 模式分析（特征级 + 时序级）
   - 精确和近似重复检测
   - 标签完整性检查
   - 时序一致性验证

3. **StatisticalAnalyzer** - 统计分析引擎
   - 特征统计（均值、标准差、偏度、峰度）
   - IQR 异常值检测
   - 相关性分析（分块计算大矩阵）
   - ADF 平稳性测试
   - 类别不平衡分析

4. **TrainingValidator** - 训练准备验证器
   - 时序数据划分建议（70/15/15）
   - 数据泄漏检测
   - 特征归一化检查
   - MLX 兼容性验证
   - 类别权重计算

5. **AuditVisualizer** - 可视化引擎
   - 标签分布图（按币种）
   - 特征分布直方图（Top-50）
   - 相关性热图
   - NaN 模式热图
   - 异常值箱线图
   - 时序趋势图

6. **ReportGenerator** - 报告生成器
   - Markdown 报告（可读性强）
   - JSON 报告（机器可读）
   - 自动嵌入可视化图片

## 快速开始

### 1. 安装依赖

```bash
pip install matplotlib seaborn scipy statsmodels
```

### 2. 运行审核（10% 采样）

```bash
python scripts/audit_data.py --config configs/audit_config.yaml
```

预计时间：30-45 分钟

### 3. 快速验证（1% 采样）

```bash
python scripts/audit_data.py --config configs/audit_config.yaml --sample-rate 0.01
```

预计时间：5 分钟

### 4. 完整审核（100% 数据）

```bash
python scripts/audit_data.py --config configs/audit_config.yaml --no-sampling
```

预计时间：4-6 小时

## CLI 参数

```bash
python scripts/audit_data.py [选项]

选项：
  --config PATH          配置文件路径（默认：configs/audit_config.yaml）
  --sample-rate FLOAT    采样率 0.0-1.0（覆盖配置）
  --no-sampling          禁用采样，加载完整数据
  --output PATH          输出目录（覆盖配置）
  --no-viz               跳过可视化生成（加快速度）
  --help                 显示帮助信息
```

## 配置文件

编辑 `configs/audit_config.yaml` 自定义审核参数：

```yaml
audit:
  jsonl_path: "data/jsonl/freqtrade_training.jsonl"

  sampling:
    enabled: true
    method: "stratified"  # 或 "random"
    sample_size: 917090   # 10% ≈ 917k 样本
    random_seed: 42

  quality:
    expected_feature_dim: 590
    max_nan_ratio: 0.01
    expected_coins: ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]

  statistics:
    correlation_threshold: 0.95
    outlier_method: "iqr"

  visualization:
    dpi: 300
    figsize: [12, 8]
    top_features: 50
```

## 输出结构

```
reports/data_audit/
├── 20260118_143022/              # 时间戳目录
│   ├── audit_report.md           # 主报告
│   ├── audit_metrics.json        # JSON 指标
│   ├── audit_config_used.yaml    # 配置快照
│   └── visualizations/
│       ├── 01_label_distribution.png
│       ├── 02_feature_distributions.png
│       ├── 03_correlation_heatmap.png
│       ├── 04_nan_patterns.png
│       ├── 05_outlier_boxplots.png
│       └── 06_time_series_trends.png
└── latest -> 20260118_143022/    # 最新报告符号链接
```

## 报告内容

Markdown 报告包含以下章节：

1. **执行摘要**
   - 数据规模、采样策略
   - 质量评分（0-100）
   - 关键发现

2. **数据概览**
   - 总样本数、特征维度
   - 币种数量、时间范围

3. **质量评估**
   - ✅ 维度检查
   - ✅ NaN 比率
   - ✅ 重复检测
   - ✅ 标签完整性
   - ✅ 时序一致性

4. **统计分析**
   - 特征分布（偏度、峰度）
   - 异常值分析
   - 高相关性特征对

5. **训练准备就绪**
   - 数据划分建议
   - MLX 兼容性检查
   - 类别权重计算

6. **可视化图表**
   - 6 张高质量图表（300 DPI）

7. **推荐建议**
   - 类别不平衡处理
   - 特征工程建议
   - 训练优化建议

## Python API 使用

```python
from pathlib import Path
from haze.data.auditing import AuditConfig, AuditOrchestrator

# 加载配置
config = AuditConfig.from_yaml(Path("configs/audit_config.yaml"))

# 自定义配置（可选）
config.sampling.sample_size = 91709  # 1% 采样
config.output.save_visualizations = False

# 运行审核
orchestrator = AuditOrchestrator(config)
results = orchestrator.run_audit()

# 访问结果
print(results["quality"]["nan_patterns"])
print(results["statistics"]["class_imbalance"])
print(results["training"]["mlx_compatibility"])
```

## 性能优化

### M4 Pro Max 优化配置

```yaml
performance:
  num_workers: 16          # 充分利用 16 核心
  chunk_size: 100000       # 每批 100k 样本
  max_memory_gb: 100       # 128GB 内存充足
```

### 批次大小建议

- 1% 采样：< 5 分钟
- 10% 采样：30-45 分钟
- 100% 完整：4-6 小时

### 内存使用

- 1% 采样：~1 GB
- 10% 采样：~10 GB
- 100% 完整：~100 GB（需要分块处理）

## 故障排除

### 问题 1：内存溢出

**症状**：`MemoryError` 或系统卡死

**解决**：
1. 启用采样：`--sample-rate 0.1`
2. 减小批次大小：`performance.chunk_size: 50000`
3. 跳过可视化：`--no-viz`

### 问题 2：采样太慢

**症状**：采样进度条长时间停滞

**解决**：
1. 使用随机采样：`sampling.method: "random"`
2. 减小样本数：`--sample-rate 0.01`

### 问题 3：图表生成失败

**症状**：可视化模块报错

**解决**：
1. 安装缺失依赖：`pip install matplotlib seaborn`
2. 检查特征数量：可能需要调整 `visualization.top_features`
3. 跳过可视化：`--no-viz`

## 与现有工具集成

本审核系统可与以下工具配合使用：

1. **validate_freqtrade_factors.py**
   - 对比验证结果一致性
   - 使用相同的 NaN 比率计算方法

2. **verify_data_integrity.py**
   - 补充 OHLCV 完整性检查
   - 可在审核前运行

3. **generate_freqtrade_jsonl.py**
   - 数据生成后立即运行审核
   - 在训练前验证质量

## 贡献指南

添加新的审核功能：

1. 在相应模块中添加方法（如 `quality_auditor.py`）
2. 在编排器中调用该方法
3. 在报告生成器中格式化输出
4. 更新配置文件和文档

## 许可证

MIT License
