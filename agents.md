# AGENTS.md — Haze 加密交易系统 AI 代理开发指南

> 专为 Claude Code / Codex Agent 设计的标准化开发文档

---

**文档语言**: 中文 (Simplified Chinese)
**编码格式**: UTF-8
**适用环境**: Claude Code / Codex Agent 开发环境

> 💡 **中文显示说明**: 本文档使用 UTF-8 编码，请确保您的编辑器支持中文显示。如遇到中文乱码，请检查文件编码设置。

---

---

## 🤖 AI Agent 快速开始

Haze 是基于 Freqtrade 的模块化加密货币量化交易系统，支持 AI 增强的 BTC/ETH/SOL 交易策略。

### 核心集成组件

- **pySFG**: Python SFG 指标库 (AI SuperTrend, FVG, PD Array)
- **HazeAI ML Framework**: 统一机器学习框架 (整合 m4promax + 多任务模型)
- **Bitget Testnet**: 沙盒安全测试环境
- **Glue Engineering**: 插件化模块解耦架构

---

## 🧠 HazeAI ML 架构 (统一机器学习框架)

### 架构概览

HazeAI 是 Haze 系统的统一机器学习框架，整合了两个核心模块：

```
HazeAI ML Framework
├── m4promax (传统ML模块)
│   ├── 基于树模型: LightGBM, XGBoost, RandomForest
│   ├── 自研芯片指令集支持: m4promax 加速器
│   ├── 推理后端: TensorRT, ONNX, TorchScript
│   └── 单一任务学习: 分类 OR 回归
│
└── MultiTimeframe MultiTask (深度学习模块 - 新架构)
    ├── 基于 PyTorch: 深度神经网络
    ├── 多时间框架融合: 1m~3d (12个时间框架)
    ├── 多头注意力机制: 学习时间框架重要性
    ├── 多任务联合学习: 方向分类 + 收益率回归
    ├── 硬件加速: Apple MPS / CUDA / CPU
    └── 模型集成: Stacking (MLP + XGBoost + RandomForest)
```

### 模块对比

| 特性 | m4promax | MultiTimeframe MultiTask |
|------|----------|--------------------------|
| **模型类型** | 树模型 (XGBoost, LightGBM, RF) | 深度神经网络 (PyTorch) |
| **任务类型** | 单任务 (分类 OR 回归) | 多任务 (分类 AND 回归) |
| **时间框架** | 单一时间框架 | 多时间框架融合 (1m~3d) |
| **特征处理** | 手工特征工程 (50+特征) | 自动特征学习 (Attention) |
| **硬件加速** | m4promax芯片 + TensorRT | Apple MPS / CUDA |
| **训练速度** | 快 (~10分钟/模型) | 中等 (~30分钟/模型) |
| **可解释性** | 高 (SHAP值) | 中等 (注意力权重) |
| **适用场景** | 快速迭代，线性特征 | 复杂模式，时序依赖 |

### 统一接口设计

#### 1. 训练接口

**m4promax 训练**:
```python
from haze.models.m4promax import M4ProMaxTrainer

trainer = M4ProMaxTrainer(
    features=["ai_supertrend", "fvg_gap", "pd_bias"],
    label="future_return_3h",
    model_type="xgboost",          # 或 "lightgbm", "random_forest"
    accelerator="m4promax",         # 硬件加速器
    backend="trt",                  # TensorRT后端
    distributed=True                # 分布式训练
)

trainer.train(df, save_path="models/m4promax_xgb.model")
```

**MultiTimeframe 训练**:
```python
# CLI 方式（推荐）
python scripts/train_multitask_ensemble.py \
    --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
    --timeframes 1m 5m 15m 1h 4h 1d \
    --epochs 100 \
    --batch-size 512 \
    --alpha 0.6 --beta 0.4 \
    --output-dir haze_models/multitask_ensemble

# Python API 方式
from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader
from haze.models.pytorch_multitask import MultiTaskEnsemble, PyTorchEnsembleTrainer

# 1. 加载多时间框架数据
loader = MultiTimeframeDataLoader()
dataset = loader.build_multi_tf_dataset(
    pairs=["BTC/USDT:USDT"],
    timeframes=["1m", "5m", "15m", "1h"],
    datadir=Path("user_data/data/binance"),
)

# 2. 初始化模型
model = MultiTaskEnsemble(
    n_timeframes=4,
    n_features=50,
    hidden_dims=[256, 128, 64],
    dropout=0.2,
    use_attention=True,
    n_heads=5
)

# 3. 训练
trainer = PyTorchEnsembleTrainer(model, learning_rate=1e-3, device="auto")
history = trainer.fit(train_loader, val_loader, epochs=100)
```

#### 2. 推理接口

**统一推理调用** (在策略中):
```python
from haze.strategy.haze_strategy import HazeStrategy

class MyStrategy(HazeStrategy):
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        # 方式1: 使用 m4promax 模型
        if self.config.get('use_m4promax', False):
            pred_df = self.m4promax_predictor.predict(dataframe)
            dataframe['ml_signal'] = pred_df['prediction']

        # 方式2: 使用 MultiTimeframe 模型
        elif self.config.get('use_multitask', False):
            pred_dict = self.multitask_predictor.predict(dataframe)
            dataframe['direction_pred'] = pred_dict['direction']
            dataframe['return_pred'] = pred_dict['return']

        return dataframe
```

### 数据要求

#### 历史数据完整性要求 (2020-2026)

**⚠️ 重要**: 所有ML模型训练都需要完整的历史数据以确保模型泛化能力和稳定性。

**数据时间范围**:
- **起始日期**: 2020-01-01
- **结束日期**: 2026-01-17（当前）
- **总时长**: 约6年完整历史数据

**交易对要求**:
- `BTC/USDT:USDT` (比特币)
- `ETH/USDT:USDT` (以太坊)
- `SOL/USDT:USDT` (Solana，注意：2020年中上线)

**时间框架要求** (12个):
```python
REQUIRED_TIMEFRAMES = [
    '1m',   # 1分钟  - 高频信号检测
    '3m',   # 3分钟  - 噪声过滤
    '5m',   # 5分钟  - 主要交易周期
    '15m',  # 15分钟 - 趋势确认
    '30m',  # 30分钟 - 中期趋势
    '1h',   # 1小时  - 关键支撑/阻力
    '2h',   # 2小时  - 波段交易
    '4h',   # 4小时  - 日内趋势
    '6h',   # 6小时  - 多时间框架分析
    '12h',  # 12小时 - 长期趋势
    '1d',   # 1天    - 宏观趋势
    '3d',   # 3天    - 超长期模式
]
```

**数据下载命令**:
```bash
# 使用 freqtrade 下载完整历史数据
freqtrade download-data \
    --exchange binance \
    --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
    --timeframes 1m 3m 5m 15m 30m 1h 2h 4h 6h 12h 1d 3d \
    --timerange 20200101-20260117 \
    --trading-mode futures \
    --datadir user_data/data/binance \
    --erase  # 重新下载以确保完整性
```

**数据验证**:
```bash
# 运行数据完整性验证脚本
python scripts/verify_data_integrity.py

# 预期输出：
# - 36个数据文件（3交易对 × 12时间框架）
# - BTC 1m: ~3,153,600 行（6年 × 365天 × 24小时 × 60分钟）
# - BTC 1d: ~2,190 行（6年 × 365天）
# - 数据完整性报告：data_integrity_report.json
```

**存储要求**:
- **磁盘空间**: 约20-30 GB（所有时间框架和交易对）
- **数据格式**: Feather (Apache Arrow) - 高效压缩和读取
- **数据路径**: `user_data/data/binance/futures/`

---

#### m4promax 模块数据要求
- **最小数据量**: 2000 bar (除12h+时间周期外)
- **特征数量**: 50+ (OHLCV + 指标衍生)
- **数据格式**: pandas DataFrame
- **标签类型**: 二分类 (0/1) 或连续值

#### MultiTimeframe MultiTask 模块数据要求
- **最小数据量**: 每个时间框架 2000 bar
- **时间框架**: 1-12个 (推荐: 1m, 5m, 15m, 1h, 4h, 1d)
- **特征数量**: 50 (自动从OHLCV计算)
- **数据格式**: 3D numpy array (n_samples, n_timeframes, n_features)
- **标签类型**: 双任务
  - 方向: 二分类 (0=下跌/中性, 1=上涨)
  - 收益: 连续值 (未来N小时收益率)

### 特征工程

#### m4promax 特征 (50+)
```python
from haze.indicators.feature_selector import get_core_feature_names

core_features = get_core_feature_names()  # 返回50个核心特征

# 特征类别:
# - 基线特征 (8): ret_1, vol_48, volume_z_48, trend_strength...
# - AI SuperTrend (6): ai_st_direction, ai_st_knn_prediction...
# - Market Structure (5): ms_bos, ms_choch, ms_fvg_bullish...
# - PD Array (6): pd_bullish_breaker, pd_sign_up...
# - Dynamic MACD (5): macd_hist, macd_zero_cross_up...
# - ATR2 Signals (5): atr2_buy_signal, atr2_up_trend...
# - Pivot Signals (4): pivot_buy_signal, pivot_longtrade...
# - AI Momentum (4): ai_mom_knn, ai_mom_overbought...
# - Linear Regression (2): linreg_slope, linreg_supply_zone
# - General Parameters (3): gp_in_wiggle_zone, gp_long_entry_dist
# - 多时间框架 (2): tf_1h_ai_st_direction, tf_4h_ai_st_direction
```

#### MultiTimeframe 特征 (50)
```python
from haze.data.multi_timeframe_loader import MultiTimeframeDataLoader

# 自动计算的50个特征:
# - 收益率 (5): ret_1, ret_3, ret_6, ret_12, ret_24
# - 波动率 (4): vol_12, vol_24, vol_48, vol_96
# - 成交量 (3): volume_ma_24, volume_z_24, volume_z_48
# - 动量 (3): mom_12, mom_24, mom_48
# - OHLC比率 (3): hl_ratio, co_ratio, body_ratio
# - 移动平均 (4): ma_12, ma_24, ma_48, ma_96
# - 价格相对MA (3): price_to_ma12, price_to_ma24, price_to_ma48
# - 滚动极值 (4): max_48, min_48, price_to_max48, price_to_min48
# - RSI (1): rsi_14
# - VPT (2): vpt, vpt_z_48
# - 额外特征 (10): high_low_range, range_ma_24, range_z_24...
# - MACD (5): ema_12, ema_26, macd, macd_signal, macd_hist
# - ATR (1): atr_14
```

### 模型性能对比

#### m4promax (XGBoost)
```
训练时间: ~10分钟 (单币种, 10万样本)
推理速度: <5ms/预测
准确率: 55-65% (分类)
Sharpe Ratio: 1.2-1.8
最大回撤: -12% ~ -18%
```

#### MultiTimeframe MultiTask (PyTorch)
```
训练时间: ~30分钟 (单币种, 10万样本, 6个时间框架)
推理速度: <10ms/预测
准确率: 60-70% (方向分类)
RMSE: 0.01-0.02 (收益率回归)
Sharpe Ratio: 1.5-2.2 (目标)
最大回撤: -10% ~ -15% (目标)
```

### 使用建议

#### 何时使用 m4promax
✅ **推荐场景**:
- 快速原型开发和迭代
- 特征工程为主的策略
- 需要模型可解释性
- 单一时间框架交易
- 有限的训练数据 (<10万样本)

#### 何时使用 MultiTimeframe MultiTask
✅ **推荐场景**:
- 多时间框架协同分析
- 需要同时预测方向和幅度
- 复杂的时序模式识别
- 充足的训练数据 (>10万样本)
- 追求更高的预测准确率

### 模型集成策略 (Ensemble)

**未来计划: 组合两种模型的优势**
```python
# Stacking Ensemble (计划中)
class HazeAIEnsemble:
    """
    第一层:
    - m4promax XGBoost → 概率输出
    - m4promax RandomForest → 概率输出
    - MultiTask PyTorch → 方向概率 + 收益预测

    第二层 (Meta-Learner):
    - 输入: [xgb_prob, rf_prob, pytorch_direction, pytorch_return]
    - 输出: final_signal [0-1]
    """
    pass
```

### 配置文件示例

**config.haze.json** (切换模型):
```json
{
    "hazeai": {
        "mode": "multitask",  // "m4promax" 或 "multitask"

        // m4promax 配置
        "m4promax": {
            "model_path": "haze_models/m4promax_xgb.model",
            "accelerator": "m4promax",
            "backend": "trt"
        },

        // MultiTimeframe 配置
        "multitask": {
            "model_path": "haze_models/multitask_ensemble/model.pt",
            "timeframes": ["1m", "5m", "15m", "1h", "4h", "1d"],
            "device": "auto",  // "cpu", "cuda", "mps"
            "direction_threshold": 0.55,
            "return_threshold": 0.001
        }
    }
}
```

---

---

## 📋 Agent 开发约定

### 🔧 代码规范 (Glue Coding)

**禁止操作:**
- 重写底层库代码
- 直接使用 ccxt 低层 API
- 在策略中直接计算指标

**必须遵守:**
- 仅调用 pySFG + Freqtrade 公共 API
- 通过 `populate_*()` 函数注册策略逻辑
- 指标封装为独立模块
- ML 模型通过 `self.freqai_info["trained_model"]` 调用
- **每个指标至少需要 2000 bar K线数据进行计算**（除了12h+时间周期外）

### 📂 标准文件结构

```
haze/
├── strategies/sfg_strategy.py        # 策略主类 (IStrategy)
├── sfg/indicators/                   # pySFG 指标模块
├── sfg/m4promax/                     # ML 模型接口
└── config.json                       # 启动配置
```

---

## 🚀 Agent 任务模板

### 指标开发任务

```markdown
请使用 Claude Code Agent 为 haze 策略编写一个新指标模块 `{indicator_name}`：

**输入:** DataFrame 包含 {required_columns}
**输出:** 新增列 `{output_column}` 表示 {description} [range]

**约束要求:**
- 使用 `{technical_library}` 工具
- 封装为 pySFG 模块
- 使用 Pandas 向量化操作
- 避免未来数据泄露

**验证要求:**
- 添加单元测试 `test_{indicator_name}.py`
- 验证输入类型和输出范围
```

### 模型训练任务

```markdown
请为 haze 系统构建 m4promax 模型训练任务：

**训练目标:** {prediction_target} ({classification|regression})
**特征列表:** {feature_list}
**模型配置:** {model_type} + {acceleration_backend}
**硬件配置:** {accelerator_type}, {distributed_training}

**输出路径:** models/{model_filename}
```

---

## 🔌 API 接口规范

### 指标调用

```python
from haze.indicators.{module} import {indicator_function}

# 在策略的 populate_indicators() 中调用
def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
    dataframe = self.sfg_indicators.{indicator_name}(dataframe)
    return dataframe
```

### 模型推理

```python
from haze.models.m4_pipeline import predict

# 在 populate_entry_trend() 中调用
def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
    pred_df = self.freqai_info["trained_model"].predict(dataframe)
    dataframe['ml_signal'] = pred_df['prediction']
    return dataframe
```

### 模型训练

```python
from haze.models.m4promax import M4ProMaxTrainer

trainer = M4ProMaxTrainer(
    features=["ai_supertrend", "fvg_gap", "pd_bias"],
    label="future_return_3h",
    model_type="xgboost",
    accelerator="m4promax",
    backend="trt",
    distributed=True
)

trainer.train(df, save_path="models/btc_3h_xgb_trt.model")
```

---

## ⚙️ 配置模板

### m4promax 训练配置 (YAML)

```yaml
accelerator: m4promax           # 硬件加速器
backend: trt                    # TensorRT/ONNX/TorchScript
precision: float16             # fp32/bf16/int8
distributed: true              # 分布式训练
num_nodes: 4                   # 节点数量
cache_dataset: true            # 数据缓存
```

### CLI 命令模板

```bash
# 训练模型
haze train --model m4promax --pairs BTC/USDT --config m4promax_config.yaml

# 回测策略
haze backtest --strategy SFGStrategy --config config.haze.json

# 实盘运行
haze trade --config config.haze.json --dry-run
```

---

## 🧪 测试规范

### 单元测试要求

每个新模块必须包含 `test_*.py`，覆盖：

- **输入验证**: 空值检查、类型检查
- **输出验证**: 形状检查、范围检查
- **逻辑验证**: 核心算法正确性断言

### 测试文件位置

```
tests/
├── indicators/
│   └── test_{indicator_name}.py
├── models/
│   └── test_{model_name}.py
└── strategies/
    └── test_{strategy_name}.py
```

---

## 📝 代码注释标准

```python
# 📘 {function_name}
# 输入: df 带有{required_columns}字段
# 输出: DataFrame 增加{output_column}列，表示{description}
# 参数: {param_name} - {param_description}
```

---

## 🔄 Agent 工作流

### 1. 任务分析阶段
- 明确功能需求和约束条件
- 确定修改的文件和代码位置
- 规划实现步骤

### 2. 代码生成阶段
- 遵循 Glue Coding 原则
- 使用标准 API 接口
- 添加必要的类型注解

### 3. 验证阶段
- 执行单元测试
- 检查代码规范
- 验证集成效果

### 4. 文档更新阶段
- 更新相关文档
- 添加使用示例
- 记录变更日志

---

## 🔍 问题整理指南

### 📋 整理流程框架

每个开发任务在开始前必须进行问题整理，按以下结构分析：

#### 1. **目前问题 (Current Issues)**
- **技术问题**: 现有代码缺陷、性能瓶颈、兼容性问题
- **业务问题**: 策略逻辑缺陷、市场适应性不足、风险控制缺失
- **架构问题**: 模块耦合过紧、扩展性差、维护困难

#### 2. **解决方案 (Solutions)**
- **短期方案**: 快速修复，降低影响范围
- **长期方案**: 架构重构，彻底解决问题
- **渐进方案**: 分阶段实施，降低风险

#### 3. **风险评估 (Risk Assessment)**
- **技术风险**: 实现难度、测试覆盖、回滚方案
- **业务风险**: 对现有功能的影响、市场时机损失
- **运营风险**: 部署复杂度、监控缺失、应急预案

### 🎯 问题整理模板

```markdown
## 问题整理报告

### 📊 任务概述
- **任务名称**: {task_name}
- **涉及模块**: {affected_modules}
- **紧急程度**: [高|中|低]

### 🚨 目前问题
#### 技术问题
1. **问题描述**: {detailed_description}
   - **影响范围**: {scope_of_impact}
   - **严重程度**: [严重|中等|轻微]
   - **发生频率**: {frequency}

#### 业务问题
1. **问题描述**: {business_impact}
   - **用户影响**: {user_impact}

#### 架构问题
1. **问题描述**: {architectural_issue}
   - **扩展性**: {scalability_impact}
   - **维护性**: {maintainability_impact}

### ✅ 解决方案
#### 方案A (推荐)
**方案描述**: {solution_description}
**实施步骤**:
1. {step1}
2. {step2}
3. {step3}

**预期收益**: {expected_benefits}
**资源需求**: {resource_requirements}

#### 方案B (备选)
**方案描述**: {alternative_solution}
**优缺点**: {pros_and_cons}

### ⚠️ 风险评估
#### 技术风险
- **数据不足**: 指标计算缺少至少 2000 bar K线数据（除了12h+时间周期外）
- **高风险项**: {high_risk_items}
- **缓解措施**: {mitigation_strategies}

#### 业务风险
- **业务中断**: {business_disruption_risk}
- **应对策略**: {business_continuity_plan}

#### 实施风险
- **时间风险**: {timeline_risks}
- **质量风险**: {quality_risks}

### 📈 优先级建议
1. **立即处理**: {immediate_actions}
2. **本周完成**: {this_week_actions}
3. **后续优化**: {future_optimizations}

### 📋 验收标准
- [ ] 问题解决验证
- [ ] 回归测试通过
- [ ] 性能指标达标
- [ ] 文档更新完成
```

### 🔄 持续改进

- **问题追踪**: 建立问题跟踪机制，定期review
- **经验积累**: 整理解决方案模式，形成最佳实践
- **预防机制**: 基于历史问题，建立预防措施

---

## 🎯 Agent Prompt 优化建议

### 清晰的任务描述
- 明确输入输出格式
- 指定约束条件和限制
- 提供具体示例

### 结构化响应
- 先展示代码架构
- 再提供完整实现
- 最后说明验证方法

### 错误处理
- 预见可能的异常情况
- 提供错误处理代码
- 包含边界条件测试

---

## 📊 性能优化指南

### 指标计算
- 使用 Pandas 向量化操作
- 避免循环遍历
- 合理使用内存缓存
- **确保至少 2000 bar K线数据输入**，指标计算需要足够的历史数据（除了12h+时间周期外）

### 模型推理
- 批量处理数据
- 选择合适的精度
- 利用硬件加速

### 系统集成
- 最小化 API 调用
- 优化数据传输
- 实现异步处理

---

## 🚨 注意事项

- **数据泄露防护**: 指标计算必须避免使用未来数据
- **类型安全**: 所有函数使用类型注解
- **模块解耦**: 通过插件模式保持系统灵活性
- **测试覆盖**: 新功能必须有完整测试
- **文档同步**: 代码变更及时更新文档

---

*此文档专为 AI 代理优化，提供标准化开发流程和质量保证机制。*