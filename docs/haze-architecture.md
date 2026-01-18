# Haze 系统架构与数据流

本文档基于当前仓库实现，说明 Haze 在 Freqtrade 之上完成的整合与扩展，包含系统架构、目录结构、工作流、数据流与机器学习模块。

## 系统架构

```mermaid
flowchart TD
  CLI[haze.py CLI] --> Trade[trade/backtesting 等命令]
  Trade --> Worker[HazeWorker (继承 Freqtrade Worker)]
  Worker --> Bot[FreqtradeBot 引擎]
  Bot --> Strategy[HazeStrategy]
  Strategy --> SFG[pySFG 指标适配器]
  Strategy --> M4[M4ProMaxPredictor]
  Bot --> Exchange[ccxt 交易所接口]
  Bot --> Data[DataProvider/历史缓存]
  Train[haze.py train] --> Dataset[build_supervised_dataset]
  Dataset --> MLX[MLX MLP Trainer]
  MLX --> Artifacts[weights.npz + metadata.json]
  Artifacts --> M4
```

## 目录结构（核心路径）

```
./haze.py                       # 入口 CLI，扩展 Freqtrade 命令
./haze/core/worker.py           # HazeWorker 生命周期与模型热加载
./haze/strategy/haze_strategy.py# Haze 核心策略
./haze/indicators/adapter.py    # pySFG 适配器
./haze/indicators/registry.py   # pySFG 指标注册
./haze/indicators/ml_features.py# 训练/推理特征工具
./haze/models/m4promax.py       # m4promax 预测器与训练入口
./haze/models/training/dataset.py
./haze/models/training/mlx_trainer.py
./haze/config/config.haze.json  # Haze 配置
./pySFG/                        # pySFG 指标库
./freqtrade/                    # Freqtrade 引擎源码
```

## 工作流

### 1) 交易/干跑
1. 执行 `haze.py trade --config haze/config/config.haze.json --strategy HazeStrategy`
2. `HazeWorker` 启动并创建 `FreqtradeBot`
3. `HazeStrategy.populate_*` 计算 pySFG 指标与基线特征
4. 若启用 m4promax：加载模型并生成预测列（`ml_pred`）
5. Freqtrade 引擎基于策略信号下单并管理仓位

### 2) 回测
1. 执行 `haze.py backtesting ...`
2. Freqtrade 回测引擎调用策略逻辑（与交易同路径）
3. 输出回测报告与指标统计

### 3) 训练
1. 执行 `haze.py train --model mlx_mlp --pairs BTC/USDT:USDT ...`
2. `build_supervised_dataset` 从本地数据构建特征与标签
3. `mlx_trainer` 训练 MLP，并保存权重与元数据
4. 推理时由 `M4ProMaxPredictor` 加载并使用

## 数据流

```mermaid
flowchart LR
  Market[行情/历史OHLCV] --> DP[DataProvider]
  DP --> DF[DataFrame: OHLCV]
  DF --> SFG[pySFG 计算指标]
  DF --> Base[基线特征/成本特征]
  SFG --> Feat[特征拼接]
  Base --> Feat
  Feat --> M4Pred[m4promax 预测]
  M4Pred --> Signal[进出场信号过滤]
  Signal --> Exec[下单执行]
```

数据要点：
- 多周期上下文由 `DataProvider.get_pair_dataframe` 获取 1m/1h/4h/1d 数据并对齐。
- 标记价与资金费率在策略中进行 asof 合并，默认缺失时回退为 0（避免推理中断）。

## 机器学习模块（m4promax）

### 训练
- 入口：`haze/models/m4promax.py` → `train_local()`
- 数据集：`haze/models/training/dataset.py`
  - 读取本地 Freqtrade 缓存数据
  - 计算 pySFG 指标与基线特征
  - 构建 `future_return_*` 或 `future_direction_*` 标签
- 训练器：`haze/models/training/mlx_trainer.py`
  - 使用 MLX MLP（Apple Silicon 友好）
  - 保存权重 `weights.npz` 与 `metadata.json`

### 推理
- `M4ProMaxPredictor` 加载模型与特征清单
- 预测结果写入 `ml_pred` 列
- 策略通过阈值进行入场/出场过滤

### 配置要点
- `m4promax.features` 为空时默认使用 `metadata.json` 中的特征顺序
- `include_mark/include_funding` 控制是否合并标记价与资金费率特征
- `mark_timeframe/funding_timeframe` 控制对齐时间周期

## 当前能力与限制
- 交易/回测运行链路与 Freqtrade 引擎一致，HazeWorker 注入额外初始化逻辑
- m4promax 目前使用 MLX MLP（本地训练），非 FreqAI
- 标记价与资金费率依赖交易所与 Freqtrade 数据源支持
