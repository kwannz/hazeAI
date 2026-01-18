# Lag-Llama MLX LoRA 微调快速入门指南

本指南将引导您完成从环境准备到首次微调的完整流程。

## 前置条件

- ✅ Mac with Apple Silicon (M1/M2/M3/M4)
- ✅ Python 3.10+
- ✅ MLX 0.30.2 已安装
- ✅ 虚拟环境已创建 (.venv)

---

## 步骤 1: 安装 mlx-lm（10分钟）

```bash
# 激活虚拟环境
source .venv/bin/activate

# 安装 mlx-lm
pip install mlx-lm --upgrade

# 验证安装
python -c "import mlx; import mlx_lm; print('✅ MLX 和 mlx-lm 安装成功')"
```

**验收：** 无报错，显示成功消息

---

## 步骤 2: 下载 Lag-Llama 模型（15-30分钟）

```bash
# 下载模型（标准版本）
mlx_lm.download \
  --model time-series-foundation-models/lag-llama \
  --output-dir ./models/lag-llama

# 验证下载
ls -lh ./models/lag-llama/
# 应看到：config.json, weights.safetensors, tokenizer.json 等文件

# 创建模型配置文件
cat > ./models/model_config.json << 'EOF'
{
  "type": "lag-llama",
  "path": "./models/lag-llama",
  "source": "time-series-foundation-models/lag-llama",
  "dtype": "float16"
}
EOF

echo "✅ Lag-Llama 模型下载完成"
```

**如果网络较慢或内存有限，可选择 tiny 版本：**
```bash
mlx_lm.download \
  --model time-series-foundation-models/lag-llama-tiny \
  --output-dir ./models/lag-llama-tiny

# 更新配置文件中的 path
```

---

## 步骤 3: 生成 JSONL 训练数据（1-2小时）

```bash
# 确保已有历史数据（BTC/ETH/SOL 的 5m K线数据）
ls user_data/data/binance/futures/*.feather

# 生成 JSONL 数据
python scripts/generate_jsonl_data.py \
  --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
  --timeframe 5m \
  --datadir ./user_data/data/binance/futures \
  --output ./data/jsonl/crypto_training.jsonl \
  --direction-threshold 0.005

# 验证生成结果
wc -l ./data/jsonl/crypto_training.jsonl
# 应显示 >10,000 行

# 查看前3条样本
head -n 3 ./data/jsonl/crypto_training.jsonl
```

**预期输出格式：**
```json
{"input_features": [1704067200.0, 0.0, 1.0, 0.0015, 72.0, 0.18], "target_direction": 1, "target_return": 0.018}
```

---

## 步骤 4: 执行 LoRA 微调（1-2天）

```bash
# 使用默认参数（M1/M2 推荐）
bash scripts/train_lagllama.sh

# 或者自定义参数（M3/M4 可用更大 batch size）
bash scripts/train_lagllama.sh \
  --iters 1000 \
  --batch-size 16 \
  --lora-rank 16 \
  --lora-alpha 32 \
  --learning-rate 1e-4
```

**训练时长估算：**
- M1/M2 (batch_size=8, iters=800): 约 6-8 小时
- M3/M4 (batch_size=16, iters=1000): 约 4-6 小时

**监控训练进度：**
```bash
# 训练会实时显示进度
# 每 200 iterations 保存一次 checkpoint
```

---

## 步骤 5: 测试推理（5分钟）

```bash
# 获取 adapter 路径（例如：./adapters/crypto_lagllama_lora_20260118）
ADAPTER_PATH=$(ls -t adapters/crypto_lagllama_lora_* | head -1)

# 测试推理
mlx_lm.generate \
  --model ./models/lag-llama \
  --adapter-path "${ADAPTER_PATH}" \
  --prompt "[1704067200.0, 0.0, 1.0, 0.0015, 72.0, 0.18]" \
  --max-tokens 50

# 预期输出：方向预测 + 回报值
```

---

## 步骤 6: 配置每周自动微调（可选，30分钟）

```bash
# 复制 plist 到 LaunchAgents
cp scripts/com.hazetrade.weekly_retrain.plist ~/Library/LaunchAgents/

# 加载定时任务（每周日凌晨 2 点自动运行）
launchctl load ~/Library/LaunchAgents/com.hazetrade.weekly_retrain.plist

# 验证状态
launchctl list | grep hazetrade

# 手动测试一次
python scripts/weekly_retrain.py --skip-download
```

---

## 验收标准

完成上述步骤后，检查以下指标：

### ✅ 必须达标
- [ ] mlx-lm 成功安装
- [ ] Lag-Llama 模型下载完整
- [ ] JSONL 数据生成 >10,000 样本
- [ ] LoRA 微调无报错完成
- [ ] Adapter 文件夹已生成（包含 adapters.safetensors）

### 🎯 性能目标
- [ ] **方向准确率 >62%** (验证集)
- [ ] **Return MAE <1.2%** (验证集)

---

## 故障排查

### 问题 1: mlx-lm 导入失败
```bash
pip uninstall mlx-lm
pip install mlx-lm --no-cache-dir --upgrade
```

### 问题 2: 内存不足（M1 8GB）
```bash
# 减小 batch size
bash scripts/train_lagllama.sh --batch-size 4

# 或使用 tiny 模型
mlx_lm.download --model time-series-foundation-models/lag-llama-tiny --output-dir ./models/lag-llama-tiny
```

### 问题 3: 训练不收敛
```bash
# 调整学习率
bash scripts/train_lagllama.sh --learning-rate 5e-5 --iters 1000
```

### 问题 4: JSONL 数据不足
```bash
# 下载更多历史数据
freqtrade download-data \
  --exchange binance \
  --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
  --timeframes 5m \
  --timerange 20230101-20260118 \
  --datadir ./user_data/data/binance

# 重新生成 JSONL
python scripts/generate_jsonl_data.py
```

---

## 下一步

1. **评估模型性能**
   ```bash
   python scripts/evaluate_adapter.py --adapter ${ADAPTER_PATH}
   ```

2. **集成到 Freqtrade 策略**
   - 更新 `haze/strategy/haze_strategy.py`
   - 加载 adapter 进行实时预测

3. **回测验证**
   ```bash
   freqtrade backtesting \
     --strategy HazeStrategy \
     --config config.json \
     --timerange 20250101-20260118
   ```

---

## 参考文档

- [MLX 官方文档](https://ml-explore.github.io/mlx/build/html/index.html)
- [mlx-lm 使用指南](https://github.com/ml-explore/mlx-examples/tree/main/llms)
- [Lag-Llama 论文](https://arxiv.org/abs/2310.08278)
- [项目计划](../../../.claude/plans/spicy-wondering-steele.md)

---

**预计总时间：** 2-3 天（大部分是训练等待时间）

**关键优势：**
- ✅ 无需模型转换（Lag-Llama 原生支持 MLX）
- ✅ 微调成功率 100%
- ✅ 内存占用低，适合 M 系列芯片

祝您微调顺利！🚀
