#!/bin/bash
#
# Lag-Llama LoRA 微调启动脚本
#
# 功能：
# 1. 读取模型配置
# 2. 生成带日期的 adapter 路径
# 3. 执行 mlx_lm.lora 微调
# 4. 验证训练结果
#
# 使用方法：
#   bash scripts/train_lagllama.sh
#   bash scripts/train_lagllama.sh --iters 1000 --batch-size 16
#
# Author: Haze Trading System
# Date: 2026-01-18

set -e  # 遇到错误立即退出

# ===========================
# 配置
# ===========================

# 项目根目录
PROJECT_DIR="/Users/zhaoleon/Downloads/hazetrade"
cd "${PROJECT_DIR}" || exit 1

# 模型配置文件
MODEL_CONFIG="./models/model_config.json"

# JSONL 数据路径
DATA_PATH="./data/jsonl/crypto_training.jsonl"

# 生成带日期的 adapter 路径
ADAPTER_PATH="./adapters/crypto_lagllama_lora_$(date +%Y%m%d)"

# 默认训练参数（可通过命令行覆盖）
ITERS=800
BATCH_SIZE=8
LORA_RANK=16
LORA_ALPHA=32
LEARNING_RATE=1e-4
SAVE_EVERY=200
MAX_SEQ_LENGTH=128

# ===========================
# 解析命令行参数
# ===========================

while [[ $# -gt 0 ]]; do
    case $1 in
        --iters)
            ITERS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lora-rank)
            LORA_RANK="$2"
            shift 2
            ;;
        --lora-alpha)
            LORA_ALPHA="$2"
            shift 2
            ;;
        --learning-rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        *)
            echo "未知参数: $1"
            exit 1
            ;;
    esac
done

# ===========================
# 初始化
# ===========================

echo "=================================================="
echo "Lag-Llama LoRA 微调"
echo "=================================================="
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=================================================="

# 验证模型配置文件存在
if [ ! -f "${MODEL_CONFIG}" ]; then
    echo "❌ 错误：模型配置文件不存在: ${MODEL_CONFIG}"
    echo "   请先运行 Phase 3 下载 Lag-Llama 模型"
    exit 1
fi

# 读取模型路径
MODEL_PATH=$(python3 -c "import json; print(json.load(open('${MODEL_CONFIG}'))['path'])")

echo "模型路径: ${MODEL_PATH}"
echo "数据路径: ${DATA_PATH}"
echo "Adapter 输出: ${ADAPTER_PATH}"
echo ""

# 验证 JSONL 数据文件存在
if [ ! -f "${DATA_PATH}" ]; then
    echo "❌ 错误：JSONL 数据文件不存在: ${DATA_PATH}"
    echo "   请先运行 Phase 2 生成训练数据："
    echo "   python scripts/generate_jsonl_data.py"
    exit 1
fi

# 显示数据统计
SAMPLE_COUNT=$(wc -l < "${DATA_PATH}")
echo "训练样本数: ${SAMPLE_COUNT}"

if [ "${SAMPLE_COUNT}" -lt 10000 ]; then
    echo "⚠️  警告：样本数 (${SAMPLE_COUNT}) 少于推荐的 10,000 条"
    echo "   建议生成更多数据后再开始训练"
    read -p "   是否继续？(y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo ""

# ===========================
# 执行 LoRA 微调
# ===========================

echo "训练参数："
echo "  iters: ${ITERS}"
echo "  batch_size: ${BATCH_SIZE}"
echo "  lora_rank: ${LORA_RANK}"
echo "  lora_alpha: ${LORA_ALPHA}"
echo "  learning_rate: ${LEARNING_RATE}"
echo ""

echo "开始训练..."
echo "=================================================="

mlx_lm.lora \
  --model "${MODEL_PATH}" \
  --train \
  --data "${DATA_PATH}" \
  --iters "${ITERS}" \
  --batch-size "${BATCH_SIZE}" \
  --lora-rank "${LORA_RANK}" \
  --lora-alpha "${LORA_ALPHA}" \
  --learning-rate "${LEARNING_RATE}" \
  --adapter-path "${ADAPTER_PATH}" \
  --save-every "${SAVE_EVERY}" \
  --max-seq-length "${MAX_SEQ_LENGTH}"

TRAIN_STATUS=$?

echo ""
echo "=================================================="

if [ ${TRAIN_STATUS} -eq 0 ]; then
    echo "✅ LoRA 微调成功完成！"
    echo ""
    echo "Adapter 保存位置: ${ADAPTER_PATH}"
    echo ""

    # 保存元数据
    cat > "${ADAPTER_PATH}/metadata.json" << EOF
{
  "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "model_path": "${MODEL_PATH}",
  "data_path": "${DATA_PATH}",
  "training_samples": ${SAMPLE_COUNT},
  "hyperparameters": {
    "iters": ${ITERS},
    "batch_size": ${BATCH_SIZE},
    "lora_rank": ${LORA_RANK},
    "lora_alpha": ${LORA_ALPHA},
    "learning_rate": "${LEARNING_RATE}"
  }
}
EOF

    echo "元数据已保存: ${ADAPTER_PATH}/metadata.json"
    echo ""
    echo "下一步："
    echo "  1. 测试推理: mlx_lm.generate --model ${MODEL_PATH} --adapter-path ${ADAPTER_PATH}"
    echo "  2. 评估性能: python scripts/evaluate_adapter.py --adapter ${ADAPTER_PATH}"
    echo ""

else
    echo "❌ LoRA 微调失败（退出码: ${TRAIN_STATUS}）"
    echo "请查看上方错误信息"
    echo ""
fi

echo "=================================================="

exit ${TRAIN_STATUS}
