#!/bin/bash
#
# 自动化训练 Shell 包装脚本
#
# 用途：
# 1. 激活 Python 虚拟环境
# 2. 执行每周重训练流程
# 3. 记录日志
# 4. 发送通知（可选）
#
# 使用方法：
#   bash scripts/auto_train.sh
#
# launchd 调用：
#   设置为定时任务后，每周日凌晨 2 点自动运行
#
# Author: Haze Trading System (Phase 5)
# Date: 2026-01-18

set -e  # 遇到错误立即退出

# ===========================
# 配置
# ===========================

# 项目根目录（根据实际情况修改）
PROJECT_DIR="/Users/zhaoleon/Downloads/hazetrade"

# 虚拟环境路径
VENV_DIR="${PROJECT_DIR}/.venv"

# 日志目录
LOG_DIR="${PROJECT_DIR}/logs"
LOG_FILE="${LOG_DIR}/weekly_retrain_$(date +%Y%m%d_%H%M%S).log"

# Telegram 通知（可选）
# TELEGRAM_BOT_TOKEN="your_bot_token"
# TELEGRAM_CHAT_ID="your_chat_id"

# ===========================
# 初始化
# ===========================

echo "=================================================="
echo "Haze Trading System - 每周自动训练"
echo "=================================================="
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "项目路径: ${PROJECT_DIR}"
echo "=================================================="

# 创建日志目录
mkdir -p "${LOG_DIR}"

# 切换到项目目录
cd "${PROJECT_DIR}" || exit 1

# ===========================
# 激活虚拟环境
# ===========================

echo ""
echo "激活虚拟环境: ${VENV_DIR}"

if [ ! -d "${VENV_DIR}" ]; then
    echo "❌ 错误：虚拟环境不存在: ${VENV_DIR}"
    echo "   请先创建虚拟环境: python3 -m venv .venv"
    exit 1
fi

source "${VENV_DIR}/bin/activate"

echo "✅ 虚拟环境已激活"
echo "Python 版本: $(python --version)"

# ===========================
# 执行训练流程
# ===========================

echo ""
echo "开始每周重训练流程..."
echo "日志将保存到: ${LOG_FILE}"
echo ""

# 执行训练脚本，输出到日志文件
python scripts/weekly_retrain.py \
    --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \
    --download-days 7 \
    2>&1 | tee "${LOG_FILE}"

# 捕获退出状态
TRAIN_STATUS=$?

# ===========================
# 结果通知
# ===========================

echo ""
echo "=================================================="

if [ ${TRAIN_STATUS} -eq 0 ]; then
    echo "✅ 训练成功完成！"
    MESSAGE="✅ Haze Trading 每周训练成功\n时间: $(date '+%Y-%m-%d %H:%M:%S')\n日志: ${LOG_FILE}"
else
    echo "❌ 训练失败（退出码: ${TRAIN_STATUS}）"
    MESSAGE="❌ Haze Trading 每周训练失败\n时间: $(date '+%Y-%m-%d %H:%M:%S')\n退出码: ${TRAIN_STATUS}\n日志: ${LOG_FILE}"
fi

echo "=================================================="

# Telegram 通知（可选，需要配置 bot token）
# if [ -n "${TELEGRAM_BOT_TOKEN}" ] && [ -n "${TELEGRAM_CHAT_ID}" ]; then
#     curl -s -X POST "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/sendMessage" \
#         -d "chat_id=${TELEGRAM_CHAT_ID}" \
#         -d "text=${MESSAGE}" \
#         -d "parse_mode=Markdown" > /dev/null
#     echo "📱 Telegram 通知已发送"
# fi

# macOS 本地通知
if command -v osascript &> /dev/null; then
    if [ ${TRAIN_STATUS} -eq 0 ]; then
        osascript -e 'display notification "每周训练成功完成" with title "Haze Trading" sound name "Glass"'
    else
        osascript -e 'display notification "训练失败，请查看日志" with title "Haze Trading" sound name "Basso"'
    fi
fi

# ===========================
# 清理旧日志（保留最近 30 天）
# ===========================

echo ""
echo "清理旧日志（保留最近 30 天）..."
find "${LOG_DIR}" -name "weekly_retrain_*.log" -mtime +30 -delete
echo "✅ 日志清理完成"

# ===========================
# 退出
# ===========================

deactivate
exit ${TRAIN_STATUS}
