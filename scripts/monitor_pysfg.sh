#!/bin/bash
# pySFG数据生成实时监控脚本

LOG_FILE="logs/pysfg_generation_$(ls -t logs/pysfg_generation_*.log 2>/dev/null | head -1 | xargs basename)"

if [ ! -f "$LOG_FILE" ]; then
    echo "❌ 未找到日志文件"
    exit 1
fi

echo "============================================================"
echo "🔍 pySFG数据生成实时监控"
echo "============================================================"
echo "日志文件: $LOG_FILE"
echo "按 Ctrl+C 退出监控"
echo "============================================================"
echo ""

# 实时显示日志，高亮关键信息
tail -f "$LOG_FILE" | grep --line-buffered --color=always -E \
    "阶段|完成|ERROR|WARNING|✓|❌|⚠️|✅|币种|记录|耗时|维度|标签|NaN|写入|done|成功|失败|CPU|内存"
