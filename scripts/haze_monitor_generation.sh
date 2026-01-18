#!/bin/bash
# 监控全量数据生成进度

LOG_FILE="logs/full_generation.log"
OUTPUT_FILE="data/jsonl/freqtrade_training.jsonl"

echo "=========================================="
echo "全量数据生成进度监控"
echo "=========================================="
echo ""

# 检查进程是否在运行
if pgrep -f "generate_freqtrade_jsonl.py" > /dev/null; then
    echo "✓ 生成进程正在运行"
else
    echo "✗ 生成进程未运行"
fi

echo ""
echo "--- 最新日志 (最后10行) ---"
tail -10 "$LOG_FILE"

echo ""
echo "--- 输出文件状态 ---"
if [ -f "$OUTPUT_FILE" ]; then
    echo "文件大小: $(du -h "$OUTPUT_FILE" | cut -f1)"
    echo "行数: $(wc -l < "$OUTPUT_FILE")"
else
    echo "输出文件尚未创建"
fi

echo ""
echo "--- 系统资源使用 ---"
echo "CPU: $(top -l 1 | grep "CPU usage" | awk '{print $3, $5}')"
echo "内存: $(top -l 1 | grep PhysMem | awk '{print $2}')"

echo ""
echo "=========================================="
