#!/bin/bash
# 监控全量数据生成进度（优化版本）

LOG_FILE="logs/full_generation_optimized.log"
OUTPUT_FILE="data/jsonl/freqtrade_training.jsonl"

while true; do
    clear
    echo "=========================================="
    echo "全量数据生成实时监控（优化版本）"
    echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
    echo ""

    # 进程状态
    if pgrep -f "generate_freqtrade_jsonl.py" > /dev/null; then
        echo "✓ 生成进程运行中"

        # CPU使用率
        cpu_usage=$(ps aux | grep "[g]enerate_freqtrade_jsonl.py" | awk '{sum+=$3} END {print sum}')
        echo "  CPU使用率: ${cpu_usage}%"

        # 进程数量
        proc_count=$(pgrep -f "generate_freqtrade_jsonl.py" | wc -l)
        echo "  进程数: $proc_count (期望4个：1主+3worker)"
    else
        echo "✗ 生成进程已结束"
        break
    fi

    echo ""
    echo "--- 关键进度节点 ---"

    # 检查预提取阶段
    if grep -q "预提取numpy数组" "$LOG_FILE" 2>/dev/null; then
        echo "✓ 已开始预提取numpy数组（性能优化关键）"
    fi

    # 检查构建特征矩阵阶段
    if grep -q "构建特征矩阵" "$LOG_FILE" 2>/dev/null; then
        echo "✓ 已开始构建特征矩阵"

        # 显示构建进度
        build_progress=$(grep "\[.*\] 构建特征:" "$LOG_FILE" | tail -3)
        if [ ! -z "$build_progress" ]; then
            echo "  最新进度条:"
            echo "$build_progress" | sed 's/^/    /'
        fi
    fi

    # 检查完成的币种
    completed_pairs=$(grep "✅.*完成！生成.*条记录" "$LOG_FILE" | wc -l)
    echo "✓ 已完成币种: $completed_pairs/3"

    echo ""
    echo "--- 最新日志 (最后5行) ---"
    tail -5 "$LOG_FILE" 2>/dev/null | sed 's/^/  /'

    echo ""
    echo "--- 输出文件 ---"
    if [ -f "$OUTPUT_FILE" ]; then
        size=$(du -h "$OUTPUT_FILE" | cut -f1)
        lines=$(wc -l < "$OUTPUT_FILE")
        echo "  大小: $size | 行数: $lines"

        # 预估进度（假设总共450k样本）
        if [ $lines -gt 0 ]; then
            progress=$(echo "scale=1; $lines / 450000 * 100" | bc)
            echo "  估计进度: ${progress}% (假设总共450k样本)"
        fi
    else
        echo "  尚未创建"
    fi

    echo ""
    echo "=========================================="
    echo "按 Ctrl+C 停止监控"
    echo "=========================================="

    sleep 15
done

echo ""
echo "生成进程已结束，查看完整日志:"
echo "  less $LOG_FILE"
