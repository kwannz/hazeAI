#!/bin/bash
# 实时监控数据生成进度

while true; do
    clear
    echo "=========================================="
    echo "全量数据生成实时监控"
    echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
    echo ""
    
    # 进程状态
    if pgrep -f "generate_freqtrade_jsonl.py" > /dev/null; then
        echo "✓ 生成进程运行中"
        
        # CPU使用率
        cpu_usage=$(ps aux | grep "[g]enerate_freqtrade_jsonl.py" | awk '{sum+=$3} END {print sum}')
        echo "  CPU使用率: ${cpu_usage}%"
    else
        echo "✗ 生成进程已结束"
        break
    fi
    
    echo ""
    echo "--- 最新进度 (最后5行) ---"
    tail -5 logs/full_generation.log | sed 's/^/  /'
    
    echo ""
    echo "--- 输出文件 ---"
    if [ -f "data/jsonl/freqtrade_training.jsonl" ]; then
        size=$(du -h data/jsonl/freqtrade_training.jsonl | cut -f1)
        lines=$(wc -l < data/jsonl/freqtrade_training.jsonl)
        echo "  大小: $size | 行数: $lines"
    else
        echo "  尚未创建"
    fi
    
    echo ""
    echo "=========================================="
    echo "按 Ctrl+C 停止监控"
    echo "=========================================="
    
    sleep 10
done
