#!/bin/bash
# pySFG数据生成实时监控Dashboard

LOG_FILE="logs/pysfg_run_20260119_033320.log"
PID=5292

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║          pySFG数据生成实时监控Dashboard (PID: $PID)          ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

while true; do
    clear
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "⏰ 当前时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""

    # 进程状态
    if ps -p $PID > /dev/null 2>&1; then
        echo "✅ 进程状态: 运行中 (PID=$PID)"

        # CPU和内存占用
        CPU=$(ps -p $PID -o %cpu= | xargs)
        MEM=$(ps -p $PID -o %mem= | xargs)
        RSS=$(ps -p $PID -o rss= | xargs)
        RSS_GB=$(echo "scale=2; $RSS / 1024 / 1024" | bc)

        echo "   CPU: ${CPU}%  |  内存: ${MEM}% (${RSS_GB}GB)"

        # 子进程统计
        CHILD_COUNT=$(pgrep -P $PID | wc -l | xargs)
        echo "   子进程: ${CHILD_COUNT}个 (8个币种worker + writer进程)"
    else
        echo "❌ 进程状态: 已停止或完成"
        echo ""
        echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
        echo "进程已结束，按Ctrl+C退出监控"
        sleep 5
        continue
    fi

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    # 输出文件状态
    if [ -f "data/jsonl/pysfg_training.jsonl" ]; then
        SIZE=$(ls -lh data/jsonl/pysfg_training.jsonl | awk '{print $5}')
        LINES=$(wc -l < data/jsonl/pysfg_training.jsonl 2>/dev/null)
        echo "📁 输出文件: data/jsonl/pysfg_training.jsonl"
        echo "   大小: ${SIZE}  |  记录数: ${LINES}"

        # 估算进度（假设最终3.2M条记录）
        PROGRESS=$(echo "scale=2; $LINES * 100 / 3200000" | bc 2>/dev/null)
        echo "   预估进度: ${PROGRESS}% (目标: ~3.2M条)"
    else
        echo "⏳ 输出文件: 尚未创建（正在计算指标）"
    fi

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "📊 最近计算进度（最后10行关键日志）:"
    echo ""

    tail -100 "$LOG_FILE" 2>/dev/null | grep -E "(完成|✅|🚀|币种|Stage|阶段|TF进度|写入)" | tail -10 | sed 's/^/   /'

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "🔥 KNN指标计算状态（最慢的3个指标）:"
    echo ""

    tail -50 "$LOG_FILE" 2>/dev/null | grep -E "(ai_supertrend|ai_momentum_index|atr2_signals)" | tail -5 | sed 's/^/   /'

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "💡 提示："
    echo "   - KNN指标计算需要较长时间（2-3分钟/指标/TF）"
    echo "   - 预计总耗时: 10-16小时（8币种 × 78-117分钟）"
    echo "   - 完整日志: tail -f $LOG_FILE"
    echo ""
    echo "按 Ctrl+C 退出监控（不会停止数据生成）"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    sleep 30
done
