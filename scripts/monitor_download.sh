#!/bin/bash
# 数据下载监控脚本

echo "=========================================="
echo "数据下载实时监控"
echo "=========================================="
echo ""

DATA_DIR="user_data/data/binance/futures"
TOTAL_FILES=104

while true; do
    # 统计当前文件数
    count=$(ls $DATA_DIR/*.feather 2>/dev/null | wc -l | tr -d ' ')

    # 计算进度百分比
    progress=$((count * 100 / TOTAL_FILES))

    # 获取最新文件
    latest=$(ls -t $DATA_DIR/*.feather 2>/dev/null | head -1 | xargs basename 2>/dev/null)

    # 获取目录大小
    size=$(du -sh $DATA_DIR 2>/dev/null | awk '{print $1}')

    # 清屏并显示进度
    clear
    echo "=========================================="
    echo "📥 HazeTrade 数据下载监控"
    echo "=========================================="
    echo ""
    echo "进度: $count/$TOTAL_FILES ($progress%)"
    echo "最新文件: $latest"
    echo "总大小: $size"
    echo ""
    echo "$(date '+%Y-%m-%d %H:%M:%S')"
    echo ""

    # 绘制简单进度条
    bar_length=50
    filled=$((progress * bar_length / 100))
    bar=$(printf '%*s' "$filled" | tr ' ' '█')
    empty=$(printf '%*s' "$((bar_length - filled))" | tr ' ' '░')
    echo "[$bar$empty] $progress%"
    echo ""

    # 检查是否完成
    if [ $count -ge $TOTAL_FILES ]; then
        echo "✅ 下载完成！共 $count 个文件"
        break
    fi

    # 每10秒刷新一次
    sleep 10
done
