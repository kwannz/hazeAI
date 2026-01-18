#!/bin/bash
# 自动化数据流水线：数据下载 → pySFG特征生成
# 等待数据下载完成后，自动触发pySFG数据生成

echo "=========================================="
echo "🤖 HazeTrade 自动化流水线"
echo "=========================================="
echo ""

DATA_DIR="user_data/data/binance/futures"
TOTAL_FILES=104
CHECK_INTERVAL=60  # 每60秒检查一次

echo "⏳ 等待数据下载完成..."
echo "目标文件数: $TOTAL_FILES"
echo "检查间隔: ${CHECK_INTERVAL}秒"
echo ""

# 等待下载完成
while true; do
    count=$(ls $DATA_DIR/*.feather 2>/dev/null | wc -l | tr -d ' ')
    progress=$((count * 100 / TOTAL_FILES))

    echo "[$(date '+%H:%M:%S')] 进度: $count/$TOTAL_FILES ($progress%)"

    if [ $count -ge $TOTAL_FILES ]; then
        echo ""
        echo "✅ 数据下载完成！共 $count 个文件"
        break
    fi

    sleep $CHECK_INTERVAL
done

echo ""
echo "=========================================="
echo "🚀 开始pySFG特征生成"
echo "=========================================="
echo ""

# 验证数据完整性
echo "📊 验证数据文件..."
actual_count=$(ls $DATA_DIR/*.feather 2>/dev/null | wc -l | tr -d ' ')
total_size=$(du -sh $DATA_DIR 2>/dev/null | awk '{print $1}')

echo "  - 文件数量: $actual_count"
echo "  - 总大小: $total_size"
echo ""

# 运行pySFG数据生成
echo "⚡ 运行pySFG数据生成脚本..."
echo "配置文件: configs/pysfg_factors.yaml"
echo "输出文件: data/jsonl/pysfg_training.jsonl"
echo "预计时间: 20-28分钟"
echo ""

# 执行pySFG数据生成
python3 scripts/haze_gen_pysfg_standard.py 2>&1 | tee logs/pysfg_generation_auto.log

# 检查结果
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ pySFG数据生成完成！"
    echo "=========================================="
    echo ""

    # 验证输出文件
    output_file="data/jsonl/pysfg_training.jsonl"
    if [ -f "$output_file" ]; then
        lines=$(wc -l < "$output_file" | tr -d ' ')
        size=$(du -h "$output_file" | awk '{print $1}')

        echo "📁 输出文件信息:"
        echo "  - 文件: $output_file"
        echo "  - 行数: $lines"
        echo "  - 大小: $size"
        echo ""

        # 验证数据格式
        echo "🔍 验证数据格式（前3行）..."
        head -3 "$output_file" | python3 -m json.tool 2>&1 | head -20
        echo ""

        echo "✅ 流水线执行成功！"
    else
        echo "❌ 输出文件不存在: $output_file"
        exit 1
    fi
else
    echo ""
    echo "❌ pySFG数据生成失败！"
    echo "请检查日志: logs/pysfg_generation_auto.log"
    exit 1
fi
