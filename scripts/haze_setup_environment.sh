#!/bin/bash
#
# Lag-Llama MLX 环境一键安装脚本
#
# 功能：
# 1. 检查系统要求
# 2. 创建/激活虚拟环境
# 3. 安装所有依赖
# 4. 下载 Lag-Llama 模型（可选）
# 5. 创建必要的目录结构
# 6. 验证安装
#
# 使用方法：
#   bash scripts/setup_environment.sh
#   bash scripts/setup_environment.sh --download-model
#   bash scripts/setup_environment.sh --skip-venv
#
# Author: Haze Trading System
# Date: 2026-01-18

set -e  # 遇到错误立即退出

# ===========================
# 配置
# ===========================

PROJECT_DIR="/Users/zhaoleon/Downloads/hazetrade"
VENV_DIR="${PROJECT_DIR}/.venv"
PYTHON_MIN_VERSION="3.10"

# 默认选项
DOWNLOAD_MODEL=false
SKIP_VENV=false

# ===========================
# 颜色输出
# ===========================

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

print_header() {
    echo -e "\n${BLUE}========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}========================================${NC}\n"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

# ===========================
# 解析命令行参数
# ===========================

while [[ $# -gt 0 ]]; do
    case $1 in
        --download-model)
            DOWNLOAD_MODEL=true
            shift
            ;;
        --skip-venv)
            SKIP_VENV=true
            shift
            ;;
        *)
            print_error "未知参数: $1"
            echo "用法: bash scripts/setup_environment.sh [--download-model] [--skip-venv]"
            exit 1
            ;;
    esac
done

# ===========================
# 主函数
# ===========================

main() {
    print_header "Lag-Llama MLX 环境安装工具"
    echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "项目路径: ${PROJECT_DIR}"

    # 切换到项目目录
    cd "${PROJECT_DIR}" || exit 1

    # 步骤 1: 检查系统要求
    check_system_requirements

    # 步骤 2: 创建/激活虚拟环境
    if [ "${SKIP_VENV}" = false ]; then
        setup_virtual_environment
    else
        print_info "跳过虚拟环境设置"
    fi

    # 步骤 3: 安装依赖
    install_dependencies

    # 步骤 4: 创建目录结构
    create_directory_structure

    # 步骤 5: 下载模型（可选）
    if [ "${DOWNLOAD_MODEL}" = true ]; then
        download_lagllama_model
    fi

    # 步骤 6: 验证安装
    verify_installation

    # 完成
    print_success_message
}

# ===========================
# 检查系统要求
# ===========================

check_system_requirements() {
    print_header "步骤 1: 检查系统要求"

    # 检查操作系统
    if [[ "$(uname)" != "Darwin" ]]; then
        print_error "MLX 仅支持 macOS，当前系统不兼容"
        exit 1
    fi
    print_success "操作系统: macOS"

    # 检查芯片架构
    ARCH=$(uname -m)
    if [[ "${ARCH}" == "arm64" ]]; then
        print_success "芯片架构: Apple Silicon (${ARCH})"
    else
        print_warning "芯片架构: ${ARCH} (非 Apple Silicon，MLX 性能可能不佳)"
    fi

    # 检查 Python 版本
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 未安装"
        print_info "请访问 https://www.python.org/downloads/ 安装 Python 3.10+"
        exit 1
    fi

    PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
    print_info "Python 版本: ${PYTHON_VERSION}"

    # 简单版本比较
    if [[ "$(printf '%s\n' "$PYTHON_MIN_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$PYTHON_MIN_VERSION" ]]; then
        print_error "Python 版本过低，需要 >=${PYTHON_MIN_VERSION}，当前为 ${PYTHON_VERSION}"
        exit 1
    fi
    print_success "Python 版本符合要求 (>=${PYTHON_MIN_VERSION})"

    # 检查磁盘空间
    AVAILABLE_SPACE=$(df -h . | awk 'NR==2 {print $4}' | sed 's/Gi//')
    print_info "可用磁盘空间: ${AVAILABLE_SPACE}GB"

    if (( $(echo "$AVAILABLE_SPACE < 10" | bc -l) )); then
        print_warning "磁盘空间不足 10GB，可能影响模型下载"
    fi
}

# ===========================
# 设置虚拟环境
# ===========================

setup_virtual_environment() {
    print_header "步骤 2: 设置 Python 虚拟环境"

    if [ -d "${VENV_DIR}" ]; then
        print_info "虚拟环境已存在: ${VENV_DIR}"
    else
        print_info "创建虚拟环境: ${VENV_DIR}"
        python3 -m venv "${VENV_DIR}"
        print_success "虚拟环境创建成功"
    fi

    # 激活虚拟环境
    print_info "激活虚拟环境"
    source "${VENV_DIR}/bin/activate"

    # 升级 pip
    print_info "升级 pip"
    pip install --upgrade pip --quiet

    print_success "虚拟环境已激活"
    print_info "Python 路径: $(which python)"
}

# ===========================
# 安装依赖
# ===========================

install_dependencies() {
    print_header "步骤 3: 安装依赖库"

    # 确保虚拟环境已激活
    if [ "${SKIP_VENV}" = false ]; then
        source "${VENV_DIR}/bin/activate"
    fi

    # 安装 MLX（最重要）
    print_info "安装 MLX..."
    pip install mlx>=0.30.0 --upgrade --quiet
    print_success "MLX 安装完成"

    # 安装 mlx-lm
    print_info "安装 mlx-lm..."
    pip install mlx-lm>=0.30.0 --upgrade --quiet
    print_success "mlx-lm 安装完成"

    # 安装项目依赖
    if [ -f "requirements.txt" ]; then
        print_info "安装 requirements.txt 中的依赖..."
        pip install -r requirements.txt --quiet
        print_success "项目依赖安装完成"
    else
        print_warning "requirements.txt 未找到，跳过"
    fi

    # 验证关键库
    print_info "验证关键库..."
    python -c "import mlx; import mlx_lm; import numpy; import pandas; print('✅ 关键库验证成功')"
}

# ===========================
# 创建目录结构
# ===========================

create_directory_structure() {
    print_header "步骤 4: 创建目录结构"

    DIRS=(
        "models"
        "adapters"
        "data/jsonl"
        "data/feather"
        "logs"
        "reports"
        "user_data/data/binance/futures"
    )

    for dir in "${DIRS[@]}"; do
        if [ ! -d "${dir}" ]; then
            mkdir -p "${dir}"
            print_success "创建目录: ${dir}"
        else
            print_info "目录已存在: ${dir}"
        fi
    done
}

# ===========================
# 下载 Lag-Llama 模型
# ===========================

download_lagllama_model() {
    print_header "步骤 5: 下载 Lag-Llama 模型"

    # 确保虚拟环境已激活
    if [ "${SKIP_VENV}" = false ]; then
        source "${VENV_DIR}/bin/activate"
    fi

    MODEL_DIR="./models/lag-llama"

    if [ -d "${MODEL_DIR}" ] && [ -f "${MODEL_DIR}/config.json" ]; then
        print_info "Lag-Llama 模型已存在，跳过下载"
        return
    fi

    print_info "开始下载 Lag-Llama 模型（可能需要 15-30 分钟）..."

    # 使用 mlx_lm 下载
    mlx_lm.download \
        --model time-series-foundation-models/lag-llama \
        --output-dir "${MODEL_DIR}"

    if [ $? -eq 0 ]; then
        print_success "Lag-Llama 模型下载完成"

        # 创建模型配置文件
        cat > ./models/model_config.json << 'EOF'
{
  "type": "lag-llama",
  "path": "./models/lag-llama",
  "source": "time-series-foundation-models/lag-llama",
  "dtype": "float16"
}
EOF
        print_success "模型配置文件已创建: models/model_config.json"
    else
        print_error "模型下载失败"
        print_info "您可以稍后手动运行: mlx_lm.download --model time-series-foundation-models/lag-llama --output-dir ./models/lag-llama"
    fi
}

# ===========================
# 验证安装
# ===========================

verify_installation() {
    print_header "步骤 6: 验证安装"

    # 确保虚拟环境已激活
    if [ "${SKIP_VENV}" = false ]; then
        source "${VENV_DIR}/bin/activate"
    fi

    # 运行验证脚本
    if [ -f "scripts/verify_environment.py" ]; then
        print_info "运行环境验证脚本..."
        python scripts/verify_environment.py
    else
        print_warning "验证脚本不存在，跳过自动验证"
        print_info "手动验证: python -c 'import mlx; import mlx_lm; print(\"✅ MLX 安装成功\")'"
    fi
}

# ===========================
# 成功消息
# ===========================

print_success_message() {
    print_header "安装完成 🎉"

    echo -e "${GREEN}所有步骤已完成！${NC}\n"

    echo "下一步操作："
    echo ""
    echo "1. 激活虚拟环境（如果尚未激活）："
    echo "   source .venv/bin/activate"
    echo ""

    if [ "${DOWNLOAD_MODEL}" = false ]; then
        echo "2. 下载 Lag-Llama 模型："
        echo "   mlx_lm.download --model time-series-foundation-models/lag-llama --output-dir ./models/lag-llama"
        echo ""
        echo "3. 生成 JSONL 训练数据："
    else
        echo "2. 生成 JSONL 训练数据："
    fi

    echo "   python scripts/generate_jsonl_data.py \\"
    echo "     --pairs BTC/USDT:USDT ETH/USDT:USDT SOL/USDT:USDT \\"
    echo "     --output ./data/jsonl/crypto_training.jsonl"
    echo ""

    if [ "${DOWNLOAD_MODEL}" = false ]; then
        echo "4. 开始 LoRA 微调："
    else
        echo "3. 开始 LoRA 微调："
    fi

    echo "   bash scripts/train_lagllama.sh"
    echo ""

    print_info "详细步骤请参考: scripts/QUICKSTART_LAGLLAMA.md"
}

# ===========================
# 执行主函数
# ===========================

main
