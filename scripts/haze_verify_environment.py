#!/usr/bin/env python3
"""
环境验证脚本 - 验证 Lag-Llama MLX LoRA 微调所需的所有依赖

功能：
1. 检查 Python 版本
2. 验证 MLX 和 mlx-lm 安装
3. 检查必要的目录结构
4. 验证数据文件存在性
5. 检查模型文件
6. 系统资源检查

使用方法：
    python scripts/verify_environment.py
    python scripts/verify_environment.py --verbose

Author: Haze Trading System
Date: 2026-01-18
"""

import sys
import os
import json
import platform
from pathlib import Path
from typing import Dict, List, Tuple

# 颜色输出
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

def print_header(text: str):
    """打印分节标题"""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'='*60}{Colors.RESET}\n")

def print_success(text: str):
    """打印成功消息"""
    print(f"{Colors.GREEN}✅ {text}{Colors.RESET}")

def print_error(text: str):
    """打印错误消息"""
    print(f"{Colors.RED}❌ {text}{Colors.RESET}")

def print_warning(text: str):
    """打印警告消息"""
    print(f"{Colors.YELLOW}⚠️  {text}{Colors.RESET}")

def print_info(text: str):
    """打印信息消息"""
    print(f"{Colors.BLUE}ℹ️  {text}{Colors.RESET}")

def check_python_version() -> bool:
    """检查 Python 版本"""
    print_header("检查 Python 版本")

    version = sys.version_info
    version_str = f"{version.major}.{version.minor}.{version.micro}"

    print(f"Python 版本: {version_str}")

    if version.major >= 3 and version.minor >= 10:
        print_success(f"Python 版本符合要求 (>=3.10)")
        return True
    else:
        print_error(f"Python 版本过低，需要 >=3.10，当前为 {version_str}")
        return False

def check_platform() -> bool:
    """检查运行平台"""
    print_header("检查运行平台")

    system = platform.system()
    machine = platform.machine()

    print(f"操作系统: {system}")
    print(f"芯片架构: {machine}")

    if system == "Darwin" and machine == "arm64":
        print_success("运行在 Apple Silicon Mac 上（最佳环境）")
        return True
    elif system == "Darwin":
        print_warning("运行在 Intel Mac 上，MLX 性能可能不佳")
        return True
    else:
        print_error("MLX 仅支持 macOS，当前系统不兼容")
        return False

def check_mlx_installation() -> bool:
    """检查 MLX 和 mlx-lm 安装"""
    print_header("检查 MLX 库安装")

    all_ok = True

    # 检查 MLX
    try:
        import mlx
        print_success(f"MLX 已安装 (版本: {mlx.__version__})")

        if mlx.__version__ >= "0.30.0":
            print_success(f"MLX 版本符合要求 (>=0.30.0)")
        else:
            print_warning(f"MLX 版本较低，建议升级到 >=0.30.0")
    except ImportError:
        print_error("MLX 未安装，请运行: pip install mlx")
        all_ok = False

    # 检查 mlx-lm
    try:
        import mlx_lm
        print_success(f"mlx-lm 已安装")

        # 检查关键模块
        try:
            from mlx_lm import load, generate
            print_success("mlx-lm 核心模块可用 (load, generate)")
        except ImportError as e:
            print_error(f"mlx-lm 核心模块导入失败: {e}")
            all_ok = False

    except ImportError:
        print_error("mlx-lm 未安装，请运行: pip install mlx-lm")
        all_ok = False

    # 检查其他依赖
    dependencies = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("pyarrow", "pyarrow"),
        ("huggingface_hub", "huggingface-hub"),
    ]

    print("\n检查其他依赖:")
    for module_name, package_name in dependencies:
        try:
            __import__(module_name)
            print_success(f"{package_name} 已安装")
        except ImportError:
            print_error(f"{package_name} 未安装")
            all_ok = False

    return all_ok

def check_directory_structure() -> bool:
    """检查项目目录结构"""
    print_header("检查目录结构")

    required_dirs = [
        "models",
        "adapters",
        "data/jsonl",
        "logs",
        "scripts",
        "user_data/data/binance/futures"
    ]

    all_ok = True
    project_root = Path("/Users/zhaoleon/Downloads/hazetrade")

    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists():
            print_success(f"目录存在: {dir_path}")
        else:
            print_warning(f"目录不存在: {dir_path} (将在需要时自动创建)")

    return all_ok

def check_model_files() -> Tuple[bool, Dict]:
    """检查模型文件"""
    print_header("检查 Lag-Llama 模型文件")

    project_root = Path("/Users/zhaoleon/Downloads/hazetrade")
    model_config_path = project_root / "models" / "model_config.json"

    # 检查模型配置文件
    if not model_config_path.exists():
        print_warning("模型配置文件不存在: models/model_config.json")
        print_info("请先下载 Lag-Llama 模型，参考 QUICKSTART_LAGLLAMA.md 步骤 2")
        return False, {}

    # 读取配置
    with open(model_config_path) as f:
        config = json.load(f)

    print_success(f"模型配置文件已找到")
    print(f"  类型: {config.get('type', 'unknown')}")
    print(f"  路径: {config.get('path', 'unknown')}")

    # 检查模型文件
    model_path = Path(config.get('path', ''))
    if not model_path.is_absolute():
        model_path = project_root / model_path

    if not model_path.exists():
        print_error(f"模型目录不存在: {model_path}")
        return False, config

    # 检查关键文件
    required_files = ["config.json", "weights.safetensors"]
    all_files_present = True

    for filename in required_files:
        file_path = model_path / filename
        if file_path.exists():
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print_success(f"  {filename} ({size_mb:.2f} MB)")
        else:
            print_error(f"  {filename} 缺失")
            all_files_present = False

    if all_files_present:
        print_success("Lag-Llama 模型文件完整")
        return True, config
    else:
        print_error("模型文件不完整，请重新下载")
        return False, config

def check_training_data() -> bool:
    """检查训练数据"""
    print_header("检查训练数据")

    project_root = Path("/Users/zhaoleon/Downloads/hazetrade")
    data_path = project_root / "data" / "jsonl" / "crypto_training.jsonl"

    if not data_path.exists():
        print_warning("训练数据不存在: data/jsonl/crypto_training.jsonl")
        print_info("请运行生成脚本: python scripts/generate_jsonl_data.py")
        return False

    # 统计行数
    with open(data_path) as f:
        line_count = sum(1 for _ in f)

    print_success(f"训练数据已找到: {line_count} 条样本")

    if line_count < 10000:
        print_warning(f"样本数 ({line_count}) 少于推荐的 10,000 条")
        print_info("建议下载更多历史数据后重新生成")
    else:
        print_success(f"样本数充足 (>= 10,000)")

    # 验证格式（检查前 3 行）
    print("\n验证数据格式（前 3 行）:")
    try:
        with open(data_path) as f:
            for i, line in enumerate(f):
                if i >= 3:
                    break
                data = json.loads(line)
                required_keys = ["input_features", "target_direction", "target_return"]
                if all(key in data for key in required_keys):
                    print_success(f"  样本 {i+1}: 格式正确")
                else:
                    print_error(f"  样本 {i+1}: 缺少必要字段")
                    return False
    except json.JSONDecodeError as e:
        print_error(f"JSONL 格式错误: {e}")
        return False

    return True

def check_scripts() -> bool:
    """检查关键脚本"""
    print_header("检查关键脚本")

    project_root = Path("/Users/zhaoleon/Downloads/hazetrade")

    scripts = [
        ("scripts/generate_jsonl_data.py", "JSONL 数据生成器"),
        ("scripts/train_lagllama.sh", "LoRA 训练脚本"),
        ("scripts/weekly_retrain.py", "每周自动训练"),
        ("scripts/auto_train.sh", "自动化包装脚本"),
    ]

    all_ok = True
    for script_path, description in scripts:
        full_path = project_root / script_path
        if full_path.exists():
            print_success(f"{description}: {script_path}")
        else:
            print_error(f"{description} 缺失: {script_path}")
            all_ok = False

    return all_ok

def check_system_resources() -> bool:
    """检查系统资源"""
    print_header("检查系统资源")

    try:
        import psutil

        # 内存
        mem = psutil.virtual_memory()
        mem_gb = mem.total / (1024**3)
        mem_available_gb = mem.available / (1024**3)

        print(f"总内存: {mem_gb:.2f} GB")
        print(f"可用内存: {mem_available_gb:.2f} GB")

        if mem_available_gb < 4:
            print_warning("可用内存较少，训练时可能需要减小 batch_size")
        else:
            print_success("内存充足")

        # 磁盘空间
        disk = psutil.disk_usage('/')
        disk_free_gb = disk.free / (1024**3)

        print(f"磁盘可用空间: {disk_free_gb:.2f} GB")

        if disk_free_gb < 10:
            print_warning("磁盘空间不足，建议至少保留 10GB")
        else:
            print_success("磁盘空间充足")

        return True

    except ImportError:
        print_info("psutil 未安装，跳过系统资源检查")
        return True

def main():
    """主函数"""
    print(f"{Colors.BOLD}Lag-Llama MLX LoRA 环境验证工具{Colors.RESET}")
    print(f"时间: {Colors.BLUE}{os.popen('date').read().strip()}{Colors.RESET}")

    results = {}

    # 执行所有检查
    results['python'] = check_python_version()
    results['platform'] = check_platform()
    results['mlx'] = check_mlx_installation()
    results['directories'] = check_directory_structure()
    results['model'], model_config = check_model_files()
    results['data'] = check_training_data()
    results['scripts'] = check_scripts()
    results['resources'] = check_system_resources()

    # 总结
    print_header("验证结果总结")

    passed = sum(results.values())
    total = len(results)

    print(f"通过: {passed}/{total}")

    if passed == total:
        print_success("\n所有检查通过！环境已就绪，可以开始训练 🚀")
        print_info("\n下一步:")
        print("  1. bash scripts/train_lagllama.sh")
        return 0
    else:
        print_warning(f"\n部分检查未通过 ({total - passed} 项)")
        print_info("\n请参考上方错误和警告信息进行修复")
        print_info("详细步骤请查看: scripts/QUICKSTART_LAGLLAMA.md")
        return 1

if __name__ == "__main__":
    sys.exit(main())
