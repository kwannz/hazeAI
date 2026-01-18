"""
PyTorch Lag-Llama 权重加载工具

该脚本用于将 PyTorch 版本的 Lag-Llama 权重加载到自定义 MLX 模型中。
注意：由于架构差异，可能需要手动调整权重映射。

作者: HazeTrade Team
日期: 2026-01-18
"""

import mlx.core as mx
import numpy as np
from pathlib import Path
from typing import Dict, Any
import json


def load_pytorch_safetensors(safetensors_path: str) -> Dict[str, mx.array]:
    """
    从 safetensors 文件加载 PyTorch 权重

    参数:
        safetensors_path: safetensors 文件路径

    返回:
        权重字典 (MLX 数组格式)
    """
    try:
        from safetensors import safe_open
    except ImportError:
        raise ImportError("请安装 safetensors: pip install safetensors")

    weights = {}
    with safe_open(safetensors_path, framework="pt") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            # 转换为 numpy，然后转为 MLX 数组
            weights[key] = mx.array(np.array(tensor.cpu().numpy()))

    return weights


def load_pytorch_checkpoint(ckpt_path: str) -> Dict[str, mx.array]:
    """
    从 PyTorch checkpoint (.ckpt) 文件加载权重

    参数:
        ckpt_path: checkpoint 文件路径

    返回:
        权重字典 (MLX 数组格式)
    """
    try:
        import torch
    except ImportError:
        raise ImportError("请安装 PyTorch: pip install torch")

    # 加载 checkpoint（使用 CPU）
    checkpoint = torch.load(ckpt_path, map_location='cpu')

    # 提取 state_dict
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint

    # 转换为 MLX 数组
    weights = {}
    for key, value in state_dict.items():
        weights[key] = mx.array(np.array(value.cpu().numpy()))

    return weights


def print_weight_keys(weights: Dict[str, mx.array]):
    """
    打印权重字典的键和形状，用于调试

    参数:
        weights: 权重字典
    """
    print("=" * 80)
    print("PyTorch 模型权重结构:")
    print("=" * 80)
    for key, value in weights.items():
        print(f"{key:60s} {value.shape}")
    print("=" * 80)


def map_weights_to_custom_model(
    pytorch_weights: Dict[str, mx.array],
    custom_model
) -> Dict[str, Any]:
    """
    将 PyTorch 权重映射到自定义 MLX 模型

    参数:
        pytorch_weights: PyTorch 权重字典
        custom_model: 自定义 MLX 模型实例

    返回:
        映射后的权重字典（适用于 custom_model）
    """
    # 注意：这是一个模板函数，需要根据实际的权重键名进行调整
    # Lag-Llama 原始模型的权重键名可能与我们的自定义模型不同

    # 获取自定义模型的参数结构
    model_params = custom_model.parameters()

    print("\n自定义模型参数结构:")
    print("=" * 80)

    def print_params(params, prefix=""):
        """递归打印参数结构"""
        if isinstance(params, dict):
            for key, value in params.items():
                print_params(value, f"{prefix}{key}.")
        elif isinstance(params, list):
            for i, item in enumerate(params):
                print_params(item, f"{prefix}[{i}].")
        elif hasattr(params, 'shape'):
            print(f"{prefix[:-1]:60s} {params.shape}")

    print_params(model_params)
    print("=" * 80)

    # 权重映射示例（需要根据实际情况调整）
    mapped_weights = {}

    # TODO: 实现具体的权重映射逻辑
    # 示例：
    # mapped_weights['embedding']['weight'] = pytorch_weights['model.embed.weight']
    # mapped_weights['transformer_layers'][0]['self_attn']['q_proj']['weight'] = ...

    print("\n⚠️  警告: 权重映射功能尚未完全实现")
    print("需要根据 PyTorch Lag-Llama 的具体权重键名进行手动映射")

    return mapped_weights


def save_mlx_weights(weights: Dict[str, Any], output_path: str):
    """
    保存 MLX 格式的权重

    参数:
        weights: 权重字典
        output_path: 输出文件路径
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 使用 MLX 的权重保存功能
    mx.savez(str(output_path), **weights)

    print(f"\n✅ MLX 权重已保存到: {output_path}")


def main():
    """主函数：演示权重加载流程"""
    import argparse

    parser = argparse.ArgumentParser(description="加载 PyTorch Lag-Llama 权重")
    parser.add_argument(
        "--pytorch-model",
        type=str,
        default="./haze_models/lag-llama_original/model.safetensors",
        help="PyTorch 模型路径 (safetensors 或 .ckpt)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./haze_models/lag-llama_mlx/weights.npz",
        help="MLX 权重输出路径"
    )
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="仅打印权重结构，不进行映射"
    )

    args = parser.parse_args()

    # 检查文件是否存在
    model_path = Path(args.pytorch_model)
    if not model_path.exists():
        print(f"❌ 错误: 文件不存在 {model_path}")
        return

    # 加载 PyTorch 权重
    print(f"🔄 加载 PyTorch 权重: {model_path}")
    if model_path.suffix == '.safetensors':
        weights = load_pytorch_safetensors(str(model_path))
    elif model_path.suffix == '.ckpt':
        weights = load_pytorch_checkpoint(str(model_path))
    else:
        print(f"❌ 不支持的文件格式: {model_path.suffix}")
        return

    # 打印权重结构
    print_weight_keys(weights)

    if args.print_only:
        print("\n✅ 仅打印模式，完成")
        return

    # 创建自定义模型
    from haze.models.lag_llama_mlx import create_model

    print("\n🔄 创建自定义 MLX 模型...")
    custom_model = create_model()

    # 映射权重
    print("\n🔄 映射权重到自定义模型...")
    mapped_weights = map_weights_to_custom_model(weights, custom_model)

    # 保存 MLX 权重
    if mapped_weights:
        save_mlx_weights(mapped_weights, args.output)
    else:
        print("\n⚠️  未生成映射权重（功能未完全实现）")

    print("\n" + "=" * 80)
    print("提示：")
    print("1. 权重映射需要手动实现，因为架构可能不完全匹配")
    print("2. 对于加密货币预测，建议从随机初始化开始训练")
    print("3. 使用 --print-only 查看原始权重结构")
    print("=" * 80)


if __name__ == "__main__":
    main()
