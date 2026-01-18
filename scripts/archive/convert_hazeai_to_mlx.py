#!/usr/bin/env python3
"""
将 hazeai PyTorch 模型转换为 MLX 格式

功能：
1. 从 safetensors 加载 PyTorch 权重
2. 转换为 MLX 数组格式
3. 创建 MLX 兼容的 config.json
4. 保存为 MLX 格式

使用方法：
    python scripts/convert_hazeai_to_mlx.py \
        --input ./haze_models/hazeai \
        --output ./haze_models/hazeai_mlx

Author: Haze Trading System
Date: 2026-01-18
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict
import numpy as np

try:
    import mlx.core as mx
    import mlx.nn as nn
except ImportError:
    print("❌ MLX 未安装，请运行: pip install mlx")
    exit(1)

try:
    from safetensors import safe_open
except ImportError:
    print("❌ safetensors 未安装，请运行: pip install safetensors")
    exit(1)


def load_pytorch_weights(model_path: Path) -> Dict:
    """从 safetensors 加载 PyTorch 权重"""
    safetensors_path = model_path / "model.safetensors"

    if not safetensors_path.exists():
        raise FileNotFoundError(f"找不到模型文件: {safetensors_path}")

    print(f"📂 加载 PyTorch 权重: {safetensors_path}")

    weights = {}
    with safe_open(safetensors_path, framework="pt") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            # 转换为 numpy，然后转为 MLX
            weights[key] = np.array(tensor.cpu().numpy())

    print(f"✅ 加载了 {len(weights)} 个权重张量")
    return weights


def convert_weights_to_mlx(weights: Dict) -> Dict:
    """将 PyTorch 权重转换为 MLX 格式"""
    print("🔄 转换权重为 MLX 格式...")

    mlx_weights = {}
    for key, value in weights.items():
        # 转换为 MLX 数组
        mlx_weights[key] = mx.array(value)

    print(f"✅ 转换完成: {len(mlx_weights)} 个张量")
    return mlx_weights


def create_mlx_config(metadata: Dict) -> Dict:
    """根据 metadata 创建 MLX config.json"""
    print("📝 创建 MLX 配置文件...")

    # 从 metadata 提取模型配置
    config = {
        "architectures": ["HazeAIModel"],
        "model_type": "hazeai",
        "torch_dtype": "float32",

        # 从 metadata 提取的参数
        "hidden_size": 144,  # 从 embed_inputs.weight shape 推断
        "num_hidden_layers": 6,  # 需要从权重中计算
        "num_attention_heads": 4,  # 144 / 36 = 4
        "intermediate_size": 512,  # 从 mlp.gate_proj.weight shape 推断

        # 输入输出配置
        "input_dim": metadata.get("input_dim", 600),
        "n_timeframes": metadata.get("n_timeframes", 12),
        "n_features": metadata.get("n_features", 50),
        "n_horizons": metadata.get("n_horizons", 12),

        "vocab_size": 92,  # 从 embed_inputs.weight shape[1] 推断
        "max_position_embeddings": 2048,

        # Transformer 配置
        "hidden_act": "silu",
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-6,
        "use_cache": True,
        "pad_token_id": None,
        "bos_token_id": 1,
        "eos_token_id": 2,

        # 自定义字段
        "timeframes": metadata.get("timeframes", []),
        "horizons": metadata.get("horizons", []),
        "feature_names": metadata.get("feature_names", []),
    }

    return config


def count_layers(weights: Dict) -> int:
    """计算模型层数"""
    layer_indices = set()
    for key in weights.keys():
        if "layers." in key:
            # 提取层索引，例如 "model.layers.0.xxx" -> 0
            parts = key.split(".")
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts):
                    try:
                        layer_indices.add(int(parts[i + 1]))
                    except ValueError:
                        pass

    return len(layer_indices)


def save_mlx_model(mlx_weights: Dict, config: Dict, output_path: Path):
    """保存 MLX 格式模型"""
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"💾 保存 MLX 模型到: {output_path}")

    # 保存权重
    weights_path = output_path / "weights.npz"
    mx.savez(str(weights_path), **mlx_weights)
    print(f"  ✅ 权重已保存: weights.npz ({len(mlx_weights)} 个张量)")

    # 保存配置
    config_path = output_path / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"  ✅ 配置已保存: config.json")

    # 创建 tokenizer 配置（空的，因为这是时序模型）
    tokenizer_config = {
        "model_type": "hazeai",
        "tokenizer_class": "PreTrainedTokenizerFast"
    }
    tokenizer_path = output_path / "tokenizer_config.json"
    with open(tokenizer_path, 'w') as f:
        json.dump(tokenizer_config, f, indent=2)
    print(f"  ✅ Tokenizer 配置已保存: tokenizer_config.json")


def main():
    parser = argparse.ArgumentParser(description="转换 hazeai PyTorch 模型为 MLX 格式")
    parser.add_argument('--input', default='./haze_models/hazeai', help='输入模型目录')
    parser.add_argument('--output', default='./haze_models/hazeai_mlx', help='输出 MLX 模型目录')

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    print("="*60)
    print("hazeai PyTorch -> MLX 转换工具")
    print("="*60)
    print(f"输入: {input_path}")
    print(f"输出: {output_path}")
    print("="*60)

    # 1. 加载 metadata
    metadata_path = input_path / "metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            metadata = json.load(f)
        print(f"✅ 加载 metadata: {metadata.get('model_type', 'unknown')}")
    else:
        metadata = {}
        print("⚠️  metadata.json 不存在，使用默认配置")

    # 2. 加载 PyTorch 权重
    weights = load_pytorch_weights(input_path)

    # 3. 转换为 MLX
    mlx_weights = convert_weights_to_mlx(weights)

    # 4. 创建配置
    num_layers = count_layers(weights)
    print(f"📊 检测到 {num_layers} 层 Transformer")

    config = create_mlx_config(metadata)
    config["num_hidden_layers"] = num_layers

    # 5. 保存
    save_mlx_model(mlx_weights, config, output_path)

    # 6. 复制 metadata 和其他文件
    if metadata_path.exists():
        shutil.copy(metadata_path, output_path / "metadata.json")
        print("  ✅ 已复制 metadata.json")

    print("\n" + "="*60)
    print("✅ 转换完成！")
    print("="*60)
    print(f"\nMLX 模型保存在: {output_path}")
    print("\n下一步：")
    print(f"  1. 验证转换: ls -lh {output_path}")
    print(f"  2. 测试加载: python -c 'import mlx.core as mx; w = mx.load(\"{output_path}/weights.npz\")'")
    print(f"  3. 开始微调: mlx_lm.lora --model {output_path} ...")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
