#!/usr/bin/env python3
"""
将 Lag-Llama PyTorch 模型转换为 MLX 格式

功能：
1. 从 safetensors/checkpoint 加载 Lag-Llama 权重
2. 转换为 MLX 兼容格式
3. 创建标准 HuggingFace 配置
4. 保存为 hazeai_lag-llama

使用方法：
    python scripts/convert_lagllama_to_mlx.py \
        --input ./haze_models/lag-llama_original \
        --output ./haze_models/hazeai_lag-llama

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
except ImportError:
    print("❌ MLX 未安装，请运行: pip install mlx")
    exit(1)

try:
    from safetensors import safe_open
    from safetensors.numpy import save_file
except ImportError:
    print("❌ safetensors 未安装，请运行: pip install safetensors")
    exit(1)


def load_weights(model_path: Path) -> Dict:
    """加载 Lag-Llama 权重"""
    safetensors_path = model_path / "model.safetensors"

    if not safetensors_path.exists():
        raise FileNotFoundError(f"找不到 model.safetensors: {safetensors_path}")

    print(f"📂 加载 Lag-Llama 权重: {safetensors_path}")

    weights = {}
    with safe_open(safetensors_path, framework="pt") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)
            weights[key] = np.array(tensor.cpu().numpy())

    print(f"✅ 加载了 {len(weights)} 个权重张量")
    return weights


def count_layers(weights: Dict) -> int:
    """计算 Transformer 层数"""
    layer_indices = set()
    for key in weights.keys():
        if "layers." in key or "layer." in key:
            parts = key.split(".")
            for i, part in enumerate(parts):
                if part in ["layers", "layer"] and i + 1 < len(parts):
                    try:
                        layer_indices.add(int(parts[i + 1]))
                    except ValueError:
                        pass
    return max(layer_indices) + 1 if layer_indices else 0


def infer_model_config(weights: Dict) -> Dict:
    """从权重推断模型配置"""
    print("🔍 分析模型结构...")

    # 查找 embedding 层
    embed_keys = [k for k in weights.keys() if "embed" in k.lower()]

    # 查找注意力层
    attn_keys = [k for k in weights.keys() if "attn" in k.lower() or "attention" in k.lower()]

    # 推断维度
    hidden_size = None
    for key in weights.keys():
        if "embed" in key.lower() and "weight" in key:
            shape = weights[key].shape
            if len(shape) == 2:
                hidden_size = max(shape)
                break

    if hidden_size is None:
        # 从注意力层推断
        for key in attn_keys:
            if "weight" in key:
                shape = weights[key].shape
                if len(shape) == 2:
                    hidden_size = shape[0]
                    break

    # 查找 MLP 层获取 intermediate_size
    intermediate_size = None
    for key in weights.keys():
        if "mlp" in key.lower() and ("gate" in key or "up" in key):
            shape = weights[key].shape
            if len(shape) == 2:
                intermediate_size = max(shape)
                break

    num_layers = count_layers(weights)

    print(f"  检测到 {num_layers} 层 Transformer")
    print(f"  hidden_size: {hidden_size}")
    print(f"  intermediate_size: {intermediate_size}")

    config = {
        "architectures": ["LagLlamaModel"],
        "model_type": "lag-llama",
        "torch_dtype": "float32",

        # Transformer 配置
        "hidden_size": hidden_size or 144,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "intermediate_size": intermediate_size or 512,

        # 位置编码
        "max_position_embeddings": 2048,
        "rope_theta": 10000.0,

        # 激活函数和正则化
        "hidden_act": "silu",
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-6,

        # 其他配置
        "use_cache": True,
        "vocab_size": 32000,  # Lag-Llama specific
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,

        # Lag-Llama 特定配置
        "time_series_config": {
            "prediction_length": 24,
            "context_length": 32,
            "num_feat_dynamic_real": 0,
            "num_feat_static_cat": 0,
            "num_feat_static_real": 0,
            "scaling": True
        }
    }

    return config


def create_tokenizer_config() -> Dict:
    """创建 tokenizer 配置（时序模型不需要真正的 tokenizer）"""
    return {
        "model_type": "lag-llama",
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>"
    }


def save_mlx_model(weights: Dict, config: Dict, output_path: Path):
    """保存为 MLX 格式"""
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n💾 保存 MLX 模型到: {output_path}")

    # 1. 保存为 safetensors（MLX 兼容）
    safetensors_path = output_path / "model.safetensors"
    save_file(weights, str(safetensors_path))
    print(f"  ✅ 权重已保存: model.safetensors ({len(weights)} 个张量)")

    # 2. 保存配置
    config_path = output_path / "config.json"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"  ✅ 配置已保存: config.json")

    # 3. 保存 tokenizer 配置
    tokenizer_config = create_tokenizer_config()
    tokenizer_path = output_path / "tokenizer_config.json"
    with open(tokenizer_path, 'w') as f:
        json.dump(tokenizer_config, f, indent=2)
    print(f"  ✅ Tokenizer 配置已保存")

    # 4. 创建 generation_config.json
    generation_config = {
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "max_length": 2048,
        "do_sample": False
    }
    gen_config_path = output_path / "generation_config.json"
    with open(gen_config_path, 'w') as f:
        json.dump(generation_config, f, indent=2)
    print(f"  ✅ Generation 配置已保存")


def main():
    parser = argparse.ArgumentParser(description="转换 Lag-Llama 为 MLX 格式")
    parser.add_argument('--input', default='./haze_models/lag-llama_original',
                       help='输入 Lag-Llama 模型目录')
    parser.add_argument('--output', default='./haze_models/hazeai_lag-llama',
                       help='输出 MLX 模型目录')

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    print("="*70)
    print("Lag-Llama → MLX 转换工具 (hazeai_lag-llama)")
    print("="*70)
    print(f"输入: {input_path}")
    print(f"输出: {output_path}")
    print("="*70)

    # 1. 加载权重
    weights = load_weights(input_path)

    # 2. 推断配置
    config = infer_model_config(weights)

    # 3. 保存 MLX 格式
    save_mlx_model(weights, config, output_path)

    # 4. 复制 README
    readme_src = input_path / "README.md"
    if readme_src.exists():
        shutil.copy(readme_src, output_path / "README.md")
        print(f"  ✅ 已复制 README.md")

    print("\n" + "="*70)
    print("✅ 转换完成！")
    print("="*70)
    print(f"\nMLX 模型保存在: {output_path}")
    print(f"模型名称: hazeai_lag-llama")
    print(f"层数: {config['num_hidden_layers']}")
    print(f"hidden_size: {config['hidden_size']}")

    print("\n下一步：")
    print(f"  1. 验证模型: ls -lh {output_path}")
    print(f"  2. 更新配置: vim models/model_config.json")
    print(f"  3. 开始微调: mlx_lm.lora --model {output_path} ...")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
