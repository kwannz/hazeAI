"""
Lag-Llama MLX 推理测试脚本

该脚本用于测试训练好的 Lag-Llama 模型的推理功能。

作者: HazeTrade Team
日期: 2026-01-18
"""

import mlx.core as mx
from pathlib import Path
import json
import argparse
import sys

sys.path.append(str(Path(__file__).parent.parent))
from haze.models.lag_llama_mlx import CustomLagLlama


def load_model(model_path: str) -> CustomLagLlama:
    """
    加载训练好的模型

    参数:
        model_path: 模型目录路径

    返回:
        加载了权重的模型实例
    """
    model_path = Path(model_path)

    # 加载配置
    config_path = model_path / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    with open(config_path, 'r') as f:
        config = json.load(f)

    # 创建模型
    model = CustomLagLlama(
        input_features=config.get('input_features', 12),
        hidden_size=config.get('hidden_size', 256),
        num_layers=config.get('num_layers', 4),
        num_heads=config.get('num_heads', 4)
    )

    # 加载权重
    weights_path = model_path / "model.npz"
    if not weights_path.exists():
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")

    # 加载权重到模型
    weights = mx.load(str(weights_path))
    model.update(weights)

    print(f"✅ 模型已从 {model_path} 加载")
    print(f"   参数数量: {model.get_num_params():,}")
    print(f"   Hidden size: {config.get('hidden_size', 256)}")
    print(f"   Num layers: {config.get('num_layers', 4)}")

    if 'val_accuracy' in config:
        print(f"   验证准确率: {config['val_accuracy']:.2%}")

    return model


def predict_single_sample(
    model: CustomLagLlama,
    features: list
) -> dict:
    """
    对单个样本进行预测

    参数:
        model: 模型实例
        features: 输入特征列表 [timestamp, coin_id, supertrend, fvg_dist, momentum, imbalance]

    返回:
        预测结果字典
    """
    # 准备输入
    x = mx.array([[features]], dtype=mx.float32)  # [1, 1, 6]

    # 推理
    dir_probs, ret_value = model(x)

    # 解析结果
    dir_probs_np = dir_probs[0].tolist()
    predicted_direction = int(mx.argmax(dir_probs[0]).item())
    predicted_return = float(ret_value[0, 0].item())

    # 方向映射：0=做多, 1=中性, 2=做空
    direction_map = {0: "做多 (LONG)", 1: "中性 (NEUTRAL)", 2: "做空 (SHORT)"}

    result = {
        'direction_probs': {
            '做多': dir_probs_np[0],
            '中性': dir_probs_np[1],
            '做空': dir_probs_np[2]
        },
        'predicted_direction': direction_map[predicted_direction],
        'predicted_return': predicted_return,
        'confidence': max(dir_probs_np)
    }

    return result


def test_batch_inference(
    model: CustomLagLlama,
    jsonl_path: str,
    num_samples: int = 10
):
    """
    批量测试推理

    参数:
        model: 模型实例
        jsonl_path: 测试数据路径
        num_samples: 测试样本数量
    """
    print("\n" + "=" * 80)
    print("📊 批量推理测试")
    print("=" * 80)

    # 加载测试数据
    test_data = []
    with open(jsonl_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            test_data.append(json.loads(line.strip()))

    print(f"\n加载 {len(test_data)} 条测试样本")

    # 统计预测准确率
    correct = 0
    total = len(test_data)

    for i, sample in enumerate(test_data):
        features = sample['input_features']
        true_direction = sample['target_direction']  # -1, 0, 1
        true_return = sample['target_return']

        # 预测
        result = predict_single_sample(model, features)

        # 转换预测方向：0→-1, 1→0, 2→1
        pred_map = {'做多 (LONG)': 1, '中性 (NEUTRAL)': 0, '做空 (SHORT)': -1}
        pred_direction = pred_map[result['predicted_direction']]

        # 检查是否正确
        is_correct = (pred_direction == true_direction)
        if is_correct:
            correct += 1

        # 打印前 5 个样本的详细信息
        if i < 5:
            print(f"\n样本 {i+1}:")
            print(f"  输入特征: {features}")
            print(f"  预测方向: {result['predicted_direction']} (置信度: {result['confidence']:.2%})")
            print(f"  真实方向: {['做空', '中性', '做多'][true_direction + 1]}")
            print(f"  预测回报: {result['predicted_return']:.4f}")
            print(f"  真实回报: {true_return:.4f}")
            print(f"  ✅ 正确" if is_correct else "  ❌ 错误")

    # 打印总体统计
    accuracy = correct / total
    print("\n" + "=" * 80)
    print("📈 批量推理结果:")
    print(f"  总样本数: {total}")
    print(f"  预测正确: {correct}")
    print(f"  准确率: {accuracy:.2%}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="测试 Lag-Llama 模型推理")

    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='模型目录路径（包含 model.npz 和 config.json）'
    )
    parser.add_argument(
        '--test-init-only',
        action='store_true',
        help='仅测试模型初始化'
    )
    parser.add_argument(
        '--test-jsonl',
        type=str,
        default=None,
        help='测试数据 JSONL 文件路径'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=10,
        help='批量测试样本数'
    )

    # 示例特征
    parser.add_argument(
        '--example',
        action='store_true',
        help='使用示例数据进行单次推理测试'
    )

    args = parser.parse_args()

    # 加载模型
    try:
        model = load_model(args.model_path)
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    # 仅测试初始化
    if args.test_init_only:
        print("\n✅ 模型初始化测试通过")
        return

    # 示例推理
    if args.example:
        print("\n" + "=" * 80)
        print("🔮 单次推理测试（示例数据）")
        print("=" * 80)

        # 示例特征：[timestamp, coin_id, 10个pySFG指标]
        example_features = [
            1704067200.0,  # 时间戳
            0.0,           # BTC (coin_id=0)
            1.0,           # SuperTrend 方向
            0.0015,        # FVG 距离
            72.0,          # 动量指标
            0.5,           # PD Array Level
            0.002,         # MACD值
            50000.0,       # Volume POC
            0.01,          # Linear Regression
            1.0,           # Pivot Signal
            0.005,         # ATR Signal
            0.18           # Imbalance
        ]

        print(f"\n输入特征: {example_features}")

        result = predict_single_sample(model, example_features)

        print(f"\n📊 预测结果:")
        print(f"  方向概率:")
        for direction, prob in result['direction_probs'].items():
            print(f"    {direction}: {prob:.2%}")
        print(f"\n  预测方向: {result['predicted_direction']}")
        print(f"  预测回报: {result['predicted_return']:.4f} ({result['predicted_return']*100:.2f}%)")
        print(f"  置信度: {result['confidence']:.2%}")

    # 批量推理测试
    if args.test_jsonl:
        if not Path(args.test_jsonl).exists():
            print(f"❌ 错误: 测试数据不存在 {args.test_jsonl}")
            return

        test_batch_inference(model, args.test_jsonl, args.num_samples)

    print("\n✅ 测试完成")


if __name__ == "__main__":
    main()
