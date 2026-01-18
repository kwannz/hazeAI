"""
MLX模型可解释性工具

本模块为MLX训练的神经网络提供特征重要性分析,作为SHAP的替代方案。
SHAP仅支持树模型(XGBoost, RandomForest),不支持MLX/PyTorch等深度学习框架。

核心方法:
- compute_gradient_importance(): 基于梯度的特征重要性计算
- select_top_k_features(): 选择Top-K最重要特征
- compare_importance_methods(): 比较不同重要性评估方法

实现原理:
特征重要性 = mean(|∂output/∂feature|)

通过计算模型输出对每个输入特征的梯度,评估该特征对预测结果的影响程度。
梯度绝对值越大,说明该特征对模型输出的影响越显著。

Author: Haze Trading System
Date: 2026-01-18
"""

import logging
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

logger = logging.getLogger(__name__)


def compute_gradient_importance(
    model: nn.Module,
    X: mx.array,
    feature_names: List[str],
    task: str = 'direction',  # 'direction' or 'return'
) -> Dict[str, float]:
    """
    计算基于梯度的特征重要性.

    使用MLX的自动微分功能,计算模型输出对每个输入特征的梯度。
    梯度的绝对值反映了该特征对模型预测的影响程度。

    Args:
        model: 训练好的MLX模型 (nn.Module)
        X: 验证集特征数组 (n_samples, n_timeframes, n_features)
        feature_names: 特征名称列表,长度应等于 n_features
        task: 目标任务类型
            - 'direction': 方向分类任务 (二分类)
            - 'return': 收益率回归任务

    Returns:
        特征重要性字典 {feature_name: importance_score}
        重要性分数已归一化到 [0, 1] 且按降序排列

    Raises:
        ValueError: 如果 feature_names 长度与 X 的特征维度不匹配

    Example:
        >>> importance = compute_gradient_importance(
        ...     model=trained_model,
        ...     X=X_val,  # shape: (23809, 6, 50)
        ...     feature_names=feature_list,  # len: 50
        ...     task='direction'
        ... )
        >>> print(importance['ret_1'])  # 0.0523
    """
    logger.info(f"计算梯度重要性 (任务: {task})")

    # 验证输入维度
    if len(feature_names) != X.shape[2]:
        raise ValueError(
            f"特征名称数量 ({len(feature_names)}) 与数据特征维度 ({X.shape[2]}) 不匹配"
        )

    # 定义梯度计算函数
    def model_output(x):
        """
        提取目标任务的模型输出并计算平均值.

        Args:
            x: 输入特征 (n_samples, n_timeframes, n_features)

        Returns:
            标量值 (batch平均输出)
        """
        outputs = model(x)

        if task == 'direction':
            # 分类任务: 使用direction输出的平均值
            return outputs['direction'].mean()
        elif task == 'return':
            # 回归任务: 使用return输出的平均值
            return outputs['return'].mean()
        else:
            raise ValueError(f"不支持的任务类型: {task}, 仅支持 'direction' 或 'return'")

    # 计算梯度 (使用MLX自动微分)
    grad_fn = mx.grad(model_output)
    gradients = grad_fn(X)  # Shape: (n_samples, n_timeframes, n_features)

    logger.debug(f"梯度形状: {gradients.shape}")

    # 计算每个特征的平均绝对梯度
    # 聚合方式: 先对样本和时间框架取平均,得到每个特征的全局重要性
    importance_per_feature = mx.abs(gradients).mean(axis=(0, 1))  # Shape: (n_features,)

    # 归一化到 [0, 1]
    total_importance = importance_per_feature.sum()
    if total_importance > 0:
        importance_per_feature = importance_per_feature / total_importance
    else:
        logger.warning("所有特征的梯度总和为0,使用均匀分布")
        importance_per_feature = mx.ones_like(importance_per_feature) / len(feature_names)

    # 构建字典 {feature_name: importance_score}
    importance_dict = {
        name: float(importance_per_feature[i])
        for i, name in enumerate(feature_names)
    }

    # 按重要性降序排序
    importance_dict = dict(sorted(
        importance_dict.items(),
        key=lambda x: x[1],
        reverse=True
    ))

    # 记录Top-5特征
    top5_features = list(importance_dict.keys())[:5]
    top5_scores = [importance_dict[f] for f in top5_features]
    logger.info(f"Top-5 重要特征:")
    for i, (feat, score) in enumerate(zip(top5_features, top5_scores), 1):
        logger.info(f"  {i}. {feat}: {score:.4f}")

    return importance_dict


def select_top_k_features(
    importance_dict: Dict[str, float],
    k: int = 40,
) -> List[str]:
    """
    选择Top-K最重要的特征.

    从特征重要性字典中提取前k个最重要的特征名称。

    Args:
        importance_dict: 特征重要性字典 {feature_name: score}
        k: 选择前k个特征 (默认: 40)

    Returns:
        特征名称列表 (按重要性降序排列)

    Example:
        >>> importance = {'ret_1': 0.05, 'vol_48': 0.04, 'ma_12': 0.03, ...}
        >>> top_features = select_top_k_features(importance, k=40)
        >>> len(top_features)  # 40
    """
    # 按重要性降序排序
    sorted_features = sorted(
        importance_dict.items(),
        key=lambda x: x[1],
        reverse=True
    )

    # 提取前k个特征名
    top_k = [name for name, _ in sorted_features[:k]]

    logger.info(f"选择Top-{k}特征:")
    logger.info(f"  前10名: {top_k[:10]}")
    logger.info(f"  第{k}名重要性: {sorted_features[k-1][1]:.4f}")

    return top_k


def compare_importance_methods(
    gradient_importance: Dict[str, float],
    mi_importance: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    """
    比较梯度重要性和互信息重要性两种方法的结果.

    将两种方法的Top-20特征进行对比,识别:
    1. 两种方法都认为重要的特征 (高置信度)
    2. 仅梯度方法认为重要的特征 (模型特定)
    3. 仅互信息方法认为重要的特征 (统计显著但模型未利用)

    Args:
        gradient_importance: 梯度重要性字典 {feature: score}
        mi_importance: 互信息重要性字典 {feature: score}

    Returns:
        分类结果字典:
        {
            'both_high': {feat: avg_score, ...},      # 两种方法都高
            'gradient_only': {feat: score, ...},      # 仅梯度高
            'mi_only': {feat: score, ...},            # 仅MI高
        }

    Example:
        >>> comparison = compare_importance_methods(grad_imp, mi_imp)
        >>> print(f"共识特征: {len(comparison['both_high'])}")  # 12
        >>> print(f"模型特定: {len(comparison['gradient_only'])}")  # 8
        >>> print(f"统计显著未用: {len(comparison['mi_only'])}")  # 8
    """
    # 提取Top-20特征集合
    grad_top20 = set(list(gradient_importance.keys())[:20])
    mi_top20 = set(list(mi_importance.keys())[:20])

    # 计算交集和差集
    both_high = grad_top20 & mi_top20
    gradient_only = grad_top20 - mi_top20
    mi_only = mi_top20 - grad_top20

    # 构建结果字典
    result = {
        'both_high': {
            f: (gradient_importance[f] + mi_importance[f]) / 2
            for f in both_high
        },
        'gradient_only': {
            f: gradient_importance[f]
            for f in gradient_only
        },
        'mi_only': {
            f: mi_importance[f]
            for f in mi_only
        },
    }

    # 对每个类别按重要性排序
    for category in result:
        result[category] = dict(sorted(
            result[category].items(),
            key=lambda x: x[1],
            reverse=True
        ))

    # 记录对比结果
    logger.info(f"\n特征重要性方法对比:")
    logger.info(f"  两方法都认为重要: {len(both_high)} 个特征")
    logger.info(f"    {list(result['both_high'].keys())[:5]}...")
    logger.info(f"  仅梯度方法认为重要: {len(gradient_only)} 个特征")
    logger.info(f"    {list(result['gradient_only'].keys())[:5]}...")
    logger.info(f"  仅互信息方法认为重要: {len(mi_only)} 个特征")
    logger.info(f"    {list(result['mi_only'].keys())[:5]}...")

    return result


def visualize_importance(
    importance_dict: Dict[str, float],
    top_k: int = 20,
    save_path: Optional[str] = None,
) -> None:
    """
    可视化特征重要性 (可选功能,需要matplotlib).

    绘制Top-K特征的重要性柱状图。

    Args:
        importance_dict: 特征重要性字典
        top_k: 显示前k个特征 (默认: 20)
        save_path: 保存图片路径 (可选)

    Note:
        需要安装 matplotlib: pip install matplotlib
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib未安装,无法可视化重要性")
        return

    # 提取Top-K特征
    sorted_features = sorted(
        importance_dict.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]

    features = [f for f, _ in sorted_features]
    scores = [s for _, s in sorted_features]

    # 绘制柱状图
    plt.figure(figsize=(12, 6))
    plt.barh(range(len(features)), scores, color='steelblue')
    plt.yticks(range(len(features)), features)
    plt.xlabel('Importance Score')
    plt.title(f'Top-{top_k} Feature Importance')
    plt.gca().invert_yaxis()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"重要性图表已保存: {save_path}")
    else:
        plt.show()


# === 示例用法 ===
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    logger.info("MLX梯度重要性工具示例")

    # 模拟数据
    n_samples, n_timeframes, n_features = 1000, 6, 50
    X_dummy = mx.random.normal(shape=(n_samples, n_timeframes, n_features))

    feature_names = [f'feature_{i}' for i in range(n_features)]

    # 模拟简单模型
    class DummyModel(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.linear = nn.Linear(input_dim, 2)

        def __call__(self, x):
            x_flat = x.reshape(x.shape[0], -1)
            out = self.linear(x_flat)
            return {
                'direction': out[:, 0:1],
                'return': out[:, 1:2],
            }

    model = DummyModel(input_dim=n_timeframes * n_features)

    # 计算梯度重要性
    importance = compute_gradient_importance(
        model=model,
        X=X_dummy,
        feature_names=feature_names,
        task='direction',
    )

    # 选择Top-40特征
    top_features = select_top_k_features(importance, k=40)

    logger.info(f"\n选择了 {len(top_features)} 个重要特征")
    logger.info(f"前10个: {top_features[:10]}")
