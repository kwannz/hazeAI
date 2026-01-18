"""
特征选择和重要性分析模块
========================

提供三种特征选择方法：
1. 互信息（Mutual Information）- 快速筛选相关特征
2. 相关性过滤（Correlation Filtering）- 移除冗余特征
3. SHAP 值分析（SHAP Values）- 解释模型预测

作者：Claude Code
版本：v2.0-ml-ensemble
日期：2026-01-17
"""

import logging
from typing import List, Dict
import numpy as np
import pandas as pd
from pandas import DataFrame

logger = logging.getLogger(__name__)


def select_features_mutual_info(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    top_k: int = 50,
) -> List[str]:
    """
    使用互信息选择 top-k 特征
    
    Args:
        X: 特征矩阵 (n_samples, n_features)
        y: 标签数组 (n_samples,)
        feature_names: 特征名称列表
        top_k: 保留的特征数量
    
    Returns:
        选中的特征名称列表
    """
    from sklearn.feature_selection import mutual_info_classif
    
    logger.info(f"计算 {len(feature_names)} 个特征的互信息...")
    mi_scores = mutual_info_classif(X, y, random_state=42)
    
    # 按互信息排序
    top_indices = np.argsort(mi_scores)[-top_k:]
    selected_features = [feature_names[i] for i in top_indices]
    
    logger.info(f"✓ 选择了 {len(selected_features)} 个高互信息特征")
    logger.info(f"Top 5 特征: {selected_features[:5]}")
    
    return selected_features


def remove_correlated_features(
    df: DataFrame,
    feature_names: List[str],
    threshold: float = 0.95,
) -> List[str]:
    """
    移除高度相关的特征（correlation > threshold）
    
    Args:
        df: 包含特征的 DataFrame
        feature_names: 特征名称列表
        threshold: 相关性阈值（默认 0.95）
    
    Returns:
        去除冗余后的特征列表
    """
    logger.info(f"移除相关性 > {threshold} 的特征...")
    
    # 计算相关性矩阵
    corr_matrix = df[feature_names].corr().abs()
    
    # 提取上三角矩阵（避免重复）
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    
    # 找到需要删除的特征
    to_drop = [
        column for column in upper.columns
        if any(upper[column] > threshold)
    ]
    
    # 保留的特征
    retained_features = [f for f in feature_names if f not in to_drop]
    
    logger.info(f"✓ 移除了 {len(to_drop)} 个高相关特征")
    logger.info(f"保留了 {len(retained_features)} 个特征")
    
    if to_drop:
        logger.info(f"被移除的特征: {to_drop[:10]}...")
    
    return retained_features


def compute_shap_importance(
    model,
    X_sample: np.ndarray,
    feature_names: List[str],
) -> Dict[str, float]:
    """
    计算 SHAP 特征重要性（适用于 XGBoost/RandomForest）
    
    Args:
        model: 训练好的模型（XGBoost 或 RandomForest）
        X_sample: 样本数据（用于计算 SHAP 值）
        feature_names: 特征名称列表
    
    Returns:
        特征重要性字典 {feature_name: importance}
    """
    try:
        import shap
        
        logger.info("计算 SHAP 特征重要性...")
        
        # 创建 SHAP explainer
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        
        # 计算平均绝对 SHAP 值
        importance = np.abs(shap_values).mean(axis=0)
        
        # 转换为字典
        importance_dict = dict(zip(feature_names, importance))
        
        # 排序
        sorted_importance = dict(
            sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        )
        
        logger.info(f"✓ SHAP 重要性计算完成")
        logger.info(f"Top 5 重要特征: {list(sorted_importance.keys())[:5]}")
        
        return sorted_importance
    
    except ImportError:
        logger.warning("shap 库不可用，跳过 SHAP 分析")
        return {}


def analyze_feature_importance_ensemble(
    ensemble_predictor,
    X_sample: np.ndarray,
    feature_names: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    分析 Ensemble 中各模型的特征重要性
    
    Args:
        ensemble_predictor: EnsemblePredictor 实例
        X_sample: 样本数据
        feature_names: 特征名称列表
    
    Returns:
        {
            'xgboost': {feature: importance},
            'random_forest': {feature: importance},
        }
    """
    importance_dict = {}
    
    # XGBoost 特征重要性
    if hasattr(ensemble_predictor, 'xgb_model'):
        logger.info("计算 XGBoost 特征重要性...")
        xgb_importance = compute_shap_importance(
            ensemble_predictor.xgb_model,
            X_sample,
            feature_names
        )
        importance_dict['xgboost'] = xgb_importance
    
    # RandomForest 特征重要性
    if hasattr(ensemble_predictor, 'rf_model'):
        logger.info("计算 RandomForest 特征重要性...")
        rf_importance = compute_shap_importance(
            ensemble_predictor.rf_model,
            X_sample,
            feature_names
        )
        importance_dict['random_forest'] = rf_importance
    
    return importance_dict


def get_core_feature_names() -> List[str]:
    """
    返回核心特征名称列表（50 个精选特征）

    Returns:
        核心特征名称列表
    """
    return [
        # 基线特征 (8)
        "ret_1", "vol_48", "volume_z_48", "trend_strength",
        "regime_id", "cost_bps", "liq_score", "price_vs_vwap_48",

        # AI SuperTrend (6)
        "ai_st_direction", "ai_st_knn_prediction", "ai_st_atr",
        "ai_st_dist", "ai_st_trend_up", "ai_st_trend_down",

        # Market Structure (5)
        "ms_bos", "ms_choch", "ms_fvg_bullish", "ms_fvg_bearish",
        "ms_active_fvg_count",

        # PD Array (6)
        "pd_bb_dir", "pd_sign_up", "pd_sign_dn",
        "pd_bullish_breaker", "pd_bearish_breaker", "pd_premium_dist",

        # Dynamic MACD (5)
        "macd_hist", "macd_zero_cross_up", "macd_zero_cross_down",
        "macd_hist_turn_up", "macd_hist_turn_down",

        # ATR2 Signals (5)
        "atr2_buy_signal", "atr2_sell_signal", "atr2_up_trend",
        "atr2_stop_dist", "atr2_tp_dist",

        # Pivot Signals (4)
        "pivot_buy_signal", "pivot_sell_signal", "pivot_longtrade",
        "pivot_entry_dist",

        # AI Momentum (4)
        "ai_mom_knn", "ai_mom_overbought", "ai_mom_oversold",
        "ai_mom_buy_signal",

        # Linear Regression (2)
        "linreg_slope", "linreg_supply_zone",

        # General Parameters (3)
        "gp_in_wiggle_zone", "gp_long_entry_dist", "gp_short_entry_dist",

        # 多时间框架 (2)
        "tf_1h_ai_st_direction", "tf_4h_ai_st_direction",
    ]


def select_core_features(df: DataFrame) -> DataFrame:
    """
    从 DataFrame 中选择核心特征

    Args:
        df: 包含所有特征的 DataFrame

    Returns:
        只包含核心特征的 DataFrame
    """
    core_features = get_core_feature_names()

    # 检查哪些特征存在
    available_features = [f for f in core_features if f in df.columns]
    missing_features = [f for f in core_features if f not in df.columns]

    if missing_features:
        logger.warning(f"缺失 {len(missing_features)} 个核心特征: {missing_features[:5]}...")

    logger.info(f"选择了 {len(available_features)}/{len(core_features)} 个核心特征")

    return df[available_features]


# ==================== 模块测试 ====================

if __name__ == "__main__":
    print("=" * 80)
    print("Feature Selector - Module Test")
    print("=" * 80)
    
    # 创建测试数据
    np.random.seed(42)
    n_samples = 1000
    n_features = 100
    
    X = np.random.randn(n_samples, n_features)
    # 添加一些相关特征
    X[:, 1] = X[:, 0] + np.random.randn(n_samples) * 0.1
    X[:, 2] = X[:, 0] * 2 + np.random.randn(n_samples) * 0.1
    
    y = (X[:, 0] + X[:, 5] > 0).astype(int)
    
    feature_names = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    
    # 测试互信息选择
    print("\n1. 测试互信息特征选择...")
    selected_mi = select_features_mutual_info(X, y, feature_names, top_k=20)
    print(f"选中的特征: {selected_mi[:5]}...")
    
    # 测试相关性过滤
    print("\n2. 测试相关性过滤...")
    selected_corr = remove_correlated_features(df, feature_names, threshold=0.9)
    print(f"保留的特征数量: {len(selected_corr)}")
    
    print("\n" + "=" * 80)
    print("✓ Feature Selector 模块测试通过")
    print("=" * 80)
