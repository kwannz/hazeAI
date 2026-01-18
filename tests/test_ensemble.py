"""
📘 Ensemble 模块单元测试
====================================================================

测试覆盖：
1. EnsemblePredictor 初始化和加载
2. EnsemblePredictor 预测形状验证
3. 缺失特征时的异常处理
4. EnsembleTrainer 训练流程
5. 模型保存和加载完整性

作者：Claude Code
版本：v2.0-ml-ensemble
日期：2026-01-17
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import tempfile
import shutil

from haze.models.ensemble import (
    EnsemblePredictor,
    EnsembleTrainer,
    ModelMetadata,
)


# ==================== 测试夹具（Fixtures）====================

@pytest.fixture
def sample_dataset():
    """创建测试数据集"""
    np.random.seed(42)
    n_samples = 1000
    n_features = 50

    X = np.random.randn(n_samples, n_features)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)  # 线性可分

    # 划分数据集
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)

    return {
        "X_train": X[:train_size],
        "y_train": y[:train_size],
        "X_val": X[train_size:train_size+val_size],
        "y_val": y[train_size:train_size+val_size],
        "X_test": X[train_size+val_size:],
        "y_test": y[train_size+val_size:],
        "feature_names": [f"feature_{i}" for i in range(n_features)],
    }


@pytest.fixture
def ensemble_config():
    """创建 Ensemble 配置"""
    return {
        "mlp": {
            "hidden_sizes": [32, 16],
            "dropout": 0.1,
            "learning_rate": 1e-3,
            "epochs": 10,  # 测试用小epoch
            "batch_size": 256,
        },
        "xgboost": {
            "max_depth": 3,
            "learning_rate": 0.1,
            "n_estimators": 50,  # 测试用小树
            "subsample": 0.8,
        },
        "random_forest": {
            "n_estimators": 50,  # 测试用小树
            "max_depth": 10,
            "min_samples_split": 5,
        },
        "meta_learner": {
            "hidden_sizes": [16],
            "dropout": 0.0,
            "learning_rate": 5e-3,
            "epochs": 10,
        },
    }


@pytest.fixture
def trained_ensemble(sample_dataset, ensemble_config):
    """训练一个 Ensemble 模型并返回保存路径"""
    with tempfile.TemporaryDirectory() as temp_dir:
        output_dir = Path(temp_dir) / "ensemble_model"

        # 训练模型
        trainer = EnsembleTrainer(ensemble_config)
        trainer.train(sample_dataset, output_dir)

        yield output_dir

        # 清理会在上下文退出时自动完成


# ==================== 测试用例 ====================

class TestEnsembleTrainer:
    """测试 EnsembleTrainer"""

    def test_trainer_initialization(self, ensemble_config):
        """测试训练器初始化"""
        trainer = EnsembleTrainer(ensemble_config)
        assert trainer.config == ensemble_config

    def test_basic_training(self, sample_dataset, ensemble_config):
        """测试基础训练流程"""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "test_ensemble"

            trainer = EnsembleTrainer(ensemble_config)
            metrics = trainer.train(sample_dataset, output_dir)

            # 验证返回指标
            assert "mlp_metrics" in metrics
            assert "meta_metrics" in metrics
            assert "test_metrics" in metrics

            # 验证测试集指标存在
            assert "test_accuracy" in metrics["test_metrics"]
            assert "test_auc" in metrics["test_metrics"]

            # 验证模型文件已保存
            assert (output_dir / "mlp_model.pkl").exists()
            assert (output_dir / "xgb_model.pkl").exists()
            assert (output_dir / "rf_model.pkl").exists()
            assert (output_dir / "meta_model.pkl").exists()
            assert (output_dir / "metadata.json").exists()

    def test_training_with_small_dataset(self, ensemble_config):
        """测试小数据集训练（边界情况）"""
        # 创建极小数据集
        n_samples = 100
        n_features = 10

        X = np.random.randn(n_samples, n_features)
        y = (X[:, 0] > 0).astype(int)

        small_dataset = {
            "X_train": X[:70],
            "y_train": y[:70],
            "X_val": X[70:85],
            "y_val": y[70:85],
            "X_test": X[85:],
            "y_test": y[85:],
            "feature_names": [f"feature_{i}" for i in range(n_features)],
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "small_ensemble"

            trainer = EnsembleTrainer(ensemble_config)
            metrics = trainer.train(small_dataset, output_dir)

            # 即使数据小，也应该能完成训练
            assert "test_accuracy" in metrics["test_metrics"]


class TestEnsemblePredictor:
    """测试 EnsemblePredictor"""

    def test_predictor_initialization(self):
        """测试预测器初始化（应该失败，因为模型不存在）"""
        with tempfile.TemporaryDirectory() as temp_dir:
            fake_model_dir = Path(temp_dir) / "fake_model"
            fake_model_dir.mkdir()

            with pytest.raises(FileNotFoundError):
                EnsemblePredictor(fake_model_dir)

    def test_predictor_loading(self, sample_dataset, ensemble_config):
        """测试预测器加载训练好的模型"""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "ensemble_model"

            # 训练模型
            trainer = EnsembleTrainer(ensemble_config)
            trainer.train(sample_dataset, output_dir)

            # 加载模型
            predictor = EnsemblePredictor(output_dir)

            # 验证模型已加载
            assert predictor.mlp_model is not None
            assert predictor.xgb_model is not None
            assert predictor.rf_model is not None
            assert predictor.meta_model is not None

    def test_prediction_shape(self, sample_dataset, ensemble_config):
        """测试预测输出形状"""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "ensemble_model"

            # 训练模型
            trainer = EnsembleTrainer(ensemble_config)
            trainer.train(sample_dataset, output_dir)

            # 加载并预测
            predictor = EnsemblePredictor(output_dir, feature_names=sample_dataset["feature_names"])

            test_df = pd.DataFrame(
                sample_dataset["X_test"],
                columns=sample_dataset["feature_names"]
            )

            predictions = predictor.predict(test_df)

            # 验证输出形状
            assert len(predictions["long_signal"]) == len(test_df)
            assert len(predictions["short_signal"]) == len(test_df)
            assert len(predictions["mlp_pred"]) == len(test_df)
            assert len(predictions["xgb_pred"]) == len(test_df)
            assert len(predictions["rf_pred"]) == len(test_df)

            # 验证概率范围 [0, 1]
            assert np.all(predictions["long_signal"] >= 0)
            assert np.all(predictions["long_signal"] <= 1)
            assert np.all(predictions["short_signal"] >= 0)
            assert np.all(predictions["short_signal"] <= 1)

    def test_missing_features_raises_error(self, sample_dataset, ensemble_config):
        """测试缺失特征时抛出异常"""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "ensemble_model"

            # 训练模型
            trainer = EnsembleTrainer(ensemble_config)
            trainer.train(sample_dataset, output_dir)

            # 加载模型
            predictor = EnsemblePredictor(output_dir, feature_names=sample_dataset["feature_names"])

            # 创建缺失特征的 DataFrame
            incomplete_df = pd.DataFrame(
                sample_dataset["X_test"][:, :30],  # 只有30个特征
                columns=sample_dataset["feature_names"][:30]
            )

            # 应该抛出异常
            with pytest.raises(ValueError, match="缺失特征"):
                predictor.predict(incomplete_df)

    def test_prediction_consistency(self, sample_dataset, ensemble_config):
        """测试预测一致性（同样输入应得到同样输出）"""
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "ensemble_model"

            # 训练模型
            trainer = EnsembleTrainer(ensemble_config)
            trainer.train(sample_dataset, output_dir)

            # 加载模型
            predictor = EnsemblePredictor(output_dir, feature_names=sample_dataset["feature_names"])

            test_df = pd.DataFrame(
                sample_dataset["X_test"],
                columns=sample_dataset["feature_names"]
            )

            # 两次预测
            predictions1 = predictor.predict(test_df)
            predictions2 = predictor.predict(test_df)

            # 应该完全一致
            np.testing.assert_array_almost_equal(
                predictions1["long_signal"],
                predictions2["long_signal"]
            )


class TestModelMetadata:
    """测试 ModelMetadata"""

    def test_metadata_serialization(self):
        """测试元数据序列化"""
        metadata = ModelMetadata(
            task="classification",
            n_features=50,
            feature_names=["f1", "f2", "f3"],
            label_name="label",
            train_metrics={"accuracy": 0.85, "auc": 0.90},
            mlx_available=True,
        )

        # 转换为字典
        metadata_dict = metadata.to_dict()

        # 验证字段
        assert metadata_dict["task"] == "classification"
        assert metadata_dict["n_features"] == 50
        assert metadata_dict["train_metrics"]["accuracy"] == 0.85

        # 从字典恢复
        metadata_restored = ModelMetadata.from_dict(metadata_dict)

        assert metadata_restored.task == metadata.task
        assert metadata_restored.n_features == metadata.n_features
        assert metadata_restored.train_metrics == metadata.train_metrics


# ==================== 模块测试入口 ====================

if __name__ == "__main__":
    """
    运行测试

    用法：
        pytest tests/test_ensemble.py -v
        或
        python tests/test_ensemble.py
    """
    pytest.main([__file__, "-v", "--tb=short"])
