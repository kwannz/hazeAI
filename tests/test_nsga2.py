import pytest
import numpy as np
from pathlib import Path

from haze.models.nsga2_optimizer import NSGA2Optimizer, EnsembleOptimizationProblem


def test_nsga2_optimizer_initialization():
    """测试 NSGA2Optimizer 初始化"""
    config_template = {}
    param_space = {
        "mlp": {"hidden_sizes": [[32, 16], [64, 32]]},
        "xgboost": {"max_depth": [3, 5, 7]},
    }

    optimizer = NSGA2Optimizer(config_template, param_space)
    assert optimizer.param_space == param_space


def test_hyperparameter_decoding():
    """测试超参数编码/解码"""
    config_template = {}
    param_space = {
        "mlp": {
            "hidden_sizes": [[32, 16], [64, 32]],
            "dropout": (0.0, 0.3),
        },
    }

    # 创建问题实例
    dataset = {
        "X_train": np.random.randn(100, 10),
        "y_train": np.random.randint(0, 2, 100),
        "X_val": np.random.randn(20, 10),
        "y_val": np.random.randint(0, 2, 20),
        "X_test": np.random.randn(20, 10),
        "y_test": np.random.randint(0, 2, 20),
        "feature_names": [f"feature_{i}" for i in range(10)],
    }

    def mock_backtest(ensemble_dir):
        return {
            "sharpe_ratio": 1.0,
            "max_drawdown_pct": 10.0,
            "win_rate": 0.6,
            "profit_factor": 2.0,
            "calmar_ratio": 2.0,
        }

    problem = EnsembleOptimizationProblem(
        dataset, config_template, mock_backtest, param_space
    )

    # 测试解码
    solution = np.array([0.5, 0.75])
    config = problem._decode_hyperparams(solution)

    assert "mlp" in config
    assert "hidden_sizes" in config["mlp"]
    assert "dropout" in config["mlp"]


def test_pareto_front_knee_point():
    """测试 Knee Point 选择算法"""
    # 创建模拟 Pareto 前沿
    pareto_F = np.array([
        [1.0, 10.0, 0.5, 1.5, 2.0],
        [1.5, 8.0, 0.6, 1.8, 2.5],
        [2.0, 6.0, 0.7, 2.0, 3.0],
    ])

    optimizer = NSGA2Optimizer({}, {})
    knee_idx = optimizer._find_knee_point(pareto_F)

    assert 0 <= knee_idx < len(pareto_F)


def test_nsga2_optimization_problem_objectives():
    """测试优化问题的目标函数计算"""
    config_template = {
        "mlp": {},
        "xgboost": {},
        "random_forest": {},
        "meta_learner": {"hidden_sizes": [8], "epochs": 5},
    }
    param_space = {
        "mlp": {"hidden_sizes": [[16], [32]]},
        "xgboost": {"n_estimators": [50, 100]},
    }

    dataset = {
        "X_train": np.random.randn(100, 10),
        "y_train": np.random.randint(0, 2, 100),
        "X_val": np.random.randn(20, 10),
        "y_val": np.random.randint(0, 2, 20),
        "X_test": np.random.randn(20, 10),
        "y_test": np.random.randint(0, 2, 20),
        "feature_names": [f"feature_{i}" for i in range(10)],
    }

    def mock_backtest(ensemble_dir):
        return {
            "sharpe_ratio": 1.5,
            "max_drawdown_pct": 12.0,
            "win_rate": 0.65,
            "profit_factor": 2.5,
            "calmar_ratio": 2.2,
        }

    problem = EnsembleOptimizationProblem(
        dataset, config_template, mock_backtest, param_space
    )

    # 测试目标函数
    solution = np.array([0.5, 0.5])
    objectives = problem._evaluate(solution, None)

    # 验证目标函数输出
    assert len(objectives) == 5
    assert all(isinstance(obj, float) for obj in objectives)


def test_nsga2_optimizer_run_simple():
    """测试 NSGA2 优化器的简单运行"""
    config_template = {
        "mlp": {},
        "xgboost": {},
        "random_forest": {},
        "meta_learner": {"hidden_sizes": [8], "epochs": 2},
    }
    param_space = {
        "mlp": {"hidden_sizes": [[16], [32]]},
        "xgboost": {"n_estimators": [30, 50]},
    }

    dataset = {
        "X_train": np.random.randn(100, 10),
        "y_train": np.random.randint(0, 2, 100),
        "X_val": np.random.randn(20, 10),
        "y_val": np.random.randint(0, 2, 20),
        "X_test": np.random.randn(20, 10),
        "y_test": np.random.randint(0, 2, 20),
        "feature_names": [f"feature_{i}" for i in range(10)],
    }

    def mock_backtest(ensemble_dir):
        return {
            "sharpe_ratio": np.random.uniform(1.0, 2.0),
            "max_drawdown_pct": np.random.uniform(8.0, 15.0),
            "win_rate": np.random.uniform(0.55, 0.70),
            "profit_factor": np.random.uniform(1.8, 2.5),
            "calmar_ratio": np.random.uniform(1.5, 2.5),
        }

    optimizer = NSGA2Optimizer(config_template, param_space)

    # 运行优化（使用很小的种群和代数以加快测试）
    result = optimizer.optimize(
        dataset=dataset,
        backtest_fn=mock_backtest,
        output_dir=Path("test_nsga2_output"),
        n_generations=2,
        pop_size=4,
    )

    # 验证结果
    assert "best_config" in result
    assert "best_metrics" in result
    assert "pareto_front" in result

    # 清理
    import shutil
    shutil.rmtree(Path("test_nsga2_output"), ignore_errors=True)


def test_parameter_space_dimension_calculation():
    """测试参数空间维度计算"""
    param_space = {
        "mlp": {
            "hidden_sizes": [[16], [32], [64]],
            "dropout": (0.0, 0.5),
        },
        "xgboost": {
            "n_estimators": [50, 100, 200],
            "max_depth": (3, 10),
        },
    }

    optimizer = NSGA2Optimizer({}, param_space)
    n_dims = optimizer._calculate_dimensions()

    # 应该有 4 个维度：2 个离散选择 + 2 个连续范围
    assert n_dims == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
