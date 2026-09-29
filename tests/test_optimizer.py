import numpy as np
import pytest
from optimizer.pareto import compute_pareto_frontier, evaluate_score, is_dominated
from optimizer.search import GridSearchOptimizer, RandomSearchOptimizer, OptunaOptimizer
from optimizer.ml_predictor import InitialConfigPredictor
from optimizer.adaptive_optimizer import AdaptiveOptimizer

@pytest.fixture
def dummy_dataset():
    np.random.seed(42)
    d = 8
    n_base = 200
    n_query = 5
    xb = np.random.random((n_base, d)).astype(np.float32)
    xq = np.random.random((n_query, d)).astype(np.float32)
    gt = np.random.randint(0, n_base, (n_query, 5)).astype(np.int32)
    return xb, xq, gt

def test_pareto_domination():
    trial1 = {"metrics": {"latency_p95_ms": 1.0, "memory_usage_mb": 10.0, "recall_at_k": 0.95}}
    trial2 = {"metrics": {"latency_p95_ms": 2.0, "memory_usage_mb": 15.0, "recall_at_k": 0.80}}

    all_trials = [trial1, trial2]
    assert is_dominated(trial2, all_trials) is True
    assert is_dominated(trial1, all_trials) is False

    pareto = compute_pareto_frontier(all_trials)
    assert len(pareto) == 1
    assert pareto[0]["metrics"]["latency_p95_ms"] == 1.0
    assert pareto[0]["is_pareto"] is True

def test_evaluate_score():
    metrics = {"latency_p95_ms": 2.0, "recall_at_k": 0.92, "memory_usage_mb": 5.0}
    score_balanced = evaluate_score(metrics, mode="balanced", target_recall=0.9)
    score_fastest = evaluate_score(metrics, mode="fastest", target_recall=0.9)
    assert isinstance(score_balanced, float)
    assert isinstance(score_fastest, float)

def test_ml_predictor():
    predictor = InitialConfigPredictor()
    res = predictor.predict_initial_config(n_vectors=10000, dimension=128, target_recall=0.9, mode="fastest")
    assert "predicted_index_type" in res
    assert "predicted_build_params" in res
    assert "predicted_search_params" in res

def test_grid_search_optimizer(dummy_dataset):
    xb, xq, gt = dummy_dataset
    opt = GridSearchOptimizer()
    res = opt.optimize(xb, xq, gt, k=5, n_trials=3, mode="balanced")
    assert res["optimizer"] == "GridSearch"
    assert "best_trial" in res
    assert len(res["all_trials"]) == 3

def test_random_search_optimizer(dummy_dataset):
    xb, xq, gt = dummy_dataset
    opt = RandomSearchOptimizer()
    res = opt.optimize(xb, xq, gt, k=5, n_trials=3, mode="balanced")
    assert res["optimizer"] == "RandomSearch"
    assert "best_trial" in res
    assert len(res["all_trials"]) == 3

def test_optuna_optimizer(dummy_dataset):
    xb, xq, gt = dummy_dataset
    opt = OptunaOptimizer()
    res = opt.optimize(xb, xq, gt, k=5, n_trials=3, mode="balanced")
    assert res["optimizer"] == "OptunaBayesian"
    assert "best_trial" in res
    assert len(res["all_trials"]) == 3

def test_adaptive_optimizer(dummy_dataset):
    xb, xq, gt = dummy_dataset
    opt = AdaptiveOptimizer(optimizer_type="optuna")
    res = opt.optimize_dataset(xb, xq, gt, k=5, n_trials=3, mode="balanced", target_recall=0.9)

    assert "dataset_summary" in res
    assert "predicted_initial_config" in res
    assert "best_configuration" in res
    assert "baseline_comparison" in res
    assert "pareto_frontier" in res
    assert len(res["all_trials"]) == 3
