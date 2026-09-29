import numpy as np
import pytest
from optimizer.benchmark import BenchmarkingEngine, calculate_recall

def test_calculate_recall():
    actual = np.array([[1, 2, 3], [4, 5, 6]])
    expected = np.array([[3, 2, 1], [6, 7, 8]])
    
    recall = calculate_recall(actual, expected, k=3)
    assert np.isclose(recall, 0.666666666)

def test_benchmarking_engine_hnsw():
    d = 16
    n_base = 1000
    n_query = 10
    
    np.random.seed(42)
    xb = np.random.random((n_base, d)).astype(np.float32)
    xq = np.random.random((n_query, d)).astype(np.float32)
    gt = np.random.randint(0, n_base, (n_query, 10)).astype(np.int32)
    
    engine = BenchmarkingEngine(d, "HNSW", build_params={"M": 4, "efConstruction": 8}, search_params={"efSearch": 10})
    
    metrics = engine.run_benchmark(xb, xq, gt, k=5)
    
    assert "build_time_s" in metrics
    assert "memory_usage_mb" in metrics
    assert "latency_p95_ms" in metrics
    assert "qps" in metrics
    assert "recall_at_k" in metrics
    
    assert metrics["qps"] > 0
    assert metrics["latency_avg_ms"] >= 0
