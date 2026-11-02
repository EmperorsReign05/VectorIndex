import argparse
import numpy as np
from data_pipeline.dataset_loader import load_csv_vectors, load_siftsmall
from optimizer.benchmark import BenchmarkingEngine
from optimizer.search import GridSearchOptimizer, OptunaOptimizer, RandomSearchOptimizer

def load_dataset(path=None):
    """Load vectors from CSV file or fall back to SIFTSMALL."""
    if path and path.lower().endswith(".csv"):
        vectors = load_csv_vectors(path)
        n = vectors.shape[0]
        split = max(10, int(n * 0.8))
        xb = np.ascontiguousarray(vectors[:split])
        xq = np.ascontiguousarray(vectors[split:])
        import faiss
        k_gt = min(10, xb.shape[0])
        flat = faiss.IndexFlatL2(vectors.shape[1])
        flat.add(xb)
        _, gt = flat.search(xq, k_gt)
        return xb, xq, gt
    return load_siftsmall()

def run_default(xb, xq, gt, k=10):
    d = xb.shape[1]
    # Default HNSW configuration used historically
    engine = BenchmarkingEngine(d, "HNSW", {"M": 16, "efConstruction": 40}, {"efSearch": 10})
    metrics = engine.run_benchmark(xb, xq, gt, k=k)
    return metrics

def pretty_print(name, metrics):
    print(f"{name:15} | P95 Latency (ms): {metrics['latency_p95_ms']:.3f} | Recall@K: {metrics['recall_at_k']*100:.2f}% | QPS: {metrics['qps']:.1f} | RAM (MB): {metrics['memory_usage_mb']:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark all optimizers")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV vector file")
    args = parser.parse_args()

    xb, xq, gt = load_dataset(args.csv)
    k = 10
    print("Running Default (baseline) configuration...")
    default_metrics = run_default(xb, xq, gt, k)
    pretty_print("Default", default_metrics)

    # Grid Search
    print("\nRunning Grid Search (12 trials)...")
    grid_opt = GridSearchOptimizer()
    grid_res = grid_opt.optimize(xb, xq, gt, k=k, n_trials=12, mode="balanced", target_recall=0.9)
    best_grid = grid_res["best_trial"]["metrics"]
    pretty_print("Grid", best_grid)
    print(f"Grid trials: {len(grid_res['all_trials'])}")

    # Random Search
    print("\nRunning Random Search (12 trials)...")
    rand_opt = RandomSearchOptimizer()
    rand_res = rand_opt.optimize(xb, xq, gt, k=k, n_trials=12, mode="balanced", target_recall=0.9)
    best_rand = rand_res["best_trial"]["metrics"]
    pretty_print("Random", best_rand)
    print(f"Random trials: {len(rand_res['all_trials'])}")

    # Optuna Bayesian (Adaptive)
    print("\nRunning Optuna Bayesian Search (15 trials)...")
    opt_opt = OptunaOptimizer()
    opt_res = opt_opt.optimize(xb, xq, gt, k=k, n_trials=15, mode="balanced", target_recall=0.9)
    best_opt = opt_res["best_trial"]["metrics"]
    pretty_print("Optuna", best_opt)
    print(f"Optuna trials: {len(opt_res['all_trials'])}")
