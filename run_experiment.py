import argparse
import numpy as np
from data_pipeline.dataset_loader import load_csv_vectors, load_siftsmall
from optimizer.adaptive_optimizer import AdaptiveOptimizer

def load_dataset(path=None):
    """Load vectors from CSV file or fall back to SIFTSMALL."""
    if path and path.lower().endswith(".csv"):
        vectors = load_csv_vectors(path)
        n = vectors.shape[0]
        split = max(10, int(n * 0.8))
        xb = np.ascontiguousarray(vectors[:split])
        xq = np.ascontiguousarray(vectors[split:])
        # Build ground-truth via brute-force L2
        import faiss
        k_gt = min(10, xb.shape[0])
        flat = faiss.IndexFlatL2(vectors.shape[1])
        flat.add(xb)
        _, gt = flat.search(xq, k_gt)
        return xb, xq, gt
    return load_siftsmall()

def main():
    parser = argparse.ArgumentParser(description="Run Adaptive Vector Index Optimizer")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV vector file")
    args = parser.parse_args()

    if args.csv:
        print(f"[INFO] Loading dataset from CSV: {args.csv}...")
    else:
        print("[INFO] Loading dataset (SIFTSMALL)...")

    xb, xq, gt = load_dataset(args.csv)
    n_base, d = xb.shape
    print(f"[INFO] Dataset loaded successfully: {n_base} base vectors, {xq.shape[0]} queries, {d} dimensions.")

    print("\n[OPTIMIZER] Running Adaptive Vector Index Optimizer (Optuna Bayesian Optimization)...")
    optimizer = AdaptiveOptimizer(optimizer_type="optuna")

    # Run 10 optimization trials targeting recall >= 0.90 in Balanced Mode
    results = optimizer.optimize_dataset(
        xb=xb,
        xq=xq,
        gt=gt,
        k=10,
        n_trials=10,
        mode="balanced",
        target_recall=0.90,
    )

    print("\n==========================================")
    print(" OPTIMIZATION SUMMARY")
    print("==========================================")
    print(f"Initial ML Prediction: {results['predicted_initial_config']['predicted_index_type']} -> {results['predicted_initial_config']['predicted_build_params']}")

    best = results["best_configuration"]
    print(f"\nBest Config Found: Index={best['index_type']}, Build={best['build_params']}, Search={best['search_params']}")
    print(f"Metrics: P95 Latency={best['metrics']['latency_p95_ms']:.3f} ms, Recall@10={best['metrics']['recall_at_k']:.4f}, QPS={best['metrics']['qps']:.1f}, RAM={best['metrics']['memory_usage_mb']:.2f} MB")

    comp = results["baseline_comparison"]
    print(f"\nLatency Improvement over Default HNSW: {comp['latency_p95_improvement_pct']}%")
    print(f"Pareto Frontier Count: {len(results['pareto_frontier'])} trials on non-dominated frontier.")

if __name__ == "__main__":
    main()
