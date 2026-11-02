import argparse
import numpy as np
from data_pipeline.dataset_loader import load_csv_vectors, load_siftsmall
from optimizer.search import OptunaOptimizer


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

def main():
    parser = argparse.ArgumentParser(description="Extract Optuna best config")
    parser.add_argument("--csv", type=str, default=None, help="Path to CSV vector file")
    args = parser.parse_args()

    xb, xq, gt = load_dataset(args.csv)
    opt = OptunaOptimizer()
    # Use same settings as benchmark_all
    result = opt.optimize(xb, xq, gt, k=10, n_trials=15, mode="balanced", target_recall=0.9)
    best = result["best_trial"]
    print("--- Optuna Best Configuration ---")
    print(f"Index Type   : {best['index_type']}")
    print(f"Build Params : {best['build_params']}")
    print(f"Search Params: {best['search_params']}")
    # Metrics include memory usage measured by BenchmarkingEngine
    mem = best['metrics']['memory_usage_mb']
    print(f"Measured RAM (MB) during build: {mem:.2f}")
    # Show raw memory measurement approach from BenchmarkingEngine
    print("\n--- How RAM is measured (benchmark.py) ---")
    print("BenchmarkingEngine records process RSS before and after index build using psutil.Process(os.getpid()).memory_info().rss")
    print("Memory usage = max(0, (after - before) / (1024*1024)) MB")

if __name__ == "__main__":
    main()
