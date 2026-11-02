import numpy as np
from data_pipeline.dataset_loader import load_siftsmall
from optimizer.search import OptunaOptimizer


def main():
    xb, xq, gt = load_siftsmall()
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
