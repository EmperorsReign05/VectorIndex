import os
import sys
from data_pipeline.dataset_loader import load_siftsmall
from optimizer.benchmark import BenchmarkingEngine
import json

def main():
    print("Loading dataset...")
    xb, xq, gt = load_siftsmall()
    d = xb.shape[1]
    
    print(f"Dataset loaded. Base vectors: {xb.shape}, Queries: {xq.shape}, Dimension: {d}")
    
    # Define an HNSW config to test
    index_type = "HNSW"
    build_params = {"M": 16, "efConstruction": 40}
    search_params = {"efSearch": 10}
    
    print(f"Running benchmark with {index_type} (Build: {build_params}, Search: {search_params})...")
    engine = BenchmarkingEngine(d, index_type, build_params, search_params)
    
    metrics = engine.run_benchmark(xb, xq, gt, k=100)
    
    print("\n=== Benchmark Results ===")
    print(json.dumps(metrics, indent=4))

if __name__ == "__main__":
    main()
