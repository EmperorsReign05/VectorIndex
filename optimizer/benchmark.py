import time
import numpy as np
import psutil
import os
from optimizer.faiss_wrapper import FaissIndexWrapper

def calculate_recall(actual, expected, k=10):
    recalls = []
    for i in range(len(actual)):
        hits = len(set(actual[i][:k]).intersection(set(expected[i][:k])))
        recalls.append(hits / k)
    return np.mean(recalls)

class BenchmarkingEngine:
    def __init__(self, d: int, index_type: str, build_params: dict, search_params: dict):
        self.d = d
        self.index_type = index_type
        self.build_params = build_params
        self.search_params = search_params
        self.wrapper = FaissIndexWrapper(d, index_type)
        
    def run_benchmark(self, xb: np.ndarray, xq: np.ndarray, gt: np.ndarray, k: int = 10):
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss
        
        start_build = time.perf_counter()
        self.wrapper.build_index(self.build_params)
        self.wrapper.train(xb)
        self.wrapper.add(xb)
        end_build = time.perf_counter()
        build_time = end_build - start_build
        
        mem_after = process.memory_info().rss
        memory_usage_mb = max(0, (mem_after - mem_before) / (1024 * 1024))
        
        self.wrapper.set_search_params(self.search_params)
        
        latencies = []
        all_indices = []
        
        for i in range(len(xq)):
            q = xq[i:i+1]
            dist, ind, lat = self.wrapper.search(q, k)
            latencies.append(lat)
            all_indices.append(ind[0])
            
        latencies = np.array(latencies)
        all_indices = np.array(all_indices)
        
        recall = calculate_recall(all_indices, gt, k)
        
        metrics = {
            "build_time_s": build_time,
            "memory_usage_mb": memory_usage_mb,
            "latency_avg_ms": np.mean(latencies) * 1000,
            "latency_p95_ms": np.percentile(latencies, 95) * 1000,
            "latency_p99_ms": np.percentile(latencies, 99) * 1000,
            "qps": len(xq) / np.sum(latencies),
            "recall_at_k": float(recall)
        }
        return metrics
