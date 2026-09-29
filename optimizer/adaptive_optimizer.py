import numpy as np
from typing import Dict, Any, Optional
from optimizer.benchmark import BenchmarkingEngine
from optimizer.search import OptunaOptimizer, GridSearchOptimizer, RandomSearchOptimizer
from optimizer.ml_predictor import InitialConfigPredictor
from optimizer.pareto import compute_pareto_frontier, evaluate_score

class AdaptiveOptimizer:
    """
    Main Adaptive Vector Index Optimizer Orchestrator.
    Combines ML prediction, Bayesian optimization, and Pareto multi-objective analysis.
    """
    def __init__(self, optimizer_type: str = "optuna"):
        self.optimizer_type = optimizer_type.lower()
        self.ml_predictor = InitialConfigPredictor()

        if self.optimizer_type == "grid":
            self.search_engine = GridSearchOptimizer()
        elif self.optimizer_type == "random":
            self.search_engine = RandomSearchOptimizer()
        else:
            self.search_engine = OptunaOptimizer()

    def optimize_dataset(
        self,
        xb: np.ndarray,
        xq: np.ndarray,
        gt: np.ndarray,
        k: int = 10,
        n_trials: int = 15,
        mode: str = "balanced",
        target_recall: float = 0.9,
    ) -> Dict[str, Any]:
        """
        Run end-to-end adaptive index optimization.
        """
        n_base, d = xb.shape
        n_query = xq.shape[0]

        # 1. Get ML Predictor initial recommendation
        predicted_config = self.ml_predictor.predict_initial_config(
            n_vectors=n_base, dimension=d, target_recall=target_recall, mode=mode
        )

        # 2. Run default FAISS baseline for benchmark comparison
        baseline_engine = BenchmarkingEngine(
            d, "HNSW", build_params={"M": 16, "efConstruction": 40}, search_params={"efSearch": 10}
        )
        baseline_metrics = baseline_engine.run_benchmark(xb, xq, gt, k=k)

        # 3. Run Optimization Search
        opt_results = self.search_engine.optimize(
            xb=xb,
            xq=xq,
            gt=gt,
            k=k,
            n_trials=n_trials,
            mode=mode,
            target_recall=target_recall,
        )

        best_trial = opt_results["best_trial"]
        best_metrics = best_trial["metrics"] if best_trial else baseline_metrics

        # 4. Calculate relative improvements
        lat_diff = baseline_metrics["latency_p95_ms"] - best_metrics["latency_p95_ms"]
        lat_pct = (lat_diff / (baseline_metrics["latency_p95_ms"] + 1e-5)) * 100.0

        rec_diff = best_metrics["recall_at_k"] - baseline_metrics["recall_at_k"]

        comparison = {
            "baseline_hnsw_default": baseline_metrics,
            "optimized_best": best_metrics,
            "latency_p95_improvement_pct": float(np.round(lat_pct, 2)),
            "recall_difference": float(np.round(rec_diff, 4)),
        }

        return {
            "dataset_summary": {
                "base_vectors": n_base,
                "query_vectors": n_query,
                "dimension": d,
                "k": k,
            },
            "optimization_settings": {
                "mode": mode,
                "target_recall": target_recall,
                "n_trials": n_trials,
                "optimizer": opt_results["optimizer"],
            },
            "predicted_initial_config": predicted_config,
            "best_configuration": best_trial,
            "baseline_comparison": comparison,
            "pareto_frontier": opt_results["pareto_frontier"],
            "all_trials": opt_results["all_trials"],
        }
