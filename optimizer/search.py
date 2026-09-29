import numpy as np
import optuna
import itertools
import random
from typing import List, Dict, Any, Tuple
from optimizer.benchmark import BenchmarkingEngine
from optimizer.pareto import compute_pareto_frontier, evaluate_score

# Suppress verbose Optuna logging during optimization runs
optuna.logging.set_verbosity(optuna.logging.WARNING)

class BaseOptimizer:
    def optimize(
        self,
        xb: np.ndarray,
        xq: np.ndarray,
        gt: np.ndarray,
        k: int = 10,
        n_trials: int = 10,
        mode: str = "balanced",
        target_recall: float = 0.9,
    ) -> Dict[str, Any]:
        raise NotImplementedError

class GridSearchOptimizer(BaseOptimizer):
    def optimize(
        self,
        xb: np.ndarray,
        xq: np.ndarray,
        gt: np.ndarray,
        k: int = 10,
        n_trials: int = 12,
        mode: str = "balanced",
        target_recall: float = 0.9,
    ) -> Dict[str, Any]:
        d = xb.shape[1]
        grid = []

        # HNSW combinations
        hnsw_Ms = [8, 16, 32]
        hnsw_efCs = [20, 40, 80]
        hnsw_efSs = [10, 20, 40]
        for m, efc, efs in itertools.product(hnsw_Ms, hnsw_efCs, hnsw_efSs):
            grid.append(("HNSW", {"M": m, "efConstruction": efc}, {"efSearch": efs}))

        # IVF combinations
        ivf_nlists = [50, 100, 200]
        ivf_nprobes = [1, 5, 10, 20]
        for nlist, nprobe in itertools.product(ivf_nlists, ivf_nprobes):
            grid.append(("IVF", {"nlist": nlist}, {"nprobe": nprobe}))

        # Select subset if grid > n_trials
        if len(grid) > n_trials:
            grid = grid[:n_trials]

        trials = []
        best_score = -float("inf")
        best_trial = None

        for idx, (idx_type, build_params, search_params) in enumerate(grid):
            engine = BenchmarkingEngine(d, idx_type, build_params, search_params)
            metrics = engine.run_benchmark(xb, xq, gt, k=k)
            score = evaluate_score(metrics, mode, target_recall)

            trial_record = {
                "trial_id": idx + 1,
                "index_type": idx_type,
                "build_params": build_params,
                "search_params": search_params,
                "metrics": metrics,
                "score": score,
            }
            trials.append(trial_record)

            if score > best_score:
                best_score = score
                best_trial = trial_record

        pareto_trials = compute_pareto_frontier(trials)

        return {
            "optimizer": "GridSearch",
            "best_trial": best_trial,
            "pareto_frontier": pareto_trials,
            "all_trials": trials,
        }

class RandomSearchOptimizer(BaseOptimizer):
    def optimize(
        self,
        xb: np.ndarray,
        xq: np.ndarray,
        gt: np.ndarray,
        k: int = 10,
        n_trials: int = 10,
        mode: str = "balanced",
        target_recall: float = 0.9,
    ) -> Dict[str, Any]:
        d = xb.shape[1]
        trials = []
        best_score = -float("inf")
        best_trial = None

        for i in range(n_trials):
            idx_type = random.choice(["HNSW", "IVF"])
            if idx_type == "HNSW":
                build_params = {
                    "M": random.choice([4, 8, 16, 32, 64]),
                    "efConstruction": random.choice([16, 32, 64, 128]),
                }
                search_params = {"efSearch": random.choice([4, 10, 20, 50, 100])}
            else:
                build_params = {"nlist": random.choice([16, 50, 100, 200, 500])}
                search_params = {"nprobe": random.choice([1, 5, 10, 20, 50])}

            engine = BenchmarkingEngine(d, idx_type, build_params, search_params)
            metrics = engine.run_benchmark(xb, xq, gt, k=k)
            score = evaluate_score(metrics, mode, target_recall)

            trial_record = {
                "trial_id": i + 1,
                "index_type": idx_type,
                "build_params": build_params,
                "search_params": search_params,
                "metrics": metrics,
                "score": score,
            }
            trials.append(trial_record)

            if score > best_score:
                best_score = score
                best_trial = trial_record

        pareto_trials = compute_pareto_frontier(trials)

        return {
            "optimizer": "RandomSearch",
            "best_trial": best_trial,
            "pareto_frontier": pareto_trials,
            "all_trials": trials,
        }

class OptunaOptimizer(BaseOptimizer):
    def optimize(
        self,
        xb: np.ndarray,
        xq: np.ndarray,
        gt: np.ndarray,
        k: int = 10,
        n_trials: int = 15,
        mode: str = "balanced",
        target_recall: float = 0.9,
    ) -> Dict[str, Any]:
        d = xb.shape[1]
        trials_record = []
        best_record = {"score": -float("inf"), "trial": None}

        def objective(trial: optuna.Trial) -> float:
            index_type = trial.suggest_categorical("index_type", ["HNSW", "IVF"])

            if index_type == "HNSW":
                M = trial.suggest_int("M", 4, 64, step=4)
                efConstruction = trial.suggest_int("efConstruction", 16, 200, log=True)
                efSearch = trial.suggest_int("efSearch", 4, 100, log=True)
                build_params = {"M": M, "efConstruction": efConstruction}
                search_params = {"efSearch": efSearch}
            else:
                nlist = trial.suggest_int("nlist", 16, 500, log=True)
                nprobe = trial.suggest_int("nprobe", 1, 50)
                build_params = {"nlist": nlist}
                search_params = {"nprobe": nprobe}

            engine = BenchmarkingEngine(d, index_type, build_params, search_params)
            metrics = engine.run_benchmark(xb, xq, gt, k=k)
            score = evaluate_score(metrics, mode, target_recall)

            record = {
                "trial_id": trial.number + 1,
                "index_type": index_type,
                "build_params": build_params,
                "search_params": search_params,
                "metrics": metrics,
                "score": score,
            }
            trials_record.append(record)

            if score > best_record["score"]:
                best_record["score"] = score
                best_record["trial"] = record

            return score

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)

        pareto_trials = compute_pareto_frontier(trials_record)

        return {
            "optimizer": "OptunaBayesian",
            "best_trial": best_record["trial"],
            "pareto_frontier": pareto_trials,
            "all_trials": trials_record,
        }
