import numpy as np
from typing import List, Dict, Any

def is_dominated(candidate: Dict[str, Any], all_trials: List[Dict[str, Any]]) -> bool:
    """
    Check if a candidate trial is dominated by any other trial in all_trials.
    We minimize Latency (latency_p95_ms) and Memory (memory_usage_mb),
    and maximize Recall (recall_at_k).
    """
    c_lat = candidate["metrics"].get("latency_p95_ms", float("inf"))
    c_mem = candidate["metrics"].get("memory_usage_mb", float("inf"))
    c_rec = candidate["metrics"].get("recall_at_k", 0.0)

    for other in all_trials:
        if other is candidate:
            continue
        o_lat = other["metrics"].get("latency_p95_ms", float("inf"))
        o_mem = other["metrics"].get("memory_usage_mb", float("inf"))
        o_rec = other["metrics"].get("recall_at_k", 0.0)

        # check if 'other' dominates 'candidate'
        # other is no worse than candidate in all 3
        no_worse = (o_lat <= c_lat) and (o_mem <= c_mem) and (o_rec >= c_rec)
        # and strictly better in at least one
        strictly_better = (o_lat < c_lat) or (o_mem < c_mem) or (o_rec > c_rec)

        if no_worse and strictly_better:
            return True
    return False

def compute_pareto_frontier(trials: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Given a list of trial dicts (each having 'metrics', 'index_type', 'build_params', 'search_params'),
    returns a sub-list of trials that lie on the non-dominated Pareto frontier.
    """
    pareto_trials = []
    for trial in trials:
        if not is_dominated(trial, trials):
            trial_copy = dict(trial)
            trial_copy["is_pareto"] = True
            pareto_trials.append(trial_copy)
        else:
            trial_copy = dict(trial)
            trial_copy["is_pareto"] = False
    return pareto_trials

def evaluate_score(metrics: Dict[str, float], mode: str = "balanced", target_recall: float = 0.9) -> float:
    """
    Computes a scalar objective score for optimization modes.
    Higher score is better.
    """
    mode = mode.lower().replace(" ", "_")
    latency = metrics.get("latency_p95_ms", 1000.0)
    recall = metrics.get("recall_at_k", 0.0)
    memory = metrics.get("memory_usage_mb", 0.0)

    # Penalty factor if recall fails target recall
    recall_penalty = 0.0
    if recall < target_recall:
        recall_penalty = (target_recall - recall) * 50.0

    if mode == "fastest":
        # Minimize latency while enforcing target recall
        score = 100.0 / (latency + 0.01) - recall_penalty
    elif mode == "highest_accuracy":
        # Maximize recall above all else
        score = recall * 100.0 - (latency * 0.05)
    elif mode == "memory_efficient":
        # Minimize memory and latency with minimum recall
        score = 50.0 / (memory + 1.0) + 50.0 / (latency + 0.01) - recall_penalty
    else:  # "balanced"
        # Weighted trade-off score
        score = (recall * 100.0) - (latency * 2.0) - (memory * 0.1) - recall_penalty

    return float(score)
