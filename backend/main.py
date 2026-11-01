import os
import json
import time
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional

from data_pipeline.dataset_loader import load_siftsmall
from data_pipeline.workload_simulator import WorkloadSimulator
from optimizer.adaptive_optimizer import AdaptiveOptimizer
from optimizer.index_manager import IndexManager
from optimizer.drift_detector import DriftDetector

app = FastAPI(title="Adaptive Vector Index Optimizer API")

# Cached dataset
dataset_cache = {"xb": None, "xq": None, "gt": None}

def get_dataset():
    if dataset_cache["xb"] is None:
        xb, xq, gt = load_siftsmall()
        dataset_cache["xb"] = xb
        dataset_cache["xq"] = xq
        dataset_cache["gt"] = gt
    return dataset_cache["xb"], dataset_cache["xq"], dataset_cache["gt"]

# Singleton Engine Instances
index_manager: Optional[IndexManager] = None
drift_detector: Optional[DriftDetector] = None
simulator: Optional[WorkloadSimulator] = None

def init_system():
    global index_manager, drift_detector, simulator
    xb, xq, gt = get_dataset()
    d = xb.shape[1]

    if index_manager is None:
        index_manager = IndexManager(d=d)
        # Initialize with baseline HNSW
        index_manager.initialize_index(
            index_type="HNSW",
            build_params={"M": 16, "efConstruction": 40},
            search_params={"efSearch": 10},
            vectors=xb
        )

    if drift_detector is None:
        drift_detector = DriftDetector(latency_sla_ms=0.3, latency_drift_factor=1.5, window_size=50, cooldown_seconds=5.0)

        # Connect DriftDetector to trigger auto-reindexing
        def on_drift(event):
            print(f"[AUTO-ADAPTATION] Drift detected: {event['reasons']}. Triggering background optimization...")
            optimizer = AdaptiveOptimizer(optimizer_type="optuna")
            opt_res = optimizer.optimize_dataset(xb, xq, gt, k=10, n_trials=6, mode="fastest", target_recall=0.90)
            best = opt_res["best_configuration"]
            print(f"[AUTO-ADAPTATION] Background training best index: {best['index_type']} {best['build_params']}")
            index_manager.reindex_async(
                new_index_type=best["index_type"],
                new_build_params=best["build_params"],
                new_search_params=best["search_params"],
                vectors=xb
            )

        drift_detector.add_trigger_callback(on_drift)

    if simulator is None:
        def search_proxy(q, k):
            dist, ind, lat = index_manager.search(q, k=k)
            drift_detector.record_query(lat * 1000.0)
            return dist, ind, lat

        simulator = WorkloadSimulator(query_vectors=xq, search_func=search_proxy)

# Initialize on module load
init_system()

class OptimizeRequest(BaseModel):
    mode: str = Field(default="balanced")
    target_recall: float = Field(default=0.90, ge=0.5, le=1.0)
    n_trials: int = Field(default=10, ge=3, le=50)
    optimizer_type: str = Field(default="optuna")

class SimulatorRequest(BaseModel):
    mode: str = Field(default="steady")
    target_qps: float = Field(default=25.0, ge=1.0, le=200.0)

class HotSwapRequest(BaseModel):
    index_type: str
    build_params: dict
    search_params: dict

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
def read_root():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Welcome to the Adaptive Vector Index Optimizer API"}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/api/system/status")
def get_system_status():
    return {
        "index": index_manager.get_status() if index_manager else {},
        "drift": drift_detector.get_status() if drift_detector else {},
        "simulator": simulator.get_status() if simulator else {},
    }

@app.get("/api/dataset/info")
def get_dataset_info():
    xb, xq, gt = get_dataset()
    return {
        "dataset": "SIFTSMALL",
        "n_base": xb.shape[0],
        "n_query": xq.shape[0],
        "dimension": xb.shape[1],
    }

@app.post("/api/optimize")
def run_optimization(req: OptimizeRequest):
    try:
        xb, xq, gt = get_dataset()
        optimizer = AdaptiveOptimizer(optimizer_type=req.optimizer_type)
        results = optimizer.optimize_dataset(
            xb=xb,
            xq=xq,
            gt=gt,
            k=10,
            n_trials=req.n_trials,
            mode=req.mode,
            target_recall=req.target_recall,
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/hotswap")
def apply_hotswap(req: HotSwapRequest):
    try:
        xb, xq, gt = get_dataset()
        started, msg = index_manager.reindex_async(
            new_index_type=req.index_type,
            new_build_params=req.build_params,
            new_search_params=req.search_params,
            vectors=xb
        )
        return {"success": started, "message": msg}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/simulator/start")
def start_simulator(req: SimulatorRequest):
    simulator.start(mode=req.mode, target_qps=req.target_qps)
    return {"status": "started", "config": req.dict()}

@app.post("/api/simulator/stop")
def stop_simulator():
    simulator.stop()
    return {"status": "stopped"}

@app.post("/api/simulator/burst")
def trigger_burst():
    simulator.trigger_burst(n_queries=100)
    return {"status": "burst_triggered"}
