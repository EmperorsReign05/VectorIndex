import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional

from data_pipeline.dataset_loader import load_siftsmall
from optimizer.adaptive_optimizer import AdaptiveOptimizer

app = FastAPI(title="Adaptive Vector Index Optimizer API")

# Cache dataset in memory for fast interactive tuning
dataset_cache = {"xb": None, "xq": None, "gt": None}

def get_dataset():
    if dataset_cache["xb"] is None:
        xb, xq, gt = load_siftsmall()
        dataset_cache["xb"] = xb
        dataset_cache["xq"] = xq
        dataset_cache["gt"] = gt
    return dataset_cache["xb"], dataset_cache["xq"], dataset_cache["gt"]

class OptimizeRequest(BaseModel):
    mode: str = Field(default="balanced", description="Optimization mode: balanced, fastest, highest_accuracy, memory_efficient")
    target_recall: float = Field(default=0.90, ge=0.5, le=1.0)
    n_trials: int = Field(default=10, ge=3, le=50)
    optimizer_type: str = Field(default="optuna", description="Optimizer backend: optuna, grid, random")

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
