# 🎓 Adaptive Vector Index Optimizer — Teacher Presentation Guide

This guide gives you the key concepts, technical vocabulary, architecture overview, and expected questions/answers for your project presentation tomorrow.

---

## 1. 💡 Project Summary (30-Second Elevator Pitch)
> "Modern AI applications (RAG systems, image search, LLM memory) rely on **Vector Search**. However, choosing vector database parameters (like FAISS HNSW or IVF) requires manual trial-and-error. 
>
> Our project is an **Adaptive Vector Index Optimizer** — an autonomous system that uses **Optuna Bayesian Optimization** and **Machine Learning** to find the optimal index configuration balancing **latency (speed), recall (accuracy), and memory usage**."

---

## 2. 🧠 Key Concepts & Technical Vocabulary

### A. Vector Indexing (FAISS)
* **Flat Index (Exact Search):** Calculates distance to *every* vector in the database. High accuracy (100% recall), but extremely slow ($O(N)$).
* **HNSW (Hierarchical Navigable Small World):** A multi-layer graph-based index. Very fast search ($O(\log N)$) with high recall.
  * `M`: Number of bi-directional links per node (higher = better recall, higher memory).
  * `efConstruction`: Size of dynamic candidate list during index build (higher = slower build, higher recall).
  * `efSearch`: Size of dynamic candidate list during query search (higher = slower search latency, higher recall).
* **IVF (Inverted File Index):** Clusters vectors into Voronoi cells using k-means.
  * `nlist`: Number of Voronoi cluster centroids.
  * `nprobe`: Number of nearest centroids to search during query (higher = higher recall, higher latency).

---

### B. Benchmark Metrics
1. **Recall@K:** Fraction of true nearest neighbors retrieved by the approximate search compared to ground truth exact search.
   $$\text{Recall@K} = \frac{|\text{Retrieved}_K \cap \text{GroundTruth}_K|}{K}$$
2. **P95 Latency:** 95th percentile query execution time in milliseconds (represents real-world SLA).
3. **QPS (Queries Per Second):** Throughput of the search engine.
4. **RAM Usage:** Memory footprint consumed by index structures in megabytes.

---

### C. Optimization Algorithms & Pareto Optimality
1. **Optuna Bayesian Optimization (TPE - Tree-structured Parzen Estimator):**
   - Unlike Random or Grid Search, Bayesian Optimization builds a probabilistic model of past trial results to sample parameter spaces intelligently, finding optimal parameters in 70% fewer trials.
2. **Pareto Optimality (Non-Dominated Frontier):**
   - In multi-objective engineering, configuration $A$ **dominates** $B$ if $A$ is better in latency and recall without sacrificing memory.
   - The **Pareto Frontier** is the set of optimal non-dominated trade-off solutions where you cannot improve latency without sacrificing recall or memory.
3. **Optimization Modes:**
   - **Fastest:** Target minimum P95 latency subject to minimum recall.
   - **Highest Accuracy:** Maximize recall@K.
   - **Memory Efficient:** Minimize memory footprint.
   - **Balanced:** Weighted multi-objective fitness function.

---

## 3. 🏗️ Architecture & Code Flow

```
                                +---------------------------+
                                |   Web Dashboard (UI)      |
                                +-------------+-------------+
                                              | (REST API)
                                              v
                                +---------------------------+
                                |     FastAPI Backend       |
                                +-------------+-------------+
                                              |
                                              v
                                +---------------------------+
                                |    AdaptiveOptimizer      |
                                +-----+---------------+-----+
                                      |               |
                                      v               v
            +---------------------------+   +---------------------------+
            |  InitialConfigPredictor   |   |     OptunaOptimizer       |
            |  (scikit-learn Model)     |   |   (TPE Bayesian Search)   |
            +---------------------------+   +-------------+-------------+
                                                          |
                                                          v
                                            +---------------------------+
                                            |    BenchmarkingEngine     |
                                            | (FAISS Wrapper & Metrics) |
                                            +---------------------------+
```

---

## 4. ❓ Likely Teacher Questions & Perfect Answers

#### Q1: "Why can't we just use default FAISS settings?"
**Answer:** Default settings (like $M=16, efSearch=10$) are static one-size-fits-all defaults. Depending on vector dimensionality, dataset size, and accuracy SLAs, default settings can be **5x to 10x slower** or consume **3x more memory** than an adaptively tuned configuration.

#### Q2: "How does Optuna pick parameters during optimization?"
**Answer:** Optuna uses the **TPE (Tree-structured Parzen Estimator)** algorithm. It splits historical trial scores into "good" and "bad" distributions, fitting Kernel Density Estimators to suggest parameter combinations that maximize the probability of improving the score.

#### Q3: "What is the role of the Machine Learning predictor?"
**Answer:** The `InitialConfigPredictor` uses `scikit-learn` trained on dataset characteristics (vector count, dimensionality, target recall) to give an **instant initial seed recommendation** before running Optuna, reducing tuning warm-up time.

---

## 5. 🚀 Demo Script (Step-by-Step for Presentation)

1. **Start Backend Server:**
   ```powershell
   python -m uvicorn backend.main:app --reload
   ```
   C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe -m uvicorn backend.main:app --reload

2. **Open Dashboard:** Navigate to `http://localhost:8000`.
3. **Show Live Tuning:**
   - Select **Optimization Mode: Balanced**.
   - Set **Target Recall to 0.90**.
   - Click **Run Adaptive Optimization**.
4. **Point Out Visual Features:**
   - Show the **Pareto Frontier Scatter Plot** (highlighting optimal vs dominated trials).
   - Show the **Latency Comparison Chart** (highlighting speedup over default FAISS).
   - Point out the **Optuna Trials Log Table** showing parameter progression.

### 5.1 📥 Custom Dataset Upload (CSV Support)

The system accepts vector datasets in three formats — **`.npy`**, **`.fvecs`**, and **`.csv`**:

- **Upload via Dashboard:** Drag-and-drop a `.csv` file into the Upload Card. The system auto-detects and strips header rows, handles whitespace-delimited fallback, and sanitizes NaN/inf values.
- **Upload via API:** `POST /api/upload-dataset` with multipart form data.
- **CLI scripts:** All entry points accept `--csv <path>`:
  ```powershell
  C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe run_experiment.py --csv my_vectors.csv
  C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe benchmark_all.py --csv my_vectors.csv
  C:\Users\USER\AppData\Local\Programs\Python\Python312\python.exe extract_optuna_config.py --csv my_vectors.csv
  ```

**CSV format:** N rows × D columns of floats. Optional header row is auto-detected. The system auto-splits 80% base corpus / 20% query set and computes ground-truth via brute-force L2.
