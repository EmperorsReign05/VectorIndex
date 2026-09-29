import faiss
import numpy as np
import time

class FaissIndexWrapper:
    def __init__(self, d: int, index_type: str, metric: int = faiss.METRIC_L2):
        self.d = d
        self.index_type = index_type.upper()
        self.metric = metric
        self.index = None
        self.params = {}
        
    def build_index(self, params: dict):
        self.params = params
        
        if self.index_type == "FLAT":
            if self.metric == faiss.METRIC_L2:
                self.index = faiss.IndexFlatL2(self.d)
            else:
                self.index = faiss.IndexFlatIP(self.d)
            
        elif self.index_type == "HNSW":
            M = params.get("M", 32)
            self.index = faiss.IndexHNSWFlat(self.d, M, self.metric)
            self.index.hnsw.efConstruction = params.get("efConstruction", 40)
            
        elif self.index_type == "IVF":
            nlist = params.get("nlist", 100)
            quantizer = faiss.IndexFlatL2(self.d)
            self.index = faiss.IndexIVFFlat(quantizer, self.d, nlist, self.metric)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")

    def train(self, vectors: np.ndarray):
        if not self.index.is_trained:
            self.index.train(vectors)

    def add(self, vectors: np.ndarray):
        self.index.add(vectors)
        
    def set_search_params(self, search_params: dict):
        if self.index_type == "HNSW" and "efSearch" in search_params:
            faiss.ParameterSpace().set_index_parameter(self.index, "efSearch", search_params["efSearch"])
        elif self.index_type == "IVF" and "nprobe" in search_params:
            self.index.nprobe = search_params["nprobe"]
            
    def search(self, query_vectors: np.ndarray, k: int = 10):
        start_time = time.perf_counter()
        distances, indices = self.index.search(query_vectors, k)
        end_time = time.perf_counter()
        latency = end_time - start_time
        return distances, indices, latency
