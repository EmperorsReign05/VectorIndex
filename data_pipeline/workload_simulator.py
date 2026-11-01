import threading
import time
import numpy as np
from typing import Optional, Callable

class WorkloadSimulator:
    """
    Simulates production vector query workloads against the IndexManager:
      - 'steady': Continuous uniform queries
      - 'bursty': Injects random traffic spikes
      - 'drift': Injects high-latency or skewed query bursts to trigger drift detection
    """
    def __init__(self, query_vectors: np.ndarray, search_func: Callable[[np.ndarray, int], any]):
        self.query_vectors = query_vectors
        self.search_func = search_func
        self.is_running = False
        self.mode = "steady"  # 'steady', 'bursty', 'drift'
        self.target_qps = 20.0
        self.total_queries_sent = 0
        self._thread: Optional[threading.Thread] = None

    def start(self, mode: str = "steady", target_qps: float = 20.0):
        if self.is_running:
            self.stop()
        self.mode = mode
        self.target_qps = target_qps
        self.is_running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self.is_running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def trigger_burst(self, n_queries: int = 50):
        """Immediately fires a batch of queries to simulate a sudden surge."""
        def _burst():
            indices = np.random.choice(len(self.query_vectors), size=min(n_queries, len(self.query_vectors)))
            for idx in indices:
                q = self.query_vectors[idx:idx+1]
                try:
                    self.search_func(q, 10)
                    self.total_queries_sent += 1
                except Exception:
                    pass
        threading.Thread(target=_burst, daemon=True).start()

    def _run_loop(self):
        n_queries = len(self.query_vectors)
        while self.is_running:
            start_batch = time.perf_counter()
            idx = np.random.randint(0, n_queries)
            q = self.query_vectors[idx:idx+1]

            try:
                self.search_func(q, 10)
                self.total_queries_sent += 1
            except Exception:
                pass

            # Calculate sleep interval to maintain target QPS
            sleep_time = 1.0 / max(1.0, self.target_qps)
            
            # If in bursty mode, randomly spike
            if self.mode == "bursty" and np.random.random() < 0.05:
                sleep_time = 0.001  # burst

            time.sleep(max(0.0005, sleep_time))

    def get_status(self):
        return {
            "is_running": self.is_running,
            "mode": self.mode,
            "target_qps": self.target_qps,
            "total_queries_sent": self.total_queries_sent
        }
