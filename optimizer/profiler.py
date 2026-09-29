import time
from collections import deque

class WorkloadProfiler:
    def __init__(self, window_size_seconds: int = 60):
        self.window_size_seconds = window_size_seconds
        self.queries = deque()
        self.total_queries = 0
        
    def record_query(self, metadata: dict = None):
        now = time.time()
        self.queries.append((now, metadata or {}))
        self.total_queries += 1
        self._cleanup(now)
        
    def _cleanup(self, current_time):
        while self.queries and (current_time - self.queries[0][0]) > self.window_size_seconds:
            self.queries.popleft()
            
    def get_qps(self):
        self._cleanup(time.time())
        if not self.queries:
            return 0.0
        
        time_span = self.queries[-1][0] - self.queries[0][0]
        if time_span <= 0:
            return float(len(self.queries))
        
        return len(self.queries) / time_span
        
    def get_workload_profile(self):
        return {
            "current_qps": self.get_qps(),
            "total_queries_recorded": self.total_queries,
            "queries_in_window": len(self.queries)
        }
