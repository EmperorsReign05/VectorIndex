import threading
import time
import numpy as np
from typing import Dict, Any, Optional, Tuple
from optimizer.faiss_wrapper import FaissIndexWrapper

class IndexManager:
    """
    Thread-safe dual-index coordinator supporting zero-downtime hot-swapping.
    Maintains an active index serving live search traffic while building 
    a pending/new index in the background.
    """
    def __init__(self, d: int):
        self.d = d
        self.active_wrapper: Optional[FaissIndexWrapper] = None
        self.pending_wrapper: Optional[FaissIndexWrapper] = None
        self.active_config: Dict[str, Any] = {}
        self.is_swapping: bool = False
        self.swap_count: int = 0
        self.last_swap_time: Optional[float] = None
        
        # Reader-Writer lock primitives
        self._lock = threading.RLock()
        self._bg_thread: Optional[threading.Thread] = None

    def initialize_index(
        self, 
        index_type: str, 
        build_params: dict, 
        search_params: dict, 
        vectors: np.ndarray
    ):
        """Initializes the baseline active index."""
        with self._lock:
            wrapper = FaissIndexWrapper(self.d, index_type)
            wrapper.build_index(build_params)
            wrapper.train(vectors)
            wrapper.add(vectors)
            wrapper.set_search_params(search_params)
            
            self.active_wrapper = wrapper
            self.active_config = {
                "index_type": index_type,
                "build_params": build_params,
                "search_params": search_params,
                "vector_count": len(vectors),
                "dimension": self.d,
            }
            self.last_swap_time = time.time()

    def search(self, query_vectors: np.ndarray, k: int = 10) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Thread-safe query execution on the currently active index.
        Guarantees zero downtime even during index swaps.
        """
        with self._lock:
            if self.active_wrapper is None:
                raise RuntimeError("No active index initialized.")
            target_wrapper = self.active_wrapper

        return target_wrapper.search(query_vectors, k=k)

    def reindex_async(
        self, 
        new_index_type: str, 
        new_build_params: dict, 
        new_search_params: dict, 
        vectors: np.ndarray,
        on_complete_callback: Optional[callable] = None
    ):
        """
        Asynchronously builds a new index in a background thread
        and atomically swaps it once completed.
        """
        with self._lock:
            if self.is_swapping:
                return False, "Reindexing already in progress."
            self.is_swapping = True

        def _worker():
            try:
                # 1. Build and train pending index in background
                pending = FaissIndexWrapper(self.d, new_index_type)
                pending.build_index(new_build_params)
                pending.train(vectors)
                pending.add(vectors)
                pending.set_search_params(new_search_params)
                
                # 2. Atomic pointer swap under lock
                with self._lock:
                    old_wrapper = self.active_wrapper
                    self.active_wrapper = pending
                    self.active_config = {
                        "index_type": new_index_type,
                        "build_params": new_build_params,
                        "search_params": new_search_params,
                        "vector_count": len(vectors),
                        "dimension": self.d,
                    }
                    self.swap_count += 1
                    self.last_swap_time = time.time()
                    self.is_swapping = False
                
                # Release old wrapper resources cleanly
                del old_wrapper
                
                if on_complete_callback:
                    on_complete_callback(True, self.active_config)
            except Exception as e:
                with self._lock:
                    self.is_swapping = False
                if on_complete_callback:
                    on_complete_callback(False, str(e))

        self._bg_thread = threading.Thread(target=_worker, daemon=True)
        self._bg_thread.start()
        return True, "Reindexing started in background."

    def get_status(self) -> Dict[str, Any]:
        """Returns the live status of the index manager."""
        with self._lock:
            return {
                "active_config": self.active_config,
                "is_swapping": self.is_swapping,
                "swap_count": self.swap_count,
                "last_swap_time": self.last_swap_time,
                "dimension": self.d,
            }
