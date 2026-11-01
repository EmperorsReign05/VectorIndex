import numpy as np
import pytest
import time
import threading
from optimizer.index_manager import IndexManager
from optimizer.drift_detector import DriftDetector

@pytest.fixture
def dummy_dataset():
    np.random.seed(42)
    d = 16
    n_base = 500
    n_query = 20
    xb = np.random.random((n_base, d)).astype(np.float32)
    xq = np.random.random((n_query, d)).astype(np.float32)
    return xb, xq, d

def test_index_manager_lifecycle_and_hot_swap(dummy_dataset):
    xb, xq, d = dummy_dataset
    mgr = IndexManager(d=d)
    
    # 1. Initialize Active Index
    mgr.initialize_index(
        index_type="HNSW",
        build_params={"M": 8, "efConstruction": 20},
        search_params={"efSearch": 10},
        vectors=xb
    )
    status = mgr.get_status()
    assert status["active_config"]["index_type"] == "HNSW"
    assert status["swap_count"] == 0

    # 2. Perform search
    dist, ind, lat = mgr.search(xq[:1], k=5)
    assert ind.shape == (1, 5)
    assert lat > 0

    # 3. Trigger Async Reindex (Hot Swap to IVF)
    event_done = threading.Event()
    def on_complete(success, config):
        assert success is True
        event_done.set()

    started, msg = mgr.reindex_async(
        new_index_type="IVF",
        new_build_params={"nlist": 30},
        new_search_params={"nprobe": 5},
        vectors=xb,
        on_complete_callback=on_complete
    )
    assert started is True

    # 4. Concurrently query while reindexing is happening!
    for _ in range(10):
        d_sub, i_sub, _ = mgr.search(xq[:1], k=5)
        assert len(i_sub[0]) == 5

    # 5. Wait for swap to complete
    event_done.wait(timeout=5.0)
    assert event_done.is_set()

    # 6. Verify status updated to IVF
    status_after = mgr.get_status()
    assert status_after["active_config"]["index_type"] == "IVF"
    assert status_after["swap_count"] == 1

def test_drift_detector():
    detector = DriftDetector(latency_sla_ms=0.5, latency_drift_factor=1.5, window_size=50, cooldown_seconds=0.1)
    
    events = []
    detector.add_trigger_callback(lambda ev: events.append(ev))

    # Record healthy queries (low latency)
    for _ in range(30):
        detector.record_query(latency_ms=0.1)

    assert len(events) == 0

    # Inject latency breach
    for _ in range(15):
        detector.record_query(latency_ms=1.2)

    assert len(events) >= 1
    assert "breached SLA limit" in events[0]["reasons"][0]
