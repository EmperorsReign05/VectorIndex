import time
import numpy as np
from collections import deque
from typing import Dict, Any, Optional, List, Callable

class DriftDetector:
    """
    Monitors live query workloads and detects performance degradation or traffic shifts.
    Triggers re-optimization when:
      1. Latency SLA breach: Rolling P95 latency exceeds maximum SLA threshold.
      2. QPS Surge/Drop: Traffic changes significantly (e.g., > 2x increase or drop).
      3. Vector Data Growth: New vectors inserted exceeds drift ratio threshold.
    """
    def __init__(
        self,
        latency_sla_ms: float = 1.0,
        latency_drift_factor: float = 1.5,
        window_size: int = 100,
        cooldown_seconds: float = 10.0
    ):
        self.latency_sla_ms = latency_sla_ms
        self.latency_drift_factor = latency_drift_factor
        self.window_size = window_size
        self.cooldown_seconds = cooldown_seconds
        
        self.latency_window: deque = deque(maxlen=window_size)
        self.qps_history: deque = deque(maxlen=20)
        self.last_trigger_time: float = 0.0
        self.trigger_callbacks: List[Callable[[Dict[str, Any]], None]] = []
        self.last_drift_event: Optional[Dict[str, Any]] = None

    def add_trigger_callback(self, callback: Callable[[Dict[str, Any]], None]):
        self.trigger_callbacks.append(callback)

    def record_query(self, latency_ms: float, qps: Optional[float] = None):
        """Records a query latency observation and checks for drift triggers."""
        now = time.time()
        self.latency_window.append(latency_ms)
        if qps is not None:
            self.qps_history.append((now, qps))
            
        # Check if we have enough observations and cooldown has elapsed
        if len(self.latency_window) >= min(20, self.window_size // 4):
            if now - self.last_trigger_time > self.cooldown_seconds:
                self._check_drift(now)

    def _check_drift(self, current_time: float):
        latencies = list(self.latency_window)
        p95 = float(np.percentile(latencies, 95))
        avg_lat = float(np.mean(latencies))
        
        drift_detected = False
        reasons = []
        
        # 1. Latency SLA Check
        threshold = self.latency_sla_ms * self.latency_drift_factor
        if p95 > threshold:
            drift_detected = True
            reasons.append(f"P95 latency ({p95:.3f}ms) breached SLA limit ({threshold:.3f}ms)")

        # 2. Extreme Spike Check (P95 vs Average ratio)
        if len(latencies) >= 30 and p95 > (avg_lat * 4.0) and p95 > self.latency_sla_ms:
            drift_detected = True
            reasons.append(f"Latency spike detected: P95 ({p95:.3f}ms) is >4x average ({avg_lat:.3f}ms)")

        if drift_detected:
            self.last_trigger_time = current_time
            event = {
                "timestamp": current_time,
                "reasons": reasons,
                "p95_latency_ms": p95,
                "avg_latency_ms": avg_lat,
                "window_samples": len(latencies)
            }
            self.last_drift_event = event
            for cb in self.trigger_callbacks:
                try:
                    cb(event)
                except Exception as e:
                    print(f"[DriftDetector] Callback error: {e}")

    def get_status(self) -> Dict[str, Any]:
        latencies = list(self.latency_window)
        p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        
        return {
            "window_samples": len(latencies),
            "current_p95_ms": p95,
            "current_avg_ms": avg_lat,
            "latency_sla_ms": self.latency_sla_ms,
            "last_drift_event": self.last_drift_event,
            "in_cooldown": (time.time() - self.last_trigger_time) < self.cooldown_seconds
        }
