import threading

class AppState:
    def __init__(self):
        self._lock = threading.Lock()
        self.ready = False
        self.model_version = "0.0"  # До первого обучения
        self.data_version = "none"
        self.pipeline_status = "idle" # idle, running, failed
        self.last_quality_report = {"valid": True, "checks_total": 0, "checks_passed": 0, "checks_failed": 0, "failed_checks": []}
        self.last_drift_report = {"drift_detected": False, "drift_score": 0.0, "action_taken": "none"}

    def update_status(self, **kwargs):
        with self._lock:
            for key, value in kwargs.items():
                if hasattr(self, key):
                    setattr(self, key, value)

    def get_status(self):
        with self._lock:
            return {
                "ready": self.ready,
                "model_version": self.model_version,
                "data_version": self.data_version,
                "pipeline_status": self.pipeline_status
            }

# Глобальный синглтон состояния
app_state = AppState()