import json
import threading

from collections import deque
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "predictions.jsonl"


class MonitoringMetrics:

    def __init__(self):

        self.total_predictions = 0
        self.total_errors = 0

        self.cancel_flags = deque(maxlen=100)

        self.latencies_ms = []

        self.lock = threading.Lock()

    def record_prediction(
        self,
        endpoint,
        prediction,
        confidence,
        latency_ms,
        model_version,
        flagged=None
    ):

        with self.lock:

            self.total_predictions += 1

            self.latencies_ms.append(latency_ms)

            if endpoint == "/predict/cancel-risk":
                self.cancel_flags.append(bool(flagged))

            LOG_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            log_entry = {
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),

                "model_version": model_version,

                "endpoint": endpoint,

                "prediction": prediction,

                "confidence": confidence,

                "latency_ms": round(
                    float(latency_ms), 3
                )
            }

            with open(
                LOG_FILE,
                "a",
                encoding="utf-8"
            ) as file:

                file.write(
                    json.dumps(log_entry) + "\n"
                )

    def record_error(self):

        with self.lock:
            self.total_errors += 1

    def get_metrics(self):

        with self.lock:

            flagged_share = (
                sum(self.cancel_flags) /
                len(self.cancel_flags)
                if self.cancel_flags
                else 0.0
            )

            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flagged_share_last_100": flagged_share,
                "latency_count": len(self.latencies_ms),
                "latencies_ms": list(self.latencies_ms)
            }


monitoring = MonitoringMetrics()
