import json
import numpy as np

from pathlib import Path
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import monitoring, LOG_FILE


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Remove previous log file for a clean test
if LOG_FILE.exists():
    LOG_FILE.unlink()


# Synthetic test request
payload = {
    "restaurant_id": 101,
    "order_ts": "2026-12-18T12:30:00",
    "city": "Pune",
    "items": 2,
    "order_value_inr": 350.0,
    "distance_km": 3.5,
    "prep_time_min": 20.0,
    "rider_load": 2,
    "weather": "clear",
    "payment_mode": "upi",
    "promo_used": 0
}


print("Starting 200 simulated API requests...")

with TestClient(app) as client:

    for i in range(200):

        if i % 2 == 0:

            response = client.post(
                "/predict/eta",
                json=payload
            )

        else:

            response = client.post(
                "/predict/cancel-risk",
                json=payload
            )

        assert response.status_code == 200, (
            f"Request {i + 1} failed: "
            f"{response.text}"
        )

        if (i + 1) % 50 == 0:
            print(f"Completed {i + 1} requests.")


# Collect monitoring metrics
metrics = monitoring.get_metrics()

latencies = np.array(
    metrics["latencies_ms"]
)

p50 = np.percentile(latencies, 50)
p95 = np.percentile(latencies, 95)
p99 = np.percentile(latencies, 99)

print("\n========== MONITORING RESULTS ==========")

print("Total predictions:", metrics["total_predictions"])
print("Total errors:", metrics["total_errors"])

print(
    "Cancellation flagged share:",
    round(
        metrics["cancel_flagged_share_last_100"],
        4
    )
)

print("Latency observations:", len(latencies))

print("\nLatency Percentiles (milliseconds)")
print("P50:", round(p50, 3))
print("P95:", round(p95, 3))
print("P99:", round(p99, 3))


# Verify the JSONL file
with open(
    LOG_FILE,
    "r",
    encoding="utf-8"
) as file:

    log_lines = file.readlines()


assert len(log_lines) == 200

print("\nTotal JSON log lines:", len(log_lines))

print("\n========== 20 SAMPLE LOG LINES ==========")

for line in log_lines[:20]:
    print(line.strip())


print("\nALL 200 MONITORING TESTS PASSED!")
