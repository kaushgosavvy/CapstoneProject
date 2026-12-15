from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

LOG_PATH = Path("logs/predictions.jsonl")


class MonitoringMetrics:
    def __init__(self, log_path: Path = LOG_PATH):
        self.log_path = log_path
        self.total_predictions = 0
        self.total_errors = 0
        self.recent_cancel_flags: deque[int] = deque(maxlen=100)
        self.latencies_ms: list[float] = []

    def record_prediction(
        self,
        endpoint: str,
        model_version: str,
        prediction,
        confidence: float | None,
        latency_ms: float,
    ) -> None:
        self.total_predictions += 1
        self.latencies_ms.append(float(latency_ms))
        if endpoint == "/predict/cancel-risk":
            self.recent_cancel_flags.append(int(prediction))

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": round(float(latency_ms), 3),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def record_error(self) -> None:
        self.total_errors += 1

    def summary(self) -> dict:
        if self.latencies_ms:
            p50, p95, p99 = np.percentile(self.latencies_ms, [50, 95, 99])
        else:
            p50 = p95 = p99 = 0.0

        flag_share = (
            sum(self.recent_cancel_flags) / len(self.recent_cancel_flags)
            if self.recent_cancel_flags
            else 0.0
        )
        return {
            "total_predictions": self.total_predictions,
            "total_errors": self.total_errors,
            "cancel_flag_rate_last_100": round(float(flag_share), 4),
            "latency_p50_ms": round(float(p50), 3),
            "latency_p95_ms": round(float(p95), 3),
            "latency_p99_ms": round(float(p99), 3),
        }


monitor = MonitoringMetrics()


def run_simulation(n_requests: int = 200) -> None:
    from fastapi.testclient import TestClient
    from app.main import app

    if LOG_PATH.exists():
        LOG_PATH.unlink()
    monitor.total_predictions = 0
    monitor.total_errors = 0
    monitor.recent_cancel_flags.clear()
    monitor.latencies_ms.clear()

    test_df = pd.read_csv("data/test.csv")
    test_df["weather"] = test_df["weather"].fillna("clear")
    for col in ["distance_km", "prep_time_min", "rider_load", "order_value_inr"]:
        if col in test_df.columns:
            test_df[col] = test_df[col].fillna(test_df[col].median())

    drop_cols = {"order_id", "customer_id", "delivery_time_min", "cancelled", "refund_issued", "is_value_outlier"}
    feature_cols = [c for c in test_df.columns if c not in drop_cols]

    with TestClient(app) as client:
        for i in range(n_requests):
            row = test_df.iloc[i % len(test_df)][feature_cols].to_dict()
            row["items"] = max(1, int(row["items"]))
            row["promo_used"] = int(row["promo_used"])
            endpoint = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
            resp = client.post(endpoint, json=row)
            assert resp.status_code == 200, f"Request {i} to {endpoint} failed: {resp.text}"

    stats = monitor.summary()
    print("Monitoring Summary:", json.dumps(stats, indent=2))
    print("\n--- 20 Sample Log Lines ---")
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    for line in lines[:20]:
        print(line)


if __name__ == "__main__":
    run_simulation(200)