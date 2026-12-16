import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from mlops.drift import build_shifted_test, evaluate_drift, format_markdown_table

TARGET_COLS = ["delivery_time_min", "cancelled", "refund_issued"]

PRIVACY_MAP = {
    "order_id": ("Quasi-Identifier", "Pseudonymise (hashed ID) in analytics; omit from API prediction logs"),
    "customer_id": ("Direct / Pseudonymous Identifier", "Never log in predictions.jsonl; hash before any cross-team export"),
    "restaurant_id": ("Operational Identifier", "Non-personal merchant ID; retained for frequency encoding"),
    "order_ts": ("Quasi-Identifier", "Coarsen to hour/day-of-week for serving; drop raw timestamp in logs"),
    "city": ("Quasi-Identifier", "Coarse geography; retained for fairness auditing only"),
    "items": ("Operational / Non-PII", "Model feature; safe to retain"),
    "order_value_inr": ("Financial / Behavioural", "Model feature; do not log raw basket value in prediction logs"),
    "distance_km": ("Quasi-Identifier (Location Proxy)", "Model feature; avoid combining with exact timestamp outside secure store"),
    "prep_time_min": ("Operational / Non-PII", "Model feature; safe to retain"),
    "rider_load": ("Operational / Non-PII", "Model feature; safe to retain"),
    "weather": ("Environmental / Non-PII", "Model feature; safe to retain"),
    "payment_mode": ("Behavioural / Financial", "Model feature; no card/UPI handle stored"),
    "promo_used": ("Behavioural / Non-PII", "Model feature; safe to retain"),
    "delivery_time_min": ("Operational Outcome", "Training/eval target only; excluded from serving inputs"),
    "cancelled": ("Operational Outcome", "Training/eval target only; excluded from serving inputs"),
    "refund_issued": ("Financial Outcome", "Excluded from features (leakage); restricted to finance/audit"),
    "cuisine": ("Operational / Non-PII", "Public restaurant metadata"),
    "avg_rating": ("Operational / Non-PII", "Public restaurant metadata"),
    "price_tier": ("Operational / Non-PII", "Public restaurant metadata"),
    "signup_days": ("Quasi-Identifier", "Customer tenure; keep in restricted warehouse"),
    "loyalty_tier": ("Behavioural", "Customer segment; keep in restricted warehouse"),
    "rating": ("Behavioural", "Used only for collaborative filtering; aggregate before sharing"),
    "ticket_id": ("Operational Identifier", "Support ticket key; omit from public reports"),
    "category": ("Behavioural", "Support triage label; aggregate for reporting"),
    "text": ("Free-Text (Potential PII)", "Run output_guard PII masking before display; never log raw text"),
    "is_anomaly": ("Audit Label", "Evaluation ground truth only"),
    "doc_id": ("Public Knowledge ID", "Help-center policy ID; non-sensitive"),
    "title": ("Public Knowledge", "Help-center policy title; non-sensitive"),
    "content": ("Public Knowledge", "Help-center policy text; non-sensitive"),
    "question": ("Evaluation Query", "Golden/OOS test prompt; non-sensitive"),
    "expected_doc_id": ("Evaluation Label", "Golden test ground truth; non-sensitive"),
    "expected_answer": ("Evaluation Label", "Golden test reference; non-sensitive"),
}


def compute_fairness(test_df: pd.DataFrame, probs: np.ndarray, threshold: float) -> tuple[pd.DataFrame, dict]:
    y_true = test_df["cancelled"].to_numpy()
    y_pred = (probs >= threshold).astype(int)
    rows = []

    for city in sorted(test_df["city"].unique()):
        mask = (test_df["city"] == city).to_numpy()
        yt = y_true[mask]
        yp = y_pred[mask]
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())

        sel_rate = float(yp.mean())
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rows.append({
            "city": city,
            "n": int(mask.sum()),
            "selection_rate": sel_rate,
            "tpr": tpr,
            "fpr": fpr,
            "precision": prec,
        })

    fdf = pd.DataFrame(rows)
    max_sel = fdf["selection_rate"].max()
    fdf["selection_ratio"] = fdf["selection_rate"] / max_sel
    fdf["flagged_lt_0_80"] = fdf["selection_ratio"] < 0.80

    summary = {
        "dp_diff": float(fdf["selection_rate"].max() - fdf["selection_rate"].min()),
        "eo_diff": float(fdf["tpr"].max() - fdf["tpr"].min()),
        "min_sel_ratio": float(fdf["selection_ratio"].min()),
    }
    return fdf, summary


def build_privacy_rows() -> list[str]:
    lines = [
        "| File | Column / Key | Classification | Handling & Retention Rule |",
        "| --- | --- | --- | --- |",
    ]
    csv_files = [
        "orders.csv", "restaurants.csv", "customers.csv",
        "interactions.csv", "tickets.csv", "anomaly_truth.csv",
    ]
    for fname in csv_files:
        fpath = Path("data") / fname
        if not fpath.exists():
            continue
        cols = pd.read_csv(fpath, nrows=1).columns.tolist()
        for col in cols:
            cls, rule = PRIVACY_MAP.get(col, ("Operational / Non-PII", "Review before external export"))
            lines.append(f"| {fname} | {col} | {cls} | {rule} |")

    for jname in ["help_center.json", "golden_set.json"]:
        jpath = Path("data") / jname
        if not jpath.exists():
            continue
        data = json.loads(jpath.read_text(encoding="utf-8"))
        sample = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) else {})
        for key in sample.keys():
            cls, rule = PRIVACY_MAP.get(key, ("Public Knowledge / Eval", "Non-sensitive static asset"))
            lines.append(f"| {jname} | {key} | {cls} | {rule} |")

    return lines


def compute_oversight_bands(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> list[str]:
    n = len(y_true)
    bands = [
        ("Low Risk (p < 0.12)", probs < threshold, "Auto-dispatch; no intervention"),
        ("Medium Risk (0.12 <= p < 0.30)", (probs >= threshold) & (probs < 0.30), "Automated prep-time check & proactive customer ETA update"),
        ("High Risk (p >= 0.30)", probs >= 0.30, "Human ops / support review + restaurant confirmation call"),
    ]
    lines = [
        "| Risk Band | Test Orders | Volume / 1,000 Orders | Actual Cancel Rate | Policy Action | Expected Cost / 1,000 Orders (INR) |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for label, mask, action in bands:
        cnt = int(mask.sum())
        vol_1k = cnt / n * 1000.0
        cancels = int(y_true[mask].sum()) if cnt > 0 else 0
        non_cancels = cnt - cancels
        rate = cancels / cnt if cnt > 0 else 0.0
        if label.startswith("Low"):
            cost_1k = (cancels * 120.0) / n * 1000.0
        else:
            cost_1k = (non_cancels * 15.0) / n * 1000.0
        lines.append(f"| {label} | {cnt} | {vol_1k:.1f} | {rate:.2%} | {action} | {cost_1k:.2f} |")
    return lines


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    threshold = float(json.loads(Path("models/cancel_threshold.json").read_text())["threshold"])

    X_test = test_df.drop(columns=[c for c in TARGET_COLS if c in test_df.columns])
    probs = cancel_pipe.predict_proba(X_test)[:, 1]
    y_test = test_df["cancelled"].to_numpy()

    # Drift tables (Task 5)
    unshifted_tbl = format_markdown_table(evaluate_drift(train_df, test_df))
    shifted_tbl = format_markdown_table(evaluate_drift(train_df, build_shifted_test(test_df, seed=42)))

    # Fairness (Task 6i)
    fdf, fsum = compute_fairness(test_df, probs, threshold)
    fairness_lines = [
        "| City | N | Selection Rate | TPR | FPR | Precision | Selection Ratio | Flagged (< 0.80) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, r in fdf.iterrows():
        fairness_lines.append(
            f"| {r['city']} | {int(r['n'])} | {r['selection_rate']:.4f} | {r['tpr']:.4f} | "
            f"{r['fpr']:.4f} | {r['precision']:.4f} | {r['selection_ratio']:.4f} | "
            f"{'YES' if r['flagged_lt_0_80'] else 'NO'} |"
        )

    privacy_lines = build_privacy_rows()
    oversight_lines = compute_oversight_bands(y_test, probs, threshold)

    report = [
        "# Part E: Serving, Monitoring, Drift & Responsible AI",
        "",
        "## 1. Drift Detection (Task 5)",
        "",
        "### (a) Reference (train.csv) vs Unshifted Test (test.csv)",
        unshifted_tbl,
        "",
        "### (b) Reference (train.csv) vs Shifted Test (distance_km + 4, heavy_rain = 25%)",
        shifted_tbl,
        "",
        "### Retraining Rule",
        "If any model feature remains in the `monitor` band (`0.1 <= PSI <= 0.2`) for two consecutive weekly checks, we investigate upstream data/seasonality changes and schedule a shadow retrain on the latest sliding window. If any critical model feature crosses `PSI > 0.2` (`significant drift`) with a significant KS shift (`p < 0.01`)—or if live ETA RMSE / cancellation PR-AUC degrades past the release gate—we trigger an immediate retrain and pass all three `mlops/pipeline_gates.py` checks before promoting the new model.",
        "",
        "## 2. Fairness Audit Across Cities (Task 6i)",
        "",
        "\n".join(fairness_lines),
        "",
        f"- **Demographic Parity Difference:** `{fsum['dp_diff']:.4f}`",
        f"- **Equal-Opportunity Difference (TPR gap):** `{fsum['eo_diff']:.4f}`",
        f"- **Minimum Selection Ratio:** `{fsum['min_sel_ratio']:.4f}` (4/5ths threshold = `0.8000`)",
        "- **Mitigation & Trade-off:** If any city falls below the `0.80` selection-ratio threshold, apply city-specific post-processing thresholds (or reweight training loss by city) to equalise recall/selection rate, trading off a small increase in false-positive intervention cost (`INR 15/order`) in lower-risk cities for equitable cancellation coverage.",
        "",
        "## 3. Privacy & Data Classification (Task 6ii)",
        "",
        "\n".join(privacy_lines),
        "",
        "- **Logging Pseudonymisation Decision:** `logs/predictions.jsonl` records only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`, omitting `customer_id`, `order_id`, and raw request payloads so operational telemetry cannot be linked back to an individual.",
        "- **Pseudonymisation vs. Anonymisation:** Pseudonymisation replaces direct identifiers with reversible or linkable keys (such as hashed customer IDs) so records remain linkable under controlled access, whereas anonymisation irreversibly strips or generalises identifying attributes so re-identification is no longer reasonably possible.",
        "",
        "## 4. Human Oversight Policy (Task 6iv)",
        "",
        "\n".join(oversight_lines),
    ]

    out_path = Path("reports/partE_serving_and_responsible_ai.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"Fairness summary: {fsum}")


if __name__ == "__main__":
    main()