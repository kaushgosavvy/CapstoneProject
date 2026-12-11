import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

TARGET_COLS = ["delivery_time_min", "cancelled", "refund_issued"]


def _to_dense(arr):
    return arr.toarray() if hasattr(arr, "toarray") else np.asarray(arr)


def check_data_quality_gate(
    train_df: pd.DataFrame,
    eta_pipeline,
    cancel_pipeline,
    min_minority_share: float = 0.05,
) -> tuple[bool, list[str]]:
    reasons = []
    X_train = train_df.drop(columns=[c for c in TARGET_COLS if c in train_df.columns])

    # 1. No missing values after pipeline imputation
    X_eta = _to_dense(eta_pipeline[:-1].transform(X_train))
    X_cancel = _to_dense(cancel_pipeline[:-1].transform(X_train))
    eta_nans = int(np.isnan(X_eta).sum())
    cancel_nans = int(np.isnan(X_cancel).sum())
    if eta_nans > 0 or cancel_nans > 0:
        reasons.append(f"Missing values remain after imputation: eta={eta_nans}, cancel={cancel_nans}")

    # 2. Exact feature count expected by each final estimator
    eta_expected = getattr(eta_pipeline[-1], "n_features_in_", X_eta.shape[1])
    cancel_expected = getattr(cancel_pipeline[-1], "n_features_in_", X_cancel.shape[1])
    if X_eta.shape[1] != eta_expected:
        reasons.append(f"ETA feature count mismatch: got {X_eta.shape[1]}, expected {eta_expected}")
    if X_cancel.shape[1] != cancel_expected:
        reasons.append(f"Cancel feature count mismatch: got {X_cancel.shape[1]}, expected {cancel_expected}")

    # 3. Binary cancelled target
    if train_df["cancelled"].isna().any():
        reasons.append("Target 'cancelled' contains missing values.")
    unique_vals = set(train_df["cancelled"].dropna().unique().tolist())
    if unique_vals != {0, 1}:
        reasons.append(f"Target 'cancelled' is not binary {{0, 1}}: found {sorted(unique_vals)}")

    # 4. No constant features after preprocessing
    eta_const = int((np.ptp(X_eta, axis=0) == 0).sum())
    cancel_const = int((np.ptp(X_cancel, axis=0) == 0).sum())
    if eta_const > 0 or cancel_const > 0:
        reasons.append(f"Constant features detected: eta={eta_const}, cancel={cancel_const}")

    # 5. Minority-class share >= configurable threshold
    pos_share = float(train_df["cancelled"].mean())
    minority_share = min(pos_share, 1.0 - pos_share)
    if minority_share < min_minority_share:
        reasons.append(
            f"Minority-class share {minority_share:.4f} is below threshold {min_minority_share:.4f}"
        )

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"All checks passed (eta_features={X_eta.shape[1]}, cancel_features={X_cancel.shape[1]}, "
            f"minority_share={minority_share:.4f} >= {min_minority_share:.4f})."
        )
    return passed, reasons


def check_model_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eta_pipeline,
    cancel_pipeline,
    min_eta_reduction: float = 0.30,
    min_prauc_mult: float = 2.0,
) -> tuple[bool, list[str], np.ndarray, np.ndarray]:
    reasons = []
    X_test = test_df.drop(columns=[c for c in TARGET_COLS if c in test_df.columns])
    y_train_eta = train_df["delivery_time_min"].to_numpy()
    y_test_eta = test_df["delivery_time_min"].to_numpy()
    y_test_cancel = test_df["cancelled"].to_numpy()

    eta_preds = eta_pipeline.predict(X_test)
    cancel_probs = cancel_pipeline.predict_proba(X_test)[:, 1]

    # 1. ETA test RMSE >= 30% below mean baseline
    baseline_rmse = float(np.sqrt(np.mean((y_test_eta - y_train_eta.mean()) ** 2)))
    eta_rmse = float(np.sqrt(np.mean((y_test_eta - eta_preds) ** 2)))
    reduction = (baseline_rmse - eta_rmse) / baseline_rmse
    if reduction < min_eta_reduction:
        reasons.append(
            f"ETA RMSE reduction {reduction:.2%} is below {min_eta_reduction:.0%} "
            f"(eta_rmse={eta_rmse:.4f}, baseline={baseline_rmse:.4f})"
        )

    # 2. Cancel probabilities valid (no NaN, within [0, 1])
    if np.isnan(cancel_probs).any() or not ((cancel_probs >= 0.0) & (cancel_probs <= 1.0)).all():
        reasons.append("Cancel probabilities contain NaN or out-of-range values.")
    else:
        # 3. Cancel PR-AUC >= 2x positive rate
        pos_rate = float(y_test_cancel.mean())
        pr_auc = float(average_precision_score(y_test_cancel, cancel_probs))
        if pr_auc < min_prauc_mult * pos_rate:
            reasons.append(
                f"Cancel PR-AUC {pr_auc:.4f} is below {min_prauc_mult:.1f}x positive rate "
                f"({min_prauc_mult * pos_rate:.4f})"
            )

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"All checks passed (eta_rmse={eta_rmse:.4f}, reduction={reduction:.2%}, "
            f"cancel_pr_auc={pr_auc:.4f} vs 2x_pos_rate={min_prauc_mult * pos_rate:.4f})."
        )
    return passed, reasons, eta_preds, cancel_probs


def check_output_gate(
    eta_preds: np.ndarray,
    cancel_probs: np.ndarray,
    threshold: float,
) -> tuple[bool, list[str]]:
    reasons = []
    cancel_labels = (cancel_probs >= threshold).astype(int)

    if not set(np.unique(cancel_labels).tolist()).issubset({0, 1}):
        reasons.append(f"Cancel labels contain invalid values: {np.unique(cancel_labels).tolist()}")

    if np.isnan(eta_preds).any() or not (eta_preds > 0).all():
        reasons.append("ETA predictions contain NaN or non-positive values (<= 0).")

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"All checks passed (cancel_labels={{0, 1}}, eta_min={eta_preds.min():.2f} > 0, "
            f"threshold={threshold:.2f})."
        )
    return passed, reasons


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Part E Task 3 release gates.")
    parser.add_argument("--min-minority-share", type=float, default=0.05)
    parser.add_argument("--min-eta-reduction", type=float, default=0.30)
    parser.add_argument("--min-prauc-mult", type=float, default=2.0)
    args = parser.parse_args()

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    eta_pipeline = joblib.load("models/eta_pipeline.joblib")
    cancel_pipeline = joblib.load("models/cancel_pipeline.joblib")
    threshold = float(json.loads(Path("models/cancel_threshold.json").read_text())["threshold"])

    g1_pass, g1_reasons = check_data_quality_gate(
        train_df, eta_pipeline, cancel_pipeline, min_minority_share=args.min_minority_share
    )
    g2_pass, g2_reasons, eta_preds, cancel_probs = check_model_gate(
        train_df, test_df, eta_pipeline, cancel_pipeline,
        min_eta_reduction=args.min_eta_reduction, min_prauc_mult=args.min_prauc_mult,
    )
    g3_pass, g3_reasons = check_output_gate(eta_preds, cancel_probs, threshold)

    results = [
        ("Data-Quality Gate", g1_pass, g1_reasons),
        ("Model Gate", g2_pass, g2_reasons),
        ("Output Gate", g3_pass, g3_reasons),
    ]
    for name, passed, reasons in results:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")
        for r in reasons:
            print(f"  - {r}")

    overall = g1_pass and g2_pass and g3_pass
    print(f"OVERALL RELEASE GATES: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())