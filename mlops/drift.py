import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

NUMERIC_MONITOR_COLS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def drift_flag(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_psi(ref: np.ndarray, cur: np.ndarray, n_quantiles: int = 10) -> tuple[float, int]:
    edges = np.quantile(ref, np.linspace(0.0, 1.0, n_quantiles + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0, 1

    n_bins = len(edges) - 1
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)

    ref_share = ref_counts / ref_counts.sum()
    cur_share = cur_counts / cur_counts.sum()

    ref_share = np.where(ref_share == 0, 1e-4, ref_share)
    cur_share = np.where(cur_share == 0, 1e-4, cur_share)

    psi = float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
    return psi, n_bins


def compute_categorical_psi(ref_series: pd.Series, cur_series: pd.Series, categories: list[str]) -> tuple[float, int]:
    ref_vals = ref_series.fillna("missing")
    cur_vals = cur_series.fillna("missing")

    ref_share = np.array([(ref_vals == c).mean() for c in categories], dtype=float)
    cur_share = np.array([(cur_vals == c).mean() for c in categories], dtype=float)

    ref_share = np.where(ref_share == 0, 1e-4, ref_share)
    cur_share = np.where(cur_share == 0, 1e-4, cur_share)

    psi = float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
    return psi, len(categories)


def build_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    target_heavy = round(0.25 * len(shifted))
    current_heavy = int((shifted["weather"] == "heavy_rain").sum())
    n_relabel = max(0, target_heavy - current_heavy)

    candidate_idx = shifted.index[shifted["weather"].fillna("missing") != "heavy_rain"].to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidate_idx, size=n_relabel, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted


def evaluate_drift(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> pd.DataFrame:
    model_features = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    rows = []

    for col in NUMERIC_MONITOR_COLS:
        ref_clean = ref_df[col].dropna().to_numpy(dtype=float)
        cur_clean = cur_df[col].dropna().to_numpy(dtype=float)
        ks_stat, ks_p = ks_2samp(ref_clean, cur_clean)
        psi, n_bins = compute_numeric_psi(ref_clean, cur_clean, n_quantiles=10)
        rows.append({
            "feature": col,
            "model_status": "model feature" if col in model_features else "not a model feature",
            "bins": n_bins,
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 4),
            "psi": round(psi, 4),
            "status": drift_flag(psi),
        })

    w_psi, w_bins = compute_categorical_psi(ref_df["weather"], cur_df["weather"], WEATHER_CATEGORIES)
    rows.append({
        "feature": "weather",
        "model_status": "model feature" if "weather" in model_features else "not a model feature",
        "bins": w_bins,
        "ks_stat": None,
        "ks_pvalue": None,
        "psi": round(w_psi, 4),
        "status": drift_flag(w_psi),
    })

    return pd.DataFrame(rows)


def format_markdown_table(df: pd.DataFrame) -> str:
    lines = [
        "| Feature | Model Status | Bins | KS Stat | KS p-value | PSI | Drift Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, r in df.iterrows():
        ks_s = f"{r['ks_stat']:.4f}" if pd.notna(r["ks_stat"]) else "—"
        ks_p = f"{r['ks_pvalue']:.4f}" if pd.notna(r["ks_pvalue"]) else "—"
        lines.append(
            f"| {r['feature']} | {r['model_status']} | {int(r['bins'])} | {ks_s} | {ks_p} | {r['psi']:.4f} | {r['status']} |"
        )
    return "\n".join(lines)


def main() -> None:
    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    shifted_df = build_shifted_test(test_df, seed=42)

    print("### (a) Drift Check: train.csv vs test.csv (Unshifted)\n")
    unshifted_tbl = evaluate_drift(train_df, test_df)
    print(format_markdown_table(unshifted_tbl))

    print("\n### (b) Drift Check: train.csv vs Shifted test.csv (distance_km + 4, heavy_rain = 25%)\n")
    shifted_tbl = evaluate_drift(train_df, shifted_df)
    print(format_markdown_table(shifted_tbl))


if __name__ == "__main__":
    main()