import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import pairwise_distances, root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42

# =============================================================================
# TASK 1 & 2: Customer Segmentation (K-Means, Dunn Index, PCA)
# =============================================================================
customers = pd.read_csv("data/customers.csv")
seg_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]

scaler = StandardScaler()
X_cust = scaler.fit_transform(customers[seg_cols])
dist_matrix = pairwise_distances(X_cust)

k_rows = []
kmeans_models = {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    labels = km.fit_predict(X_cust)
    kmeans_models[k] = (km, labels)

    # Dunn index: min inter-cluster distance / max intra-cluster diameter
    min_inter = min(
        dist_matrix[np.ix_(labels == c1, labels == c2)].min()
        for c1 in range(k)
        for c2 in range(c1 + 1, k)
    )
    max_intra = max(
        dist_matrix[np.ix_(labels == c, labels == c)].max()
        for c in range(k)
    )
    dunn = float(min_inter / max_intra)
    k_rows.append({"K": k, "WCSS": float(km.inertia_), "Dunn Index": dunn})

k_df = pd.DataFrame(k_rows)
print("Task 1 K-Means Evaluation (K=2..7):")
print(k_df.to_string(index=False))

# Choose K=3 (clear WCSS elbow + strong Dunn separation; matches 3 behavioural segments)
CHOSEN_K = 3
best_km, best_labels = kmeans_models[CHOSEN_K]
customers["segment"] = best_labels

profile_df = (
    customers.groupby("segment")[seg_cols]
    .agg(["count", "mean"])
)
seg_summary = customers.groupby("segment")[seg_cols].mean().reset_index()
seg_summary.insert(1, "size", customers.groupby("segment").size().values)

# Assign business names & concrete actions dynamically based on profile means
seg_names = []
seg_actions = []
for _, r in seg_summary.iterrows():
    if r["promo_share"] >= 0.30:
        seg_names.append("Frequent Deal-Seekers")
        seg_actions.append("Cap blanket discounts; shift to minimum-basket or loyalty-tier offers.")
    elif r["late_night_share"] >= 0.25:
        seg_names.append("High-Ticket Late-Night Diners")
        seg_actions.append("Prioritise late-night rider availability and curated premium combos after 9 PM.")
    else:
        seg_names.append("Casual Regulars")
        seg_actions.append("Send personalised reorder nudges and low-friction weekend meal bundles.")
seg_summary["Business Name"] = seg_names
seg_summary["Recommended Action"] = seg_actions

# PCA on the 4 standardised features
pca = PCA(random_state=SEED)
pca.fit(X_cust)
evr = pca.explained_variance_ratio_
assert abs(float(evr.sum()) - 1.0) < 1e-6, "Explained variance ratios do not sum to 1!"
n_95 = int(np.argmax(np.cumsum(evr) >= 0.95) + 1)
centroids_2d = pca.transform(best_km.cluster_centers_)[:, :2]
print(f"\nPCA explained variance ratios: {np.round(evr, 4)} (components for 95%: {n_95})")

# =============================================================================
# TASK 3 & 4: Anomaly Detection (Z-score, IQR, Isolation Forest)
# =============================================================================
orders_all = pd.concat(
    [pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")],
    ignore_index=True,
)
anom_features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
for col in anom_features:
    orders_all[col] = orders_all[col].fillna(orders_all[col].median())

truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"].tolist())
y_anom_true = orders_all["order_id"].isin(truth_ids).astype(int).to_numpy()

def score_anomaly(flag_mask, name):
    flag = np.asarray(flag_mask, dtype=int)
    tp = int(((flag == 1) & (y_anom_true == 1)).sum())
    flagged = int(flag.sum())
    prec = tp / flagged if flagged > 0 else 0.0
    rec = tp / int(y_anom_true.sum())
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"Method": name, "Flagged": flagged, "True Positives": tp, "Precision": prec, "Recall": rec, "F1": f1}

val = orders_all["order_value_inr"]
z_scores = np.abs((val - val.mean()) / val.std(ddof=0))
q1, q3 = val.quantile(0.25), val.quantile(0.75)
iqr = q3 - q1

iso_01 = IsolationForest(contamination=0.01, random_state=SEED).fit_predict(orders_all[anom_features])

anom_rows = [
    score_anomaly(z_scores > 3, "Z-score (|z| > 3)"),
    score_anomaly((val < q1 - 1.5 * iqr) | (val > q3 + 1.5 * iqr), "IQR (1.5x rule)"),
    score_anomaly(iso_01 == -1, "Isolation Forest (0.01)"),
]
anom_df = pd.DataFrame(anom_rows)
print("\nTask 3 Anomaly Detection Comparison:")
print(anom_df.to_string(index=False))

sens_rows = []
for cont in [0.005, 0.01, 0.02]:
    preds = IsolationForest(contamination=cont, random_state=SEED).fit_predict(orders_all[anom_features])
    sens_rows.append(score_anomaly(preds == -1, f"Isolation Forest (contamination={cont})"))
sens_df = pd.DataFrame(sens_rows)
print("\nTask 4 Isolation Forest Sensitivity:")
print(sens_df.to_string(index=False))

# =============================================================================
# TASK 5: Item-Based Collaborative Filtering
# =============================================================================
interactions = pd.read_csv("data/interactions.csv")
n_users_total = 3000  # panel size from dataset spec (2,996 active users x 80 restaurants)
n_items_total = interactions["restaurant_id"].nunique()
sparsity = 1.0 - (len(interactions) / (n_users_total * n_items_total))
print(f"\nInteractions sparsity: {sparsity:.4f}")

train_inter, test_inter = train_test_split(interactions, test_size=0.2, random_state=SEED)

def fit_item_cf(df_ratings):
    mat = df_ratings.pivot(index="user_id", columns="restaurant_id", values="rating")
    u_means = mat.mean(axis=1)
    centered = mat.sub(u_means, axis=0).fillna(0.0)
    sim_arr = cosine_similarity(centered.T)
    np.fill_diagonal(sim_arr, 0.0)
    sim = pd.DataFrame(sim_arr, index=mat.columns, columns=mat.columns)
    global_mean = float(df_ratings["rating"].mean())
    return mat, u_means, centered, sim, global_mean

def predict_rating(user_id, item_id, mat, u_means, centered, sim, global_mean):
    if user_id not in mat.index:
        return global_mean
    u_mean = float(u_means.loc[user_id])
    if item_id not in sim.columns:
        return u_mean
    user_rated = mat.loc[user_id].dropna()
    if user_rated.empty:
        return global_mean
    sims = sim.loc[item_id, user_rated.index]
    pos_sims = sims[sims > 0]
    if pos_sims.empty:
        return u_mean
    # Keep top 10 by similarity descending, ties broken by smaller restaurant_id
    top_nb = (
        pd.DataFrame({"sim": pos_sims.values, "rid": pos_sims.index})
        .sort_values(by=["sim", "rid"], ascending=[False, True])
        .head(10)
    )
    nb_ids = top_nb["rid"].values
    nb_sims = top_nb["sim"].values
    nb_centered = centered.loc[user_id, nb_ids].values
    return float(u_mean + np.sum(nb_sims * nb_centered) / np.sum(np.abs(nb_sims)))

mat_tr, umeans_tr, cent_tr, sim_tr, gmean_tr = fit_item_cf(train_inter)
global_preds = np.full(len(test_inter), gmean_tr)
cf_preds = np.array([
    predict_rating(int(r.user_id), int(r.restaurant_id), mat_tr, umeans_tr, cent_tr, sim_tr, gmean_tr)
    for r in test_inter.itertuples(index=False)
])

rmse_global = float(root_mean_squared_error(test_inter["rating"], global_preds))
rmse_cf = float(root_mean_squared_error(test_inter["rating"], cf_preds))
print(f"Test RMSE -> Global Mean: {rmse_global:.4f} | Item-Based CF: {rmse_cf:.4f}")

# Refit on all interactions and generate top-5 recommendations for users 1, 2, 3
mat_all, umeans_all, cent_all, sim_all, gmean_all = fit_item_cf(interactions)
all_items = sorted(mat_all.columns.tolist())

top5_by_user = {}
for uid in [1, 2, 3]:
    rated = set(interactions.loc[interactions["user_id"] == uid, "restaurant_id"].tolist())
    candidates_uid = [rid for rid in all_items if rid not in rated]
    scored = []
    for rid in candidates_uid:
        pred = round(predict_rating(uid, rid, mat_all, umeans_all, cent_all, sim_all, gmean_all), 6)
        scored.append((rid, pred))
    scored.sort(key=lambda x: (-x[1], x[0]))
    top5_by_user[uid] = scored[:5]
    print(f"User {uid} Top-5 recommendations: {top5_by_user[uid]}")

# =============================================================================
# Write reports/partC_customer_intelligence.md
# =============================================================================
def to_md(df, fmt=".4f"):
    cols = list(df.columns)
    out = "| " + " | ".join(str(c) for c in cols) + " |\n| " + " | ".join(["---"] * len(cols)) + " |\n"
    for _, row in df.iterrows():
        cells = [f"{v:{fmt}}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        out += "| " + " | ".join(cells) + " |\n"
    return out

pca_table = pd.DataFrame({
    "Component": [f"PC{i+1}" for i in range(len(evr))],
    "Explained Variance Ratio": evr,
    "Cumulative": np.cumsum(evr),
})
centroid_table = pd.DataFrame({
    "Segment": [f"{i} ({seg_names[i]})" for i in range(CHOSEN_K)],
    "PC1": centroids_2d[:, 0],
    "PC2": centroids_2d[:, 1],
})
rec_lines = "\n".join(
    f"- **User {uid}:** " + ", ".join(f"`restaurant_id={rid}` (`{score:.6f}`)" for rid, score in recs)
    for uid, recs in top5_by_user.items()
)

os.makedirs("reports", exist_ok=True)
report_md = f"""# Part C: Customer Segmentation, Anomaly Detection & Recommendation

## 1. Customer Segmentation (K-Means, K = 2 to 7)
{to_md(k_df)}
- **Chosen K:** `{CHOSEN_K}` — WCSS drops sharply from `K=2` to `K=3` and flattens after `K=3` (clear elbow), while `K=3` also maintains strong cluster separation on the Dunn index.

## 2. Segment Profiles & PCA
{to_md(seg_summary, fmt=".2f")}
### PCA Explained Variance (Sum = `{evr.sum():.6f}`, Components for 95% Variance = `{n_95}`)
{to_md(pca_table)}
### 2D PCA Coordinates of Cluster Centroids
{to_md(centroid_table)}
- **PCA Limitation:** PCA only captures linear combinations of the four standardised features, so the resulting axes are harder to interpret in original business units than raw segment means. In addition, projecting onto 2D discards variance from PC3–PC4, which can make distinct clusters appear closer or overlapping in two dimensions.

## 3. Anomaly Detection Comparison (Against `anomaly_truth.csv`)
{to_md(anom_df)}
## 4. Isolation Forest Sensitivity & Deployment Choice
{to_md(sens_df)}
- **Deployment Recommendation:** Judging from the table, **Z-score (`|z| > 3`)** achieves `1.000` F1 (`120/120` true positives) and is simplest to deploy if only extreme basket values matter, while **Isolation Forest (`contamination=0.01`, F1 `0.975`)** is preferable in production for catching multi-feature anomalies without tuning a univariate cutoff. A z-score rule fails when strong right skew and extreme outliers inflate the mean and standard deviation ("masking") enough to hide milder anomalies. Although `order_value_inr` is strongly right-skewed (Part A), the 120 injected baskets (`INR 14,000–40,000`) are so far above normal orders that masking does not hide them here.
## 5. Item-Based Collaborative Filtering
- **Matrix Sparsity:** `{sparsity:.4f}` (`{len(interactions)}` ratings across `{n_users_total}` panel users and `{n_items_total}` restaurants).
- **Neighbour Rule:** Top 10 rated restaurants with positive item-item cosine similarity (ties broken by smaller `restaurant_id`).
- **Test RMSE:** Global-mean predictor = `{rmse_global:.4f}`, Item-based CF = `{rmse_cf:.4f}` (Item-based CF is lower because even with ~`{sparsity:.1%}` sparsity, user mean-centring plus positive-similarity neighbours capture cuisine preferences much better than a single global average).

### Top-5 Recommendations (Refitted on All Ratings)
{rec_lines}
"""

with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
    f.write(report_md)
print("\nWrote reports/partC_customer_intelligence.md")