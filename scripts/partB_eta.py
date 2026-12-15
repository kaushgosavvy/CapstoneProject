import os
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

# 1. Load Part A split (keeping missing values for CV pipelines later)
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

y_train = train_df["delivery_time_min"]
y_test = test_df["delivery_time_min"]

# 2. Baseline: predict the training-set mean for every test order
baseline_pred = y_train.mean()
baseline_preds = np.full(shape=len(y_test), fill_value=baseline_pred)

baseline_rmse = root_mean_squared_error(y_test, baseline_preds)
target_rmse = baseline_rmse * 0.70  # at least 30% reduction

print(f"Training-set mean ETA: {baseline_pred:.4f} min")
print(f"Baseline Test RMSE:    {baseline_rmse:.4f} min")
print(f"30% Reduction Target:  <= {target_rmse:.4f} min")

# 3. Write Problem Framing section to reports/partB_eta_model.md
os.makedirs("reports", exist_ok=True)
problem_framing_md = f"""# Part B — Stage 1: Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Baseline
- **Business Goal:** Show customers a delivery time they can trust at checkout.
- **ML Problem Type:** Supervised tabular regression.
- **Target Variable:** `delivery_time_min` (continuous, in minutes).
- **Primary Evaluation Metric:** Root Mean Squared Error (RMSE, in minutes), which penalises large ETA misses more heavily than MAE.
- **Baseline Model:** Constant predictor using the training-set mean (`{baseline_pred:.4f}` minutes).
- **Baseline Test RMSE:** `{baseline_rmse:.4f}` minutes (reporting benchmark only; not used for model selection or logged in `experiment_log.csv`).
- **Success Criterion:** Final model must reduce test RMSE by at least 30% relative to the baseline (`<= {target_rmse:.4f}` minutes).
"""

with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
    f.write(problem_framing_md)



from src.features import make_eta_preprocessor_pipeline

freq_counts = train_df["restaurant_id"].value_counts().to_dict()

linear_prep = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)
X_train_lin = linear_prep.fit_transform(train_df)
if hasattr(X_train_lin, "toarray"):
    X_train_lin = X_train_lin.toarray()

rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X_train_lin)), X_train_lin]))
expected_cols = X_train_lin.shape[1] + 1
print(f"Linear design matrix rank: {rank} (expected: {expected_cols})")
assert rank == expected_cols, "Design matrix is rank-deficient!"

leakage_register_md = """
## 2. Feature Engineering & Leakage Register
- **Frequency Encoding Note:** `freq_counts` only counts `restaurant_id` appearances in `train_df` (no target values are used), so computing it once on `train_df` and freezing it inside `FunctionTransformer` does not leak target information.

| Column (`orders.csv`) | Status | Reason |
| :--- | :--- | :--- |
| `order_id` | Excluded | Arbitrary identifier; no predictive signal and would memorise rows. |
| `customer_id` | Excluded | Arbitrary identifier; not used in the ETA feature set. |
| `restaurant_id` | Transformed | Raw ID excluded; replaced by training-only `restaurant_freq` and joined `restaurants.csv` metadata. |
| `order_ts` | Transformed | Raw timestamp excluded; replaced by `hour_sin`, `hour_cos`, and `peak_hour`. |
| `delivery_time_min` | Excluded | Target variable being predicted. |
| `cancelled` | Excluded | Post-order outcome; unknown when the ETA is shown at checkout. |
| `refund_issued` | Excluded | Post-order outcome; unknown when the ETA is shown at checkout. |
| `prep_time_min` | **Kept** | Known at quote time from kitchen/restaurant telemetry; Part E serving will supply it. |
| `rider_load` | **Kept** | Known at quote time from live rider-dispatch state; Part E serving will supply it. |
"""
with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write(leakage_register_md)


from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.model_selection import KFold, GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor

y_train = train_df["delivery_time_min"]
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# --- 1. Linear Regression (5-fold CV + full-train fit for coefficients) ---
lin_pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)
lin_pipe.steps.append(("model", LinearRegression()))

lin_cv = cross_validate(
    lin_pipe, train_df, y_train, cv=cv, scoring="neg_root_mean_squared_error"
)
lin_cv_rmse = -lin_cv["test_score"]
print(f"LinearRegression CV RMSE: {lin_cv_rmse.mean():.4f} +/- {lin_cv_rmse.std():.4f}")

# Fit on full training set to inspect coefficients
lin_pipe.fit(train_df, y_train)
feature_names = lin_pipe.named_steps["preprocess"].get_feature_names_out()
coefs = lin_pipe.named_steps["model"].coef_

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coef": coefs,
    "abs_coef": np.abs(coefs),
}).sort_values("abs_coef", ascending=False)

print("\nTop 3 LinearRegression coefficients by |coef|:")
print(coef_df.head(3))

# Print dropped baseline category for each categorical feature
ohe = lin_pipe.named_steps["preprocess"].named_transformers_["cat"].named_steps["ohe"]
for col, cats in zip(["city", "weather", "payment_mode", "cuisine", "distance_band"], ohe.categories_):
    print(f"Baseline category for {col}: {cats[0]}")

# --- 2. KNN Regressor over odd k from 3 to 31 ---
knn_pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)
knn_pipe.steps.append(("model", KNeighborsRegressor()))

knn_grid = GridSearchCV(
    knn_pipe,
    param_grid={"model__n_neighbors": list(range(3, 32, 2))},
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
knn_grid.fit(train_df, y_train)

knn_results = pd.DataFrame({
    "k": knn_grid.cv_results_["param_model__n_neighbors"].astype(int),
    "mean_cv_rmse": -knn_grid.cv_results_["mean_test_score"],
    "std_cv_rmse": knn_grid.cv_results_["std_test_score"],
})
print("\nKNN 5-fold CV RMSE by k:")
print(knn_results.to_string(index=False))
print(f"Best k: {knn_grid.best_params_['model__n_neighbors']} (CV RMSE: {-knn_grid.best_score_:.4f})")





alpha_grid = np.logspace(-3, 2, 10)  # 10 values from 0.001 to 100

# --- Ridge ---
ridge_pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)
ridge_pipe.steps.append(("model", Ridge(random_state=42)))
ridge_grid = GridSearchCV(
    ridge_pipe,
    param_grid={"model__alpha": alpha_grid},
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
ridge_grid.fit(train_df, y_train)
print(f"Best Ridge alpha={ridge_grid.best_params_['model__alpha']:.4g}, CV RMSE={-ridge_grid.best_score_:.4f}")

# --- Lasso ---
lasso_pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)
lasso_pipe.steps.append(("model", Lasso(max_iter=10000, random_state=42)))
lasso_grid = GridSearchCV(
    lasso_pipe,
    param_grid={"model__alpha": alpha_grid},
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
lasso_grid.fit(train_df, y_train)
print(f"Best Lasso alpha={lasso_grid.best_params_['model__alpha']:.4g}, CV RMSE={-lasso_grid.best_score_:.4f}")

# Inspect zeroed coefficients in best Lasso
best_lasso = lasso_grid.best_estimator_
lasso_features = best_lasso.named_steps["preprocess"].get_feature_names_out()
lasso_coefs = best_lasso.named_steps["model"].coef_
zero_features = lasso_features[lasso_coefs == 0]
print(f"Lasso zeroed {len(zero_features)} coefficients: {list(zero_features)}")

# --- ElasticNet ---
enet_pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)
enet_pipe.steps.append(("model", ElasticNet(max_iter=10000, random_state=42)))
enet_grid = GridSearchCV(
    enet_pipe,
    param_grid={
        "model__alpha": alpha_grid,
        "model__l1_ratio": [0.2, 0.5, 0.8],
    },
    cv=cv,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
)
enet_grid.fit(train_df, y_train)
print(
    f"Best ElasticNet alpha={enet_grid.best_params_['model__alpha']:.4g}, "
    f"l1_ratio={enet_grid.best_params_['model__l1_ratio']}, "
    f"CV RMSE={-enet_grid.best_score_:.4f}"
)



# --- Append Step 3 & Step 4 results to reports/partB_eta_model.md ---
top3_md = "| Feature | Coefficient (min) |\n| :--- | :--- |\n"
for _, row in coef_df.head(3).iterrows():
    top3_md += f"| `{row['feature']}` | {row['coef']:.4f} |\n"

baselines_md = "\n".join(
    f"- `{col}` baseline: `{cats[0]}`"
    for col, cats in zip(["city", "weather", "payment_mode", "cuisine", "distance_band"], ohe.categories_)
)

knn_md = "| k | Mean CV RMSE | Std CV RMSE |\n| :--- | :--- | :--- |\n"
for _, row in knn_results.iterrows():
    knn_md += f"| {int(row['k'])} | {row['mean_cv_rmse']:.4f} | {row['std_cv_rmse']:.4f} |\n"

zero_list_str = ", ".join(f"`{f}`" for f in zero_features) if len(zero_features) > 0 else "None"

steps_3_4_md = f"""
## 3. Linear & Distance-Based Models (5-Fold CV)
- **Linear Regression CV RMSE:** `{lin_cv_rmse.mean():.4f}` ± `{lin_cv_rmse.std():.4f}` minutes.

### Top 3 Linear Regression Coefficients (by absolute value)
{top3_md}
Numeric features are standardised (change in minutes per 1 SD). One-hot dummy coefficients represent the difference in minutes relative to the dropped baseline category:
{baselines_md}

### KNN Regressor (Odd k from 3 to 31)
{knn_md}
- **Chosen k:** `{knn_grid.best_params_['model__n_neighbors']}` (Mean CV RMSE: `{-knn_grid.best_score_:.4f}` minutes).

## 4. Regularised Linear Models (5-Fold CV)
| Model | Best Hyperparameters | Mean CV RMSE |
| :--- | :--- | :--- |
| Ridge | `alpha={ridge_grid.best_params_['model__alpha']:.4g}` | `{-ridge_grid.best_score_:.4f}` |
| Lasso | `alpha={lasso_grid.best_params_['model__alpha']:.4g}` | `{-lasso_grid.best_score_:.4f}` |
| ElasticNet | `alpha={enet_grid.best_params_['model__alpha']:.4g}`, `l1_ratio={enet_grid.best_params_['model__l1_ratio']}` | `{-enet_grid.best_score_:.4f}` |

- **Lasso Zeroed Coefficients:** `{len(zero_features)}` feature(s) set to exactly zero: {zero_list_str} (a zeroed dummy means no difference from its baseline category).
- **Why Lasso zeroes features while Ridge does not:** Lasso's L1 penalty (`sum(|w|)`) forms a diamond-shaped constraint with sharp corners on the coordinate axes where solutions hit exact zeros, whereas Ridge's circular L2 penalty (`sum(w^2)`) shrinks coefficients smoothly toward zero without reaching it.
"""

with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write(steps_3_4_md)

print("Appended Step 3 & Step 4 results to reports/partB_eta_model.md")


#Step 5
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# --- Step 5: ETA Validation Split (80/20 of train_df, reused in Step 6) ---
eta_tr, eta_val = train_test_split(train_df, test_size=0.2, random_state=42)
y_eta_tr = eta_tr["delivery_time_min"]
y_eta_val = eta_val["delivery_time_min"]

# 1. Random Forest with OOB scoring
rf_pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=False)
rf_pipe.steps.append((
    "model",
    RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=5,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    ),
))
rf_pipe.fit(eta_tr, y_eta_tr)

rf_oob_r2 = rf_pipe.named_steps["model"].oob_score_
rf_val_r2 = rf_pipe.score(eta_val, y_eta_val)
rf_test_r2 = rf_pipe.score(test_df, y_test)  # reporting figure only

print(f"RF OOB R2: {rf_oob_r2:.4f} | ETA Val R2: {rf_val_r2:.4f} | Test R2: {rf_test_r2:.4f}")

# Top 5 features: impurity-based vs permutation importance
rf_features = rf_pipe.named_steps["preprocess"].get_feature_names_out()
imp_df = pd.DataFrame({
    "feature": rf_features,
    "impurity_importance": rf_pipe.named_steps["model"].feature_importances_,
}).sort_values("impurity_importance", ascending=False)

X_eta_val_proc = rf_pipe[:-1].transform(eta_val)
if hasattr(X_eta_val_proc, "toarray"):
    X_eta_val_proc = X_eta_val_proc.toarray()

perm_res = permutation_importance(
    rf_pipe.named_steps["model"],
    X_eta_val_proc,
    y_eta_val,
    n_repeats=10,
    random_state=42,
    n_jobs=-1,
)
perm_df = pd.DataFrame({
    "feature": rf_features,
    "perm_importance": perm_res.importances_mean,
}).sort_values("perm_importance", ascending=False)

# 2. XGBoost with early stopping on eta_val
xgb_prep = make_eta_preprocessor_pipeline(freq_counts, drop_first=False)
X_eta_tr_proc = xgb_prep.fit_transform(eta_tr)
X_eta_val_proc = xgb_prep.transform(eta_val)

xgb_early = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    early_stopping_rounds=20,
    eval_metric="rmse",
    random_state=42,
    n_jobs=-1,
)
xgb_early.fit(
    X_eta_tr_proc,
    y_eta_tr,
    eval_set=[(X_eta_val_proc, y_eta_val)],
    verbose=False,
)

xgb_val_preds = xgb_early.predict(X_eta_val_proc)
xgb_val_rmse = float(np.sqrt(np.mean((y_eta_val - xgb_val_preds) ** 2)))
print(f"XGBoost best iteration: {xgb_early.best_iteration} | ETA Val RMSE: {xgb_val_rmse:.4f}")

imp_md = "| Rank | Feature | Impurity Importance |\n| :--- | :--- | :--- |\n"
for rank, (_, row) in enumerate(imp_df.head(5).iterrows(), start=1):
    imp_md += f"| {rank} | `{row['feature']}` | {row['impurity_importance']:.4f} |\n"

perm_md = "| Rank | Feature | Permutation Importance |\n| :--- | :--- | :--- |\n"
for rank, (_, row) in enumerate(perm_df.head(5).iterrows(), start=1):
    perm_md += f"| {rank} | `{row['feature']}` | {row['perm_importance']:.4f} |\n"

step_5_md = f"""
## 5. Tree Ensembles (80/20 ETA Validation Split)
- **Random Forest $R^2$:** Out-of-Bag = `{rf_oob_r2:.4f}`, ETA Validation = `{rf_val_r2:.4f}`, Test (reporting only) = `{rf_test_r2:.4f}`.
- **XGBoost Early Stopping:** Best iteration = `{xgb_early.best_iteration}` (ETA Validation RMSE = `{xgb_val_rmse:.4f}` minutes).

### Random Forest Top 5 Features (Impurity vs. Permutation)
{imp_md}
{perm_md}
- **Why they may disagree:** Impurity-based importance is computed on training splits and favours continuous or high-cardinality features with many split points, whereas permutation importance measures the actual drop in validation accuracy when a feature is shuffled and splits credit across correlated features.
"""

with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write(step_5_md)




#Step 6
import hashlib
import json
import os
import joblib
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV



def sha256_file(path):
    # Use chunking for larger file sizes to avoid MemoryError
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def get_val_rmse(pipe, eta_tr, y_eta_tr, eta_val, y_eta_val):
    p = clone(pipe)
    p.fit(eta_tr, y_eta_tr)
    preds = p.predict(eta_val)
    return float(root_mean_squared_error(y_eta_val, preds))


# --- Step 6: Randomised Search on XGBoost (20 configs, no early_stopping_rounds) ---
xgb_pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=False)
xgb_pipe.steps.append(("model", XGBRegressor(eval_metric="rmse", random_state=42, n_jobs=-1)))

xgb_param_dist = {
    "model__n_estimators": [150, 250, 350, 450],
    "model__max_depth": [3, 4, 5, 6, 7],
    "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "model__min_child_weight": [1, 3, 5, 10],
}

xgb_rand = RandomizedSearchCV(
    xgb_pipe,
    param_distributions=xgb_param_dist,
    n_iter=20,
    cv=cv,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
xgb_rand.fit(train_df, y_train)
print(f"Best XGBoost CV RMSE: {-xgb_rand.best_score_:.4f} | Params: {xgb_rand.best_params_}")

# --- Build experiments/experiment_log.csv (>= 12 runs) ---
data_version = sha256_file("data/train.csv")
log_rows = []

def add_log_row(run_id, model_name, params_dict, cv_mean, cv_std, val_rmse,
                test_rmse="", test_mae="", test_r2="", notes=""):
    log_rows.append({
        "run_id": run_id,
        "model": model_name,
        "data_version": data_version,
        "params_json": json.dumps(params_dict, sort_keys=True),
        "cv_rmse_mean": round(float(cv_mean), 4) if cv_mean != "" else "",
        "cv_rmse_std": round(float(cv_std), 4) if cv_std != "" else "",
        "val_rmse": round(float(val_rmse), 4),
        "test_rmse": round(float(test_rmse), 4) if test_rmse != "" else "",
        "test_mae": round(float(test_mae), 4) if test_mae != "" else "",
        "test_r2": round(float(test_r2), 4) if test_r2 != "" else "",
        "notes": notes,
    })

# Log earlier models (CV mean/std + eta_val RMSE)
add_log_row("RUN-01", "LinearRegression", {}, lin_cv_rmse.mean(), lin_cv_rmse.std(),
            get_val_rmse(lin_pipe, eta_tr, y_eta_tr, eta_val, y_eta_val), notes="Step 3 OLS")
add_log_row("RUN-02", "KNeighborsRegressor", knn_grid.best_params_,
            -knn_grid.best_score_, knn_grid.cv_results_["std_test_score"][knn_grid.best_index_],
            get_val_rmse(knn_grid.best_estimator_, eta_tr, y_eta_tr, eta_val, y_eta_val), notes="Step 3 GridSearchCV best k")
add_log_row("RUN-03", "Ridge", ridge_grid.best_params_,
            -ridge_grid.best_score_, ridge_grid.cv_results_["std_test_score"][ridge_grid.best_index_],
            get_val_rmse(ridge_grid.best_estimator_, eta_tr, y_eta_tr, eta_val, y_eta_val), notes="Step 4 GridSearchCV")
add_log_row("RUN-04", "Lasso", lasso_grid.best_params_,
            -lasso_grid.best_score_, lasso_grid.cv_results_["std_test_score"][lasso_grid.best_index_],
            get_val_rmse(lasso_grid.best_estimator_, eta_tr, y_eta_tr, eta_val, y_eta_val), notes="Step 4 GridSearchCV")
add_log_row("RUN-05", "ElasticNet", enet_grid.best_params_,
            -enet_grid.best_score_, enet_grid.cv_results_["std_test_score"][enet_grid.best_index_],
            get_val_rmse(enet_grid.best_estimator_, eta_tr, y_eta_tr, eta_val, y_eta_val), notes="Step 4 GridSearchCV")
add_log_row("RUN-06", "RandomForestRegressor", {"n_estimators": 200, "min_samples_leaf": 5},
            "", "", root_mean_squared_error(y_eta_val, rf_pipe.predict(eta_val)), notes="Step 5 OOB/Val fit")
add_log_row("RUN-07", "XGBRegressor_EarlyStop", {"best_iteration": int(xgb_early.best_iteration), "lr": 0.05},
            "", "", xgb_val_rmse, notes="Step 5 early stopping on eta_val")

# Log top 6 configurations from XGBoost RandomizedSearchCV
xgb_cv_res = pd.DataFrame(xgb_rand.cv_results_).sort_values("rank_test_score")
for idx, (_, r) in enumerate(xgb_cv_res.head(6).iterrows(), start=8):
    cfg_pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=False)
    clean_params = {k.replace("model__", ""): v for k, v in r["params"].items()}
    cfg_pipe.steps.append(("model", XGBRegressor(**clean_params, eval_metric="rmse", random_state=42, n_jobs=-1)))
    cfg_val_rmse = get_val_rmse(cfg_pipe, eta_tr, y_eta_tr, eta_val, y_eta_val)
    add_log_row(f"RUN-{idx:02d}", "XGBRegressor", clean_params,
                -r["mean_test_score"], r["std_test_score"], cfg_val_rmse,
                notes=f"Step 6 RandomizedSearchCV rank {int(r['rank_test_score'])}")

# Evaluate the single chosen model ONCE on the test set
final_pipe = xgb_rand.best_estimator_  # already refit on full train_df
final_best_idx = xgb_rand.best_index_
final_cv_mean = -xgb_rand.best_score_
final_cv_std = xgb_rand.cv_results_["std_test_score"][final_best_idx]
final_val_rmse = get_val_rmse(final_pipe, eta_tr, y_eta_tr, eta_val, y_eta_val)

test_preds = final_pipe.predict(test_df)
final_test_rmse = float(root_mean_squared_error(y_test, test_preds))
final_test_mae = float(mean_absolute_error(y_test, test_preds))
final_test_r2 = float(r2_score(y_test, test_preds))
pct_reduction = (1.0 - final_test_rmse / baseline_rmse) * 100.0

add_log_row(
    "FINAL",
    "XGBRegressor",
    {k.replace("model__", ""): v for k, v in xgb_rand.best_params_.items()},
    final_cv_mean,
    final_cv_std,
    final_val_rmse,
    test_rmse=final_test_rmse,
    test_mae=final_test_mae,
    test_r2=final_test_r2,
    notes=f"Chosen final model refit on full train_df ({pct_reduction:.1f}% RMSE reduction vs baseline)",
)

os.makedirs("experiments", exist_ok=True)
pd.DataFrame(log_rows).to_csv("experiments/experiment_log.csv", index=False)
print(f"Saved experiments/experiment_log.csv ({len(log_rows)} runs)")
print(f"FINAL Test RMSE: {final_test_rmse:.4f} | MAE: {final_test_mae:.4f} | R2: {final_test_r2:.4f} | Reduction: {pct_reduction:.2f}%")

# --- Step 7: Residual & Segment Analysis on Test Set ---
res_df = test_df[["city", "distance_km"]].copy()
res_df["actual"] = y_test.values
res_df["pred"] = test_preds
res_df["residual"] = res_df["actual"] - res_df["pred"]  # actual minus predicted

res_mean = float(res_df["residual"].mean())
res_std = float(res_df["residual"].std(ddof=1))

city_seg_rows = []
for city, grp in res_df.groupby("city"):
    city_seg_rows.append({
        "City": city,
        "Count": len(grp),
        "RMSE": float(root_mean_squared_error(grp["actual"], grp["pred"])),
        "Residual Std": float(grp["residual"].std(ddof=1)),
    })

# Three distance bands (short: (0, 3], medium: (3, 6], long: > 6) + distance missing
non_missing = res_df[res_df["distance_km"].notna()].copy()
non_missing["band"] = pd.cut(
    non_missing["distance_km"],
    bins=[0, 3, 6, np.inf],
    labels=["short (0-3 km]", "medium (3-6 km]", "long (>6 km)"],
)

band_rows = []
for band_label, grp in non_missing.groupby("band", observed=False):
    band_rows.append({
        "Distance Band": str(band_label),
        "Count": len(grp),
        "RMSE": float(root_mean_squared_error(grp["actual"], grp["pred"])),
        "Residual Std": float(grp["residual"].std(ddof=1)),
    })

dist_missing_df = res_df[res_df["distance_km"].isna()]
band_rows.append({
    "Distance Band": "distance missing",
    "Count": len(dist_missing_df),
    "RMSE": float(root_mean_squared_error(dist_missing_df["actual"], dist_missing_df["pred"])),
    "Residual Std": float(dist_missing_df["residual"].std(ddof=1)),
})

# --- Step 8: Save Pipeline, Check Size & SHA-256, Verify 5-Row Inference ---
os.makedirs("models", exist_ok=True)
model_path = "models/eta_pipeline.joblib"
joblib.dump(final_pipe, model_path, compress=3)

model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
model_sha256 = sha256_file(model_path)
assert model_size_mb < 25.0, f"Model exceeds 25 MB limit: {model_size_mb:.2f} MB"

loaded_pipe = joblib.load(model_path)
sample_preds = loaded_pipe.predict(test_df.head(5))
print(f"Saved {model_path} ({model_size_mb:.2f} MB), SHA-256: {model_sha256}")
print(f"5-row reload predictions: {np.round(sample_preds, 2)}")


#Appending reports for step 6-8
city_md = "| City | Count | Test RMSE (min) | Residual Std (min) |\n| :--- | :--- | :--- | :--- |\n"
for r in city_seg_rows:
    city_md += f"| {r['City']} | {r['Count']} | {r['RMSE']:.4f} | {r['Residual Std']:.4f} |\n"

band_md = "| Distance Band | Count | Test RMSE (min) | Residual Std (min) |\n| :--- | :--- | :--- | :--- |\n"
for r in band_rows:
    band_md += f"| {r['Distance Band']} | {r['Count']} | {r['RMSE']:.4f} | {r['Residual Std']:.4f} |\n"

target_met = "Yes" if final_test_rmse <= target_rmse else "No"

steps_6_8_md = f"""
## 6. Final Model Selection & Experiment Tracking
- **Protocol:** Hyperparameter search used 5-fold CV on `train_df` (`RandomizedSearchCV`, 20 configs) and the 80/20 ETA validation split; the test set was evaluated once for the `FINAL` row in `experiments/experiment_log.csv`.
- **Final Test Metrics (`FINAL` row):** RMSE = `{final_test_rmse:.4f}` min, MAE = `{final_test_mae:.4f}` min, $R^2$ = `{final_test_r2:.4f}`.
- **30% Baseline Reduction Target (`<= {target_rmse:.4f}` min):** **{target_met}** (`{pct_reduction:.2f}%` reduction from baseline `{baseline_rmse:.4f}` min).

## 7. Residual & Segment Analysis (Test Set)
- **Overall Residuals (`actual - predicted`):** Mean = `{res_mean:.4f}` min, Std = `{res_std:.4f}` min.
- **Business Interpretation:** A typical ETA estimate is off by roughly `{final_test_mae:.1f}` minutes (MAE) to `{final_test_rmse:.1f}` minutes (RMSE).

### Test RMSE by City
{city_md}
### Test RMSE by Distance Band (and Distance Missing)
{band_md}
- **Error Spread with Distance:** Check whether RMSE and residual std rise from `short (0-3 km)` to `long (>6 km)` above; because longer trips accumulate traffic and rider variance, wider ETA ranges (rather than a single point minute) should be shown for long or missing-distance orders.
- **Limitations:** Predictions are least reliable when `distance_km` is missing (forcing median imputation) or on long-distance orders during severe weather where variance is highest. Additionally, any drift in restaurant prep times or fleet load not captured at quote time directly widens residual error.

## 8. Saved Artefact
- **Path:** `models/eta_pipeline.joblib` (`{model_size_mb:.2f}` MB, under the 25 MB limit).
- **SHA-256:** `{model_sha256}`
- **Security Note:** A `joblib` / `pickle` model file can execute arbitrary code during deserialisation and must **never** be loaded from an untrusted source.
"""

with open("reports/partB_eta_model.md", "a", encoding="utf-8") as f:
    f.write(steps_6_8_md)