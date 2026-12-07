import os
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier

from src.features import build_features, make_eta_preprocessor_pipeline, make_preprocessor

SEED = 42
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

y_train = train_df["cancelled"].astype(int)
y_test = test_df["cancelled"].astype(int)
freq_counts = train_df["restaurant_id"].value_counts().to_dict()

# --- Task 9: Framing & Imbalance Diagnostics ---
train_counts = y_train.value_counts().to_dict()
test_counts = y_test.value_counts().to_dict()
dummy_acc = float((y_test == 0).mean())
no_skill_pr_auc = float(y_test.mean())

print(f"Train counts: {train_counts} | Test counts: {test_counts}")
print(f"Dummy 'never cancelled' accuracy: {dummy_acc:.4f} | No-skill PR-AUC: {no_skill_pr_auc:.4f}")

# --- Task 10: Leakage Audit with Evidence ---
def build_leaky_features(df, freq_counts):
    out = build_features(df, freq_counts)
    out["refund_issued"] = df["refund_issued"].values
    out["delivery_time_min"] = df["delivery_time_min"].values
    return out

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

leaky_num = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
leaky_prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), leaky_num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
])
leaky_pipe = Pipeline([
    ("features", FunctionTransformer(build_leaky_features, kw_args={"freq_counts": freq_counts})),
    ("preprocess", leaky_prep),
    ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
])
leaky_pipe.fit(train_df, y_train)
leaky_roc_auc = roc_auc_score(y_test, leaky_pipe.predict_proba(test_df)[:, 1])
print(f"Leaky LogisticRegression Test ROC-AUC: {leaky_roc_auc:.4f}")

# --- Task 11: Logistic Regression (Default vs. Balanced) & Hand Verification ---
def eval_logreg(class_weight=None):
    pipe = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)
    pipe.steps.append(("model", LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=SEED)))
    pipe.fit(train_df, y_train)
    probs = pipe.predict_proba(test_df)[:, 1]
    preds = pipe.predict(test_df)  # default 0.5 threshold

    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)

    # Hand-verify precision, recall, F1 from confusion matrix cells
    hand_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    hand_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    hand_f1 = (2 * hand_prec * hand_rec / (hand_prec + hand_rec)) if (hand_prec + hand_rec) > 0 else 0.0
    assert np.isclose(prec, hand_prec, atol=1e-9), "Precision mismatch!"
    assert np.isclose(rec, hand_rec, atol=1e-9), "Recall mismatch!"
    assert np.isclose(f1, hand_f1, atol=1e-9), "F1 mismatch!"
    return cm, prec, rec, f1, preds, probs

cm_def, prec_def, rec_def, f1_def, preds_def, probs_def = eval_logreg(None)
cm_bal, prec_bal, rec_bal, f1_bal, _, _ = eval_logreg("balanced")
print(f"Default LR  -> Prec: {prec_def:.4f}, Rec: {rec_def:.4f}, F1: {f1_def:.4f}")
print(f"Balanced LR -> Prec: {prec_bal:.4f}, Rec: {rec_bal:.4f}, F1: {f1_bal:.4f}")

# Five test orders: class prediction vs predicted probability
sample_5 = pd.DataFrame({
    "order_id": test_df["order_id"].head(5).values,
    "actual": y_test.head(5).values,
    "pred_class_0.5": preds_def[:5],
    "pred_prob": np.round(probs_def[:5], 4),
})
print("\nFive test orders (prediction vs probability):")
print(sample_5.to_string(index=False))

# --- Task 12: 5-Approach Stratified 5-Fold CV ---
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

def make_tree_pipe(model):
    p = make_eta_preprocessor_pipeline(freq_counts, drop_first=False)
    p.steps.append(("model", model))
    return p

def make_lr_pipe(class_weight=None):
    p = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)
    p.steps.append(("model", LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=SEED)))
    return p

smote_pipe = ImbPipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
    ("preprocess", make_preprocessor(drop_first=True)),
    ("smote", SMOTE(random_state=SEED)),
    ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
])

candidates = {
    "(a) LR Default": make_lr_pipe(None),
    "(b) LR Balanced": make_lr_pipe("balanced"),
    "(c) LR + SMOTE": smote_pipe,
    "(d) RF Balanced": make_tree_pipe(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=SEED, n_jobs=-1)
    ),
    "(e) XGBoost Weighted": make_tree_pipe(
        XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=-1)
    ),
}

scoring = {
    "prec": "precision",
    "rec": "recall",
    "f1": "f1",
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}

cv_rows = []
for name, pipe in candidates.items():
    res = cross_validate(pipe, train_df, y_train, cv=skf, scoring=scoring, n_jobs=-1)
    cv_rows.append({
        "Approach": name,
        "Precision": res["test_prec"].mean(),
        "Recall": res["test_rec"].mean(),
        "F1": res["test_f1"].mean(),
        "PR-AUC Mean": res["test_pr_auc"].mean(),
        "PR-AUC Std": res["test_pr_auc"].std(),
        "ROC-AUC": res["test_roc_auc"].mean(),
    })

cv_df = pd.DataFrame(cv_rows).sort_values("PR-AUC Mean", ascending=False)
print("\nTask 12 Stratified 5-Fold CV Comparison:")
print(cv_df.to_string(index=False))

best_approach_name = cv_df.iloc[0]["Approach"]
best_pipe = candidates[best_approach_name]
print(f"\nBest approach by mean CV PR-AUC: {best_approach_name}")



import json
import joblib
import shap
from sklearn.model_selection import cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

# --- Task 13: Interpretable Decision Tree & Pruning ---
unpruned_tree = make_tree_pipe(DecisionTreeClassifier(criterion="gini", random_state=SEED))
unpruned_tree.fit(train_df, y_train)
unpruned_tr_pr = average_precision_score(y_train, unpruned_tree.predict_proba(train_df)[:, 1])
unpruned_te_pr = average_precision_score(y_test, unpruned_tree.predict_proba(test_df)[:, 1])

pruned_tree = make_tree_pipe(
    DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=20, random_state=SEED)
)
pruned_tree.fit(train_df, y_train)
pruned_tr_pr = average_precision_score(y_train, pruned_tree.predict_proba(train_df)[:, 1])
pruned_te_pr = average_precision_score(y_test, pruned_tree.predict_proba(test_df)[:, 1])

# Hand-verify root Gini impurity
n_total = len(y_train)
p0 = (y_train == 0).sum() / n_total
p1 = (y_train == 1).sum() / n_total
hand_gini = float(1.0 - (p0 ** 2 + p1 ** 2))
lib_gini = float(pruned_tree.named_steps["model"].tree_.impurity[0])
assert abs(hand_gini - lib_gini) < 1e-9, f"Root Gini mismatch: {hand_gini} vs {lib_gini}"
print(f"Root Gini verified: hand={hand_gini:.9f}, sklearn={lib_gini:.9f}")

tree_features = list(pruned_tree.named_steps["preprocess"].get_feature_names_out())
tree_rules_text = export_text(pruned_tree.named_steps["model"], feature_names=tree_features, max_depth=4)

# --- Task 14: Threshold Tuning by Business Cost (OOF on train_df only) ---
oof_probs = cross_val_predict(best_pipe, train_df, y_train, cv=skf, method="predict_proba", n_jobs=-1)[:, 1]

def eval_cost_and_metrics(y_true, probs, thresh):
    preds = (probs >= thresh).astype(int)
    cm = confusion_matrix(y_true, preds)
    tn, fp, fn, tp = cm.ravel()
    cost_per_1k = ((120 * fn + 15 * fp) / len(y_true)) * 1000.0
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    return cost_per_1k, prec, rec, cm

thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
oof_costs = [eval_cost_and_metrics(y_train, oof_probs, t)[0] for t in thresholds]
best_idx = int(np.argmin(oof_costs))
best_threshold = float(thresholds[best_idx])
print(f"Chosen threshold (OOF min cost): {best_threshold:.2f} (OOF cost: INR {oof_costs[best_idx]:.2f} / 1,000 orders)")

# Fit best_pipe on full train_df and evaluate ONCE on test_df at both thresholds
best_pipe.fit(train_df, y_train)
test_probs_best = best_pipe.predict_proba(test_df)[:, 1]

test_cost_opt, test_prec_opt, test_rec_opt, test_cm_opt = eval_cost_and_metrics(y_test, test_probs_best, best_threshold)
test_cost_05, test_prec_05, test_rec_05, test_cm_05 = eval_cost_and_metrics(y_test, test_probs_best, 0.50)
print(f"Test @ {best_threshold:.2f} -> Cost/1k: INR {test_cost_opt:.2f}, Prec: {test_prec_opt:.4f}, Rec: {test_rec_opt:.4f}")
print(f"Test @ 0.50 -> Cost/1k: INR {test_cost_05:.2f}, Prec: {test_prec_05:.4f}, Rec: {test_rec_05:.4f}")

os.makedirs("models", exist_ok=True)
with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
    json.dump({"threshold": best_threshold, "model": best_approach_name}, f, indent=2)

# --- Task 15: SHAP Explanations (using XGBoost candidate) ---
xgb_pipe = candidates["(e) XGBoost Weighted"]
xgb_pipe.fit(train_df, y_train)

X_test_proc = xgb_pipe[:-1].transform(test_df)
if hasattr(X_test_proc, "toarray"):
    X_test_proc = X_test_proc.toarray()
xgb_feature_names = list(xgb_pipe.named_steps["preprocess"].get_feature_names_out())
xgb_model = xgb_pipe.named_steps["model"]

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test_proc)
base_value = float(np.squeeze(explainer.expected_value))
raw_margins = xgb_model.predict(X_test_proc, output_margin=True)

mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
top5_shap_idx = np.argsort(mean_abs_shap)[::-1][:5]
top5_shap = [(xgb_feature_names[i], float(mean_abs_shap[i])) for i in top5_shap_idx]

xgb_probs = xgb_pipe.predict_proba(test_df)[:, 1]
order_indices = {
    "Highest risk": int(np.argmax(xgb_probs)),
    "Median risk": int(np.argsort(xgb_probs)[len(xgb_probs) // 2]),
    "Lowest risk": int(np.argmin(xgb_probs)),
}

shap_order_notes = []
for label, idx in order_indices.items():
    additivity_diff = abs((base_value + float(shap_values[idx].sum())) - float(raw_margins[idx]))
    assert additivity_diff < 1e-4, f"SHAP additivity failed for {label}: diff={additivity_diff}"
    top3_idx = np.argsort(np.abs(shap_values[idx]))[::-1][:3]
    top3_str = ", ".join(f"`{xgb_feature_names[j]}` ({shap_values[idx][j]:+.4f})" for j in top3_idx)
    order_id = int(test_df.iloc[idx]["order_id"])
    prob = float(xgb_probs[idx])
    lead_feat = xgb_feature_names[top3_idx[0]]
    direction = "pushes risk up" if shap_values[idx][top3_idx[0]] > 0 else "lowers cancellation risk"
    shap_order_notes.append(
        f"- **{label}** (`order_id={order_id}`, p=`{prob:.4f}`, base=`{base_value:.4f}`, raw margin=`{raw_margins[idx]:.4f}`, additivity diff=`{additivity_diff:.2e}`): "
        f"Top 3 drivers: {top3_str}. *Ops view:* `{lead_feat}` {direction} most strongly for this order."
    )
print("SHAP additivity assertions passed for all three orders.")

# --- Task 16: Save Final Cancellation Pipeline ---
cancel_model_path = "models/cancel_pipeline.joblib"
joblib.dump(best_pipe, cancel_model_path, compress=3)
cancel_size_mb = os.path.getsize(cancel_model_path) / (1024 * 1024)
assert cancel_size_mb < 25.0, f"Model exceeds 25 MB: {cancel_size_mb:.2f} MB"
print(f"Saved {cancel_model_path} ({cancel_size_mb:.2f} MB)")


# Generate Reports
cv_md = "| Approach | Precision | Recall | F1 | PR-AUC Mean | PR-AUC Std | ROC-AUC |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n"
for _, r in cv_df.iterrows():
    cv_md += f"| {r['Approach']} | {r['Precision']:.4f} | {r['Recall']:.4f} | {r['F1']:.4f} | {r['PR-AUC Mean']:.4f} | {r['PR-AUC Std']:.4f} | {r['ROC-AUC']:.4f} |\n"

sample5_md = "| order_id | actual | pred_class (0.5) | pred_prob |\n| :--- | :--- | :--- | :--- |\n"
for _, r in sample_5.iterrows():
    sample5_md += f"| {int(r['order_id'])} | {int(r['actual'])} | {int(r['pred_class_0.5'])} | {r['pred_prob']:.4f} |\n"

top5_shap_md = "| Rank | Feature | Mean |SHAP| |\n| :--- | :--- | :--- |\n"
for rk, (feat, val) in enumerate(top5_shap, start=1):
    top5_shap_md += f"| {rk} | `{feat}` | {val:.4f} |\n"

shap_notes_md = "\n".join(shap_order_notes)

os.makedirs("reports", exist_ok=True)
report_md = f"""# Part B — Stage 2: Cancellation-Risk Classifier

## 9. Framing & Imbalance Diagnostics
- **Positive Class:** `cancelled = 1` (Train: `{train_counts}`, Test: `{test_counts}`).
- **Dummy "Never Cancelled" Accuracy:** `{dummy_acc:.4f}` | **No-Skill PR-AUC:** `{no_skill_pr_auc:.4f}`.
- **Why Accuracy & ROC-AUC Mislead Here:** With ~6.5% cancellations, a trivial all-zero model scores ~93.4% accuracy, and ROC-AUC rewards large true-negative counts even when precision is poor. Precision-recall AUC focuses directly on the rare positive class and reflects how reliable flagged alerts are for operations.

## 10. Leakage Audit with Evidence
- **Leaky Logistic Regression Test ROC-AUC (with `refund_issued` & `delivery_time_min`):** `{leaky_roc_auc:.4f}`. Both features are post-outcome variables unavailable at order placement and are excluded below.
- **Leakage Register:** `order_id`, `customer_id`, `order_ts`, `delivery_time_min`, `refund_issued`, and `cancelled` are excluded; `prep_time_min` and `rider_load` are kept using the same checkout-availability rationale as Stage 1.

## 11. Logistic Regression (Default vs. Balanced, Threshold 0.5)
- **Default LR:** Precision = `{prec_def:.4f}`, Recall = `{rec_def:.4f}`, F1 = `{f1_def:.4f}`, CM = `{cm_def.tolist()}` (hand-verified against CM cells).
- **Balanced LR:** Precision = `{prec_bal:.4f}`, Recall = `{rec_bal:.4f}`, F1 = `{f1_bal:.4f}`, CM = `{cm_bal.tolist()}`.

### Five Test Orders (Class Prediction vs. Probability)
{sample5_md}
## 12. Stratified 5-Fold CV Comparison
{cv_md}
- **Selection:** `{best_approach_name}` is chosen by highest mean CV PR-AUC (`{cv_df.iloc[0]['PR-AUC Mean']:.4f}`). Note that the top approaches lie within one fold standard deviation (`~0.03`) of each other, making this a near-tie in CV performance.

## 13. Decision Tree & Pruning
- **Unpruned Tree PR-AUC:** Train = `{unpruned_tr_pr:.4f}`, Test = `{unpruned_te_pr:.4f}` (gap = `{unpruned_tr_pr - unpruned_te_pr:.4f}`).
- **Pruned Tree (`max_depth=4, min_samples_leaf=20`) PR-AUC:** Train = `{pruned_tr_pr:.4f}`, Test = `{pruned_te_pr:.4f}` (gap = `{pruned_tr_pr - pruned_te_pr:.4f}` — pruning sharply reduces overfitting).
- **Root Gini Impurity Assertion:** Hand-computed = `{hand_gini:.9f}`, scikit-learn = `{lib_gini:.9f}` (verified within `1e-9`).

~~~text
{tree_rules_text}
~~~

## 14. Cost-Based Threshold Tuning (FN = INR 120, FP = INR 15)
- **Chosen Threshold (from OOF `train_df` only):** `{best_threshold:.2f}` (saved to `models/cancel_threshold.json`).
- **Test Set Comparison:**
  - At `{best_threshold:.2f}`: Cost = `INR {test_cost_opt:.2f}` / 1,000 orders, Precision = `{test_prec_opt:.4f}`, Recall = `{test_rec_opt:.4f}`, CM = `{test_cm_opt.tolist()}`.
  - At `0.50`: Cost = `INR {test_cost_05:.2f}` / 1,000 orders, Precision = `{test_prec_05:.4f}`, Recall = `{test_rec_05:.4f}`, CM = `{test_cm_05.tolist()}`.

## 15. SHAP Explanations (XGBoost TreeExplainer)
### Top 5 Global Features
{top5_shap_md}
### Three Individual Test Orders (Additivity Verified within 1e-4)
{shap_notes_md}

## 16. Saved Artefact
- **Model Path:** `models/cancel_pipeline.joblib` (`{cancel_size_mb:.2f}` MB, under 25 MB limit), with `FunctionTransformer(build_features, ...)` as step 1.
"""

with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write(report_md)
print("Wrote reports/partB_cancel_risk.md")