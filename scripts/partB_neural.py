import json
import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import make_eta_preprocessor_pipeline

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# 1. Load Part A split & Stage 2 preprocessing design
train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")
y_test = test_df["cancelled"].astype(int).to_numpy()

# Task 19: Stratified 80/20 validation split from train_df
nn_tr, nn_val = train_test_split(
    train_df, test_size=0.2, stratify=train_df["cancelled"], random_state=SEED
)
y_tr = nn_tr["cancelled"].astype(np.float32).to_numpy()
y_val = nn_val["cancelled"].astype(np.float32).to_numpy()

freq_counts = nn_tr["restaurant_id"].value_counts().to_dict()
prep = make_eta_preprocessor_pipeline(freq_counts, drop_first=True)

X_tr = prep.fit_transform(nn_tr)
X_val = prep.transform(nn_val)
X_test = prep.transform(test_df)
for name_arr in ("X_tr", "X_val", "X_test"):
    arr = locals()[name_arr]
    if hasattr(arr, "toarray"):
        arr = arr.toarray()
    locals()[name_arr] = arr.astype(np.float32)

d_in = X_tr.shape[1]

# --- Task 17: Model Definition & Parameter Count Assertion ---
class CancelMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.out = nn.Linear(32, 1)

        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.relu2(self.bn2(self.fc2(x)))
        return self.out(x)


model = CancelMLP(d_in)
formula_params = (d_in * 64 + 64) + (64 * 32 + 32) + (32 * 1 + 1) + (2 * 64 + 2 * 32)
torch_params = sum(p.numel() for p in model.parameters())
assert formula_params == torch_params, f"Param mismatch: {formula_params} vs {torch_params}"
print(f"Parameter count verified: formula={formula_params}, torch={torch_params}")

# --- Task 18: Weighted BCEWithLogitsLoss & Adam ---
pos_weight_val = float((y_tr == 0).sum() / (y_tr == 1).sum())
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3
)

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
    batch_size=256,
    shuffle=True,
)
X_val_t = torch.from_numpy(X_val)
y_val_t = torch.from_numpy(y_val)
X_test_t = torch.from_numpy(X_test)

# --- Tasks 19 & 20: Training Loop, Early Stopping, Checkpoint Reload ---
os.makedirs("models", exist_ok=True)
ckpt_path = "models/cancel_mlp.pt"
best_val_pr = -1.0
best_val_logits = None
best_epoch = 0
patience = 8
no_improve = 0
epoch_rows = []

for epoch in range(1, 61):
    model.train()
    running_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()                      # 1. zero gradients
        logits = model(xb).squeeze(1)              # 2. forward pass
        loss = criterion(logits, yb)               # 3. loss
        loss.backward()                            # 4. backward pass
        optimizer.step()                           # 5. optimiser step
        running_loss += float(loss.item()) * len(xb)

    train_loss = running_loss / len(X_tr)

    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t).squeeze(1)
        val_loss = float(criterion(val_logits, y_val_t).item())
        val_probs = torch.sigmoid(val_logits).numpy()

    val_pr_auc = float(average_precision_score(y_val, val_probs))
    current_lr = float(optimizer.param_groups[0]["lr"])
    epoch_rows.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_pr_auc": val_pr_auc,
        "lr": current_lr,
    })

    if val_pr_auc > best_val_pr:
        best_val_pr = val_pr_auc
        best_val_logits = val_logits.clone()
        best_epoch = epoch
        no_improve = 0
        torch.save(model.state_dict(), ckpt_path)
    else:
        no_improve += 1

    scheduler.step(val_pr_auc)
    if no_improve >= patience:
        print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}, best val PR-AUC: {best_val_pr:.4f})")
        break

# Reload checkpoint and assert logits match within 1e-6
reloaded_model = CancelMLP(d_in)
reloaded_model.load_state_dict(torch.load(ckpt_path, weights_only=True))
reloaded_model.eval()
with torch.no_grad():
    reloaded_val_logits = reloaded_model(X_val_t).squeeze(1)
    max_logit_diff = float(torch.max(torch.abs(reloaded_val_logits - best_val_logits)).item())
assert torch.allclose(reloaded_val_logits, best_val_logits, atol=1e-6), f"Logit diff: {max_logit_diff}"
print(f"Checkpoint reload assertion passed (max logit diff: {max_logit_diff:.2e})")

# --- Task 21: Cost-Tuned Threshold on Validation Set & Test Comparison ---
def cost_and_metrics(y_true, probs, thresh):
    preds = (probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cost_1k = ((120 * fn + 15 * fp) / len(y_true)) * 1000.0
    return {
        "pr_auc": float(average_precision_score(y_true, probs)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "cost_1k": float(cost_1k),
    }

val_probs_best = torch.sigmoid(reloaded_val_logits).numpy()
thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
val_costs = [cost_and_metrics(y_val, val_probs_best, t)["cost_1k"] for t in thresholds]
nn_thresh = float(thresholds[int(np.argmin(val_costs))])

with torch.no_grad():
    nn_test_probs = torch.sigmoid(reloaded_model(X_test_t).squeeze(1)).numpy()
nn_metrics = cost_and_metrics(y_test, nn_test_probs, nn_thresh)

# Stage 2 saved model comparison on the exact same test_df
stage2_pipe = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json", "r", encoding="utf-8") as f:
    stage2_thresh = float(json.load(f)["threshold"])
stage2_test_probs = stage2_pipe.predict_proba(test_df)[:, 1]
stage2_metrics = cost_and_metrics(y_test, stage2_test_probs, stage2_thresh)

print(f"\nTest Comparison -> Stage 2 ({stage2_thresh:.2f}): {stage2_metrics}")
print(f"Test Comparison -> Neural MLP ({nn_thresh:.2f}): {nn_metrics}")

# --- Write reports/partB_neural_challenger.md ---
epoch_md = "| Epoch | Train Loss | Val Loss | Val PR-AUC | Learning Rate |\n| :--- | :--- | :--- | :--- | :--- |\n"
for r in epoch_rows:
    epoch_md += f"| {r['epoch']} | {r['train_loss']:.4f} | {r['val_loss']:.4f} | {r['val_pr_auc']:.4f} | {r['lr']:.6g} |\n"

if nn_metrics["cost_1k"] < stage2_metrics["cost_1k"] and nn_metrics["pr_auc"] > stage2_metrics["pr_auc"]:
    rec_text = (
        f"Serve the **PyTorch MLP** (`models/cancel_mlp.pt`) if lower operating cost (`INR {nn_metrics['cost_1k']:.2f}` vs. "
        f"`INR {stage2_metrics['cost_1k']:.2f}` per 1,000 orders) and higher PR-AUC (`{nn_metrics['pr_auc']:.4f}` vs. `{stage2_metrics['pr_auc']:.4f}`) outweigh "
        f"the Stage 2 model's linear interpretability. Note that the Stage 2 Logistic Regression remains far simpler to audit and explain to operations."
    )
else:
    rec_text = (
        f"Serve the **Stage 2 Logistic Regression** (`models/cancel_pipeline.joblib`) rather than the PyTorch MLP. "
        f"On the same test set, Logistic Regression achieves `{stage2_metrics['pr_auc']:.4f}` PR-AUC and `INR {stage2_metrics['cost_1k']:.2f}` cost per 1,000 orders "
        f"(compared with `{nn_metrics['pr_auc']:.4f}` PR-AUC and `INR {nn_metrics['cost_1k']:.2f}` for the MLP), while offering direct coefficient interpretability, "
        f"zero extra PyTorch serving complexity, and faster CPU inference."
    )

os.makedirs("reports", exist_ok=True)
report_md = f"""# Part B — Stage 3: PyTorch Neural-Network Challenger

## 17. Architecture & Parameter Count
- **Architecture:** `Input({d_in}) -> Linear(64)+BN+ReLU -> Linear(32)+BN+ReLU -> Linear(1)` with He (`kaiming_normal_`) initialisation.
- **Parameter Count Verification:** Formula = `{formula_params}`, `sum(p.numel())` = `{torch_params}` (asserted equal).

## 18–20. Training Log (Early Stopping Patience = {patience}, Best Epoch = {best_epoch})
{epoch_md}
- **Checkpoint Reload Assertion:** Reloaded `models/cancel_mlp.pt` validation logits match within `1e-6` (max diff = `{max_logit_diff:.2e}`).

## 21. Test Set Comparison vs. Stage 2 Best Model
| Model | Threshold | PR-AUC | Recall | Precision | Cost (INR / 1,000 orders) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Stage 2 Best (`cancel_pipeline.joblib`) | {stage2_thresh:.2f} | {stage2_metrics['pr_auc']:.4f} | {stage2_metrics['recall']:.4f} | {stage2_metrics['precision']:.4f} | {stage2_metrics['cost_1k']:.2f} |
| Stage 3 PyTorch MLP (`cancel_mlp.pt`) | {nn_thresh:.2f} | {nn_metrics['pr_auc']:.4f} | {nn_metrics['recall']:.4f} | {nn_metrics['precision']:.4f} | {nn_metrics['cost_1k']:.2f} |

### Recommendation
{rec_text}
"""

with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write(report_md)
print("Wrote reports/partB_neural_challenger.md")