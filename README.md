# Zomato Order Intelligence Platform

End-to-end machine learning, customer intelligence, RAG support assistant, and FastAPI serving platform for food-delivery operations (Parts A–E).

## Repository Layout

- `data/` — Synthetic generator (`generate_data.py`, seed `2026`), raw CSV/JSON datasets, and cleaned splits (`train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`).
- `src/` — Shared cleaning (`cleaning.py`) and feature engineering (`features.py`) modules used identically in training and serving.
- `scripts/` — Runnable stage scripts (`partA_clean_and_audit.py`, `partB_eta.py`, `partB_cancel.py`, `partB_neural.py`, `partC_intelligence.py`, `partD_build_index.py`, `partD_support.py`, `partE_responsible_ai.py`).
- `models/` — Saved pipelines and artifacts (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt`), all under 25 MB.
- `experiments/` — Model training log (`experiment_log.csv`, 14 runs).
- `prompts/` — Triage, RAG grounding, and LLM-as-judge prompt templates.
- `guardrails/` — Input safety/injection guard (`input_guard.py`) and output PII/link sanitizer (`output_guard.py`).
- `app/` — Support assistant (`support.py`) and FastAPI serving app (`main.py`).
- `mlops/` — Release gates (`pipeline_gates.py`), structured JSONL monitoring (`monitoring.py`), and KS/PSI drift detection (`drift.py`).
- `tests/` — API and training-serving parity checks (`api_checks.py`).
- `reports/` — Stage Markdown reports (`partA_data_audit.md` through `partE_serving_and_responsible_ai.md`).
- `docs/` — Model cards (`model_card_eta.md`, `model_card_cancel_risk.md`), ADRs and risk register (`decisions.md`), and `verification_log.md`.

## Data Dictionary (Core Tables)

- `orders.csv` (`train.csv` / `test.csv`): `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `city` (5 cities), `items` (>= 1), `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `weather` (`clear`, `rain`, `heavy_rain`), `payment_mode` (`upi`, `card`, `cod`, `wallet`), `promo_used` (0/1), `delivery_time_min` (ETA target), `cancelled` (0/1 target), `refund_issued` (post-order leakage, excluded), `is_value_outlier` (train-IQR flag).
- `restaurants.csv`: `restaurant_id`, `city`, `cuisine`, `avg_rating`, `price_tier`.
- `customers.csv`: `customer_id`, `city`, `signup_days`, `loyalty_tier`.
- `interactions.csv`: `customer_id`, `restaurant_id`, `rating`.
- `tickets.csv`: `ticket_id`, `category`, `text`.
- `anomaly_truth.csv`: `order_id`, `is_anomaly`.
- `help_center.json` / `golden_set.json`: Support policy documents (`doc_id`, `title`, `content`) and golden evaluation queries.

## Reproduction Commands & Expected Outputs

Run all commands from the repository root (`python -m <module>`):

1. `python -m scripts.partA_clean_and_audit` — Cleans 12,400 raw orders to 11,960 rows, produces stratified 80/20 splits, and passes all audit & NumPy parity assertions.
2. `python -m scripts.partB_eta` — Trains ETA models; achieves Test RMSE `4.9583 min` (66.38% reduction vs. `14.7496 min` baseline) and saves `models/eta_pipeline.joblib`.
3. `python -m scripts.partB_cancel` — Trains cancellation classifiers; saves Logistic Regression (`models/cancel_pipeline.joblib`) and cost-tuned threshold `0.12` (`INR 5,229.93 / 1k` vs. `7,324.41` at `0.50`).
4. `python -m scripts.partB_neural` — Trains 4,353-parameter PyTorch MLP challenger (`models/cancel_mlp.pt`, Test PR-AUC `0.3062` vs. Stage 2 `0.3294`).
5. `python -m scripts.partC_intelligence` — Runs K-Means (`K=3`, Dunn `0.3342`), PCA (3 components >= 95% variance), anomaly detection (`Z-score F1=1.0000`), and item-based CF (Test RMSE `1.0055`).
6. `python -m scripts.partD_build_index` — Indexes 18 help-center policies into local ChromaDB (`chroma_store/`).
7. `python -m scripts.partD_support` — Evaluates triage (`1.0000` accuracy), hybrid+rerank retrieval (`Hit@3=0.8750, MRR=0.8631`), `0.25` OOS threshold, guardrails, and judge (`4.50` mean accuracy).
8. `python -m tests.api_checks` — Verifies all FastAPI endpoints, 422 validation, guardrail refusals, and `< 1e-9` training-serving parity.
9. `python -m mlops.pipeline_gates` — Runs data-quality, model, and output release gates (`PASS`, exit code `0`).
10. `python -m mlops.monitoring` — Simulates 200 API requests, logs to `logs/predictions.jsonl`, and reports P50/P95/P99 latency.
11. `python -m mlops.drift` — Computes KS + PSI drift tables on unshifted and shifted test sets.
12. `python -m scripts.partE_responsible_ai` — Generates `reports/partE_serving_and_responsible_ai.md` with drift, fairness, privacy, and oversight tables.

## Key Design Choices

- **Shared Feature Pipeline:** `build_features` is embedded as step 0 of both saved joblib pipelines via `FunctionTransformer` with frozen training-set `freq_counts`, eliminating training-serving skew.
- **Model Selection:** Stage 2 Logistic Regression (`PR-AUC 0.3294`, `INR 5,229.93 / 1k`) was chosen over the PyTorch MLP (`PR-AUC 0.3062`) for stronger calibration, lower latency, and simpler serving.
- **Deterministic Support Assistant (`USE_LOCAL_LLM = False`):** Uses the policy-grounded deterministic stub with `0.25` dense similarity gating and L1/L2 guardrails for sub-second, 100%-valid JSON triage and grounded answers.

## Running the API

Local Uvicorn:

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Docker:

```powershell
docker build -t zomato-intelligence-api .
docker run -d --name zomato-api -p 8000:8000 zomato-intelligence-api
```