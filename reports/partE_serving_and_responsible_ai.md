# Part E: Serving, Monitoring, Drift & Responsible AI

## 1. Drift Detection (Task 5)

### (a) Reference (train.csv) vs Unshifted Test (test.csv)
| Feature | Model Status | Bins | KS Stat | KS p-value | PSI | Drift Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 | — | — | 0.0007 | no drift |

### (b) Reference (train.csv) vs Shifted Test (distance_km + 4, heavy_rain = 25%)
| Feature | Model Status | Bins | KS Stat | KS p-value | PSI | Drift Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 | — | — | 0.2326 | significant drift |

### Retraining Rule
If any model feature remains in the `monitor` band (`0.1 <= PSI <= 0.2`) for two consecutive weekly checks, we investigate upstream data/seasonality changes and schedule a shadow retrain on the latest sliding window. If any critical model feature crosses `PSI > 0.2` (`significant drift`) with a significant KS shift (`p < 0.01`)—or if live ETA RMSE / cancellation PR-AUC degrades past the release gate—we trigger an immediate retrain and pass all three `mlops/pipeline_gates.py` checks before promoting the new model.

## 2. Fairness Audit Across Cities (Task 6i)

| City | N | Selection Rate | TPR | FPR | Precision | Selection Ratio | Flagged (< 0.80) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Bengaluru | 518 | 0.1390 | 0.4848 | 0.1155 | 0.2222 | 0.7523 | YES |
| Delhi | 450 | 0.1222 | 0.4800 | 0.1012 | 0.2182 | 0.6615 | YES |
| Hyderabad | 426 | 0.1362 | 0.6552 | 0.0982 | 0.3276 | 0.7369 | YES |
| Mumbai | 525 | 0.1848 | 0.6207 | 0.1593 | 0.1856 | 1.0000 | NO |
| Pune | 473 | 0.1290 | 0.4878 | 0.0949 | 0.3279 | 0.6980 | YES |

- **Demographic Parity Difference:** `0.0625`
- **Equal-Opportunity Difference (TPR gap):** `0.1752`
- **Minimum Selection Ratio:** `0.6615` (4/5ths threshold = `0.8000`)
- **Mitigation & Trade-off:** If any city falls below the `0.80` selection-ratio threshold, apply city-specific post-processing thresholds (or reweight training loss by city) to equalise recall/selection rate, trading off a small increase in false-positive intervention cost (`INR 15/order`) in lower-risk cities for equitable cancellation coverage.

## 3. Privacy & Data Classification (Task 6ii)

| File | Column / Key | Classification | Handling & Retention Rule |
| --- | --- | --- | --- |
| orders.csv | order_id | Quasi-Identifier | Pseudonymise (hashed ID) in analytics; omit from API prediction logs |
| orders.csv | customer_id | Direct / Pseudonymous Identifier | Never log in predictions.jsonl; hash before any cross-team export |
| orders.csv | restaurant_id | Operational Identifier | Non-personal merchant ID; retained for frequency encoding |
| orders.csv | order_ts | Quasi-Identifier | Coarsen to hour/day-of-week for serving; drop raw timestamp in logs |
| orders.csv | city | Quasi-Identifier | Coarse geography; retained for fairness auditing only |
| orders.csv | items | Operational / Non-PII | Model feature; safe to retain |
| orders.csv | order_value_inr | Financial / Behavioural | Model feature; do not log raw basket value in prediction logs |
| orders.csv | distance_km | Quasi-Identifier (Location Proxy) | Model feature; avoid combining with exact timestamp outside secure store |
| orders.csv | prep_time_min | Operational / Non-PII | Model feature; safe to retain |
| orders.csv | rider_load | Operational / Non-PII | Model feature; safe to retain |
| orders.csv | weather | Environmental / Non-PII | Model feature; safe to retain |
| orders.csv | payment_mode | Behavioural / Financial | Model feature; no card/UPI handle stored |
| orders.csv | promo_used | Behavioural / Non-PII | Model feature; safe to retain |
| orders.csv | delivery_time_min | Operational Outcome | Training/eval target only; excluded from serving inputs |
| orders.csv | cancelled | Operational Outcome | Training/eval target only; excluded from serving inputs |
| orders.csv | refund_issued | Financial Outcome | Excluded from features (leakage); restricted to finance/audit |
| restaurants.csv | restaurant_id | Operational Identifier | Non-personal merchant ID; retained for frequency encoding |
| restaurants.csv | cuisine | Operational / Non-PII | Public restaurant metadata |
| restaurants.csv | rating | Behavioural | Used only for collaborative filtering; aggregate before sharing |
| restaurants.csv | avg_prep_min | Operational / Non-PII | Review before external export |
| restaurants.csv | price_tier | Operational / Non-PII | Public restaurant metadata |
| customers.csv | customer_id | Direct / Pseudonymous Identifier | Never log in predictions.jsonl; hash before any cross-team export |
| customers.csv | city | Quasi-Identifier | Coarse geography; retained for fairness auditing only |
| customers.csv | monthly_orders | Operational / Non-PII | Review before external export |
| customers.csv | avg_order_value_inr | Operational / Non-PII | Review before external export |
| customers.csv | promo_share | Operational / Non-PII | Review before external export |
| customers.csv | late_night_share | Operational / Non-PII | Review before external export |
| interactions.csv | user_id | Operational / Non-PII | Review before external export |
| interactions.csv | restaurant_id | Operational Identifier | Non-personal merchant ID; retained for frequency encoding |
| interactions.csv | rating | Behavioural | Used only for collaborative filtering; aggregate before sharing |
| tickets.csv | ticket_id | Operational Identifier | Support ticket key; omit from public reports |
| tickets.csv | text | Free-Text (Potential PII) | Run output_guard PII masking before display; never log raw text |
| tickets.csv | category | Behavioural | Support triage label; aggregate for reporting |
| anomaly_truth.csv | order_id | Quasi-Identifier | Pseudonymise (hashed ID) in analytics; omit from API prediction logs |
| help_center.json | doc_id | Public Knowledge ID | Help-center policy ID; non-sensitive |
| help_center.json | text | Free-Text (Potential PII) | Run output_guard PII masking before display; never log raw text |
| golden_set.json | question | Evaluation Query | Golden/OOS test prompt; non-sensitive |
| golden_set.json | expected_doc_id | Evaluation Label | Golden test ground truth; non-sensitive |

- **Logging Pseudonymisation Decision:** `logs/predictions.jsonl` records only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`, omitting `customer_id`, `order_id`, and raw request payloads so operational telemetry cannot be linked back to an individual.
- **Pseudonymisation vs. Anonymisation:** Pseudonymisation replaces direct identifiers with reversible or linkable keys (such as hashed customer IDs) so records remain linkable under controlled access, whereas anonymisation irreversibly strips or generalises identifying attributes so re-identification is no longer reasonably possible.

## 4. Human Oversight Policy (Task 6iv)

| Risk Band | Test Orders | Volume / 1,000 Orders | Actual Cancel Rate | Policy Action | Expected Cost / 1,000 Orders (INR) |
| --- | ---: | ---: | ---: | --- | ---: |
| Low Risk (p < 0.12) | 2049 | 856.6 | 3.51% | Auto-dispatch; no intervention | 3612.04 |
| Medium Risk (0.12 <= p < 0.30) | 267 | 111.6 | 17.60% | Automated prep-time check & proactive customer ETA update | 1379.60 |
| High Risk (p >= 0.30) | 76 | 31.8 | 50.00% | Human ops / support review + restaurant confirmation call | 238.29 |