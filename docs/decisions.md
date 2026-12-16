# Architecture Decision Records (ADRs) & Risk Register

## ADR-001: Embed `build_features` Inside Saved Pipelines
- **Context:** Training and serving can drift if restaurant frequency counts or cyclical time features are computed differently at inference time.
- **Decision:** Wrap `build_features` in `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as step 0 of both `eta_pipeline.joblib` and `cancel_pipeline.joblib`.
- **Consequence:** Zero training-serving skew (`eta_diff = 0.00e+00`, `cancel_prob_diff <= 3.33e-16` in `tests/api_checks.py`), at the cost of retraining to refresh restaurant counts.

## ADR-002: Logistic Regression over PyTorch MLP for Cancellation Risk
- **Context:** Stage 2 Logistic Regression (`PR-AUC 0.3294`, `INR 5,229.93 / 1k`) outperformed the Stage 3 PyTorch MLP challenger (`PR-AUC 0.3062`, `INR 5,399.25 / 1k`).
- **Decision:** Serve Logistic Regression in production and retain `models/cancel_mlp.pt` as an offline challenger benchmark.
- **Consequence:** Lower serving latency, simpler dependency footprint, and direct coefficient interpretability.

## ADR-003: Cost-Tuned Threshold (`0.12`) & Deterministic Support Stub (`USE_LOCAL_LLM = False`)
- **Context:** Missed cancellations cost `INR 120` vs. `INR 15` for false alarms, while local CPU LLM inference (`Qwen2.5-0.5B`) added 10+ minute latency and JSON formatting failures.
- **Decision:** Deploy threshold `0.12` for cancellation flagging and set `USE_LOCAL_LLM = False` (verified policy-grounded stub + `0.25` similarity threshold + L1/L2 input & output guardrails).
- **Consequence:** Reduces expected cancellation cost by ~29% vs. `0.50` and keeps `/support/ask` deterministic, safe, and sub-second.

## Risk Register

| Risk | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- |
| Weather / distance covariate shift | Medium | High | Weekly `mlops/drift.py` KS + PSI checks; retrain if `PSI > 0.2` |
| City-level selection-rate disparity | Low | Medium | Per-city fairness audit in `partE_responsible_ai.md`; post-processing thresholds |
| PII leakage in logs or support answers | Low | High | Omit raw bodies/IDs from `logs/predictions.jsonl`; enforce `output_guard.py` |
| Prompt injection on `/support/ask` | Medium | Medium | L1 regex + L2 semantic similarity input guardrails + `0.25` OOS threshold |