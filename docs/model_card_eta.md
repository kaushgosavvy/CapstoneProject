# Model Card: Delivery-Time (ETA) Regression (`eta_pipeline`)

- **Model Details:** Scikit-learn `Pipeline` (`FunctionTransformer(build_features)` with frozen training-set restaurant frequency counts + `ColumnTransformer` imputation/encoding + final regressor saved in `models/eta_pipeline.joblib`, version `1.0.0`).
- **Intended Use:** Predicts checkout-time delivery duration in minutes (`eta_minutes`) for Zomato orders across Bengaluru, Mumbai, Delhi, Hyderabad, and Pune.
- **Training & Evaluation Data:** Trained on `data/train.csv` (9,568 orders) and evaluated on `data/test.csv` (2,392 orders) from the synthetic 2026 dataset (`seed=2026`).
- **Performance Metrics:** Test RMSE `4.9583 min`, MAE `3.5897 min`, $R^2$ `0.8870` (66.38% RMSE reduction vs. the `14.7496 min` mean-baseline, beating the `<= 10.3247 min` target).
- **Limitations & Ethical Considerations:** Trained on synthetic data covering five cities and three weather regimes; extreme unmodeled disruptions (strikes, road closures) or unseen restaurants (`freq_count = 0`) will fall back to global priors and require drift monitoring (`mlops/drift.py`).