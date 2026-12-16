python -m mlops.drift
### (a) Drift Check: train.csv vs test.csv (Unshifted)

| Feature | Model Status | Bins | KS Stat | KS p-value | PSI | Drift Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 | — | — | 0.0007 | no drift |

### (b) Drift Check: train.csv vs Shifted test.csv (distance_km + 4, heavy_rain = 25%)

| Feature | Model Status | Bins | KS Stat | KS p-value | PSI | Drift Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 | — | — | 0.2326 | significant drift |

Retraining Rule:
If any model feature remains in the monitor band (0.1 <= PSI <= 0.2) for two consecutive weekly checks, we investigate upstream data/seasonality changes and schedule a shadow retrain on the latest sliding window. If any critical model feature crosses PSI > 0.2 (significant drift) with a significant KS shift (p < 0.01)—or if live ETA RMSE / cancellation PR-AUC degrades past the release gate—we trigger an immediate retrain and pass all three mlops/pipeline_gates.py checks before promoting the new model.