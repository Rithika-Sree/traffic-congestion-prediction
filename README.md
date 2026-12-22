# Predicting Traffic Congestion Using Machine Learning

Short-term traffic speed forecasting on the PEMS-BAY dataset, with congestion alerts when predicted speed falls below 40 mph. Course project for **ECE1513 (Introduction to Machine Learning)**, University of Toronto, Fall 2026.

## Overview

We forecast the speed at highway sensors **15, 30 and 60 minutes ahead** and flag congestion whenever the predicted speed is below **40 mph**. We build a progression of models on a shared set of engineered features and compare them against a naive baseline:

| Role | Model |
| --- | --- |
| Baseline | Persistence (predict the current speed) |
| Primary solution | Linear regression |
| Alternative 1 | XGBoost (tuned for three hyperparameters) |
| Alternative 2 | LSTM (PyTorch) |

**Key finding:** tuned XGBoost performs best at every horizon, with test RMSE of **3.21, 4.13 and 4.80 mph** at 15, 30 and 60 minutes. That is 14–32% lower than persistence and 16–18% lower than linear regression. The LSTM is a close second but needs more training effort.

## Dataset

[PEMS-BAY](https://zenodo.org/records/5724362?preview_file=PEMS-BAY.csv): speeds (mph) from 325 loop-detector sensors in the San Francisco Bay Area, recorded every 5 minutes from 1 January to 30 June 2017 [1]. Missing readings are encoded as zeros. We model **20 sensors** chosen at random from those with under 5% missing data in the training period.

The notebook loads `PEMS-BAY.csv` from the URL in its first data-loading cell. To run offline, download the given PEMS-BAY.csv file and replace that URL with a local path.

## Method

**Preprocessing**
1. Zero readings are converted to missing values and excluded from targets and metrics.
2. Missing inputs are forward-filled for up to 12 steps (one hour) using only past values. Remaining gaps are filled with the sensor's training-period mean.
3. The split is chronological: 70% train, 10% validation, 20% test, so no future information leaks into training.

**Features (21 per sample)**

| Group | Features | Purpose |
| --- | --- | --- |
| Recent history | `lag_0`–`lag_11` | Last 12 speeds; current level and trend |
| Last-hour summary | `roll_std_1h`, `roll_min_1h` | Variability and lowest speed; detect recent slowdowns |
| Daily pattern | `same_time_yesterday` | Speed at the target time yesterday; commutes repeat |
| Time of day | `hod_sin`, `hod_cos` | Circular time of day |
| Day of week | `dow_sin`, `dow_cos`, `is_weekend` | Circular day of week and weekend flag |
| Sensor identity | `sensor_mean` | Separates fast roads from slow ones |

**Models**
- **Persistence:** predicts that the speed at the target time equals the current speed.
- **Linear regression:** one ordinary least-squares model per horizon.
- **XGBoost:** one model per horizon. Grid search over `max_depth` ∈ {3, 5}, `learning_rate` ∈ {0.03, 0.1} and `min_child_weight` ∈ {1, 5}, selected by validation RMSE, with early stopping (50 rounds). Fixed settings: `subsample = 0.8`, `colsample_bytree = 0.8`, `reg_lambda = 5`.
- **LSTM:** reads the 12 most recent speeds as a sequence (hidden size 64), combines the final state with 7 static features, and passes it through a 32-unit ReLU layer to a single output. Adam, learning rate 2e-3, batch size 1024, at most 30 epochs with early stopping.

## Results

Test-set performance (best value per horizon and metric in bold; lower is better for MAE, RMSE and MAPE, higher for precision, recall and F1):

| Horizon | Model | MAE (mph) | RMSE (mph) | MAPE (%) | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 15 min | Persistence | 1.834 | 3.744 | 3.631 | 0.859 | **0.860** | 0.859 |
| | Linear regression | 1.948 | 3.873 | 4.054 | 0.863 | 0.803 | 0.832 |
| | XGBoost | **1.643** | **3.209** | **3.330** | **0.909** | 0.847 | **0.877** |
| | LSTM | 1.671 | 3.270 | 3.399 | 0.904 | 0.844 | 0.873 |
| 30 min | Persistence | 2.431 | 5.197 | 5.013 | 0.771 | **0.773** | 0.772 |
| | Linear regression | 2.452 | 4.908 | 5.332 | 0.813 | 0.698 | 0.751 |
| | XGBoost | **2.064** | **4.129** | **4.367** | **0.878** | 0.755 | **0.812** |
| | LSTM | 2.144 | 4.275 | 4.545 | 0.861 | 0.749 | 0.801 |
| 60 min | Persistence | 3.257 | 7.007 | 6.946 | 0.641 | 0.644 | 0.642 |
| | Linear regression | 3.018 | 5.880 | 6.784 | 0.793 | 0.518 | 0.626 |
| | XGBoost | **2.436** | **4.797** | **5.268** | **0.864** | **0.678** | **0.760** |
| | LSTM | 2.628 | 5.020 | 5.704 | 0.857 | 0.647 | 0.737 |

Congestion accounts for only 5.7% of test samples, so accuracy is misleading and we report precision, recall and F1.

### Takeaways
- Errors grow with the forecast horizon for every model, but persistence degrades fastest.
- Linear regression is only a weak improvement over persistence, and its congestion recall is low at 60 minutes.
- XGBoost misses about one third of congested samples at 60 minutes (recall 0.678), which is the main limitation.

## Repository structure

```
.
├── ece1513_proj.py        # full pipeline: EDA, features, models, evaluation
├── PEMS_BAY.csv           # dataset used
└── README.md
```
## Limitations and future work

- Results come from a single run on 20 sensors, without confidence intervals, so the small gaps at 15 minutes may not be significant.
- No spatial information from neighbouring sensors is used, although congestion propagates along the road network.
- Future work: add neighbouring-sensor features, cover more sensors, run multiple random seeds, and tune the 40 mph decision threshold.

## References

1. “INRIX 2025 global traffic scorecard,” INRIX, Inc., Tech. Rep., 2025,available: https://inrix.com/scorecard/.
2. Y. Li, R. Yu, C. Shahabi, and Y. Liu, “Diffusion convolutional recurrent neural network: Data-driven traffic forecasting,” in Proc. 6th International Conference on Learning Representations (ICLR), 2018.
3. B. M. Williams and L. A. Hoel, “Modeling and forecasting vehicular traffic flow as a seasonal ARIMA process: Theoretical basis and empirical results,” Journal of Transportation Engineering, vol. 129, no. 6, pp. 664 672, 2003.
4. T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proc. 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD). ACM, 2016, pp. 785–794.
5. S. Hochreiter and J. Schmidhuber, “Long short-term memory,” Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.

## Acknowledgements

Course project for ECE1513, University of Toronto.
