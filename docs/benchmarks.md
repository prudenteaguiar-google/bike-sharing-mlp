# Benchmarks from the literature — Bike Sharing (UCI, hour.csv)

Survey carried out on 28/10/2026, to compare with the results of this work.

## Required citation of the dataset

The dataset Readme asks every publication to cite:

> Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge.
> *Progress in Artificial Intelligence*, 2(2–3), 113–127. https://doi.org/10.1007/s13748-013-0040-3

Dataset: Capital Bikeshare (Washington, D.C.), 2011–2012, 17,379 hourly records.
UCI Machine Learning Repository, DOI 10.24432/C5W894, license CC BY 4.0.
The article deals with event detection, not forecasting, and reports no MAE/RMSE.

## Caution when comparing

Only results with a **chronological split** are comparable. Random splits (shuffled k-fold)
give much lower errors because the model trains on hours adjacent to the test hours, and that is
not a real forecast. This work uses walk-forward validation and a final test held out at the end of
the series, that is, a chronological split.

## Results found (target: cnt, bicycles per hour)

| Source | Peer-reviewed? | Inputs | Split | Model | MAE | RMSE | R² |
|---|---|---|---|---|---|---|---|
| Xin (2026), *Findings* | yes | 24 h of past demand + covariates | train to Oct/2011, test 2012 | N-BEATS | 51.33 | 75.88 | — |
| same | | | | XGBoost | 51.79 | 89.13 | — |
| same | | | | Random Forest | 52.70 | 88.21 | — |
| same | | | | TFT | 55.90 | 90.87 | — |
| same | | | | Transformer | 64.69 | 95.14 | — |
| Joan-Riveros (GitHub) | no | calendar + weather | chronological, test Jul–Dec/2012 | Boosting | 43.11 | 69.99 | 0.899 |
| same | | | | mean by hour × day type (reference) | — | — | RMSLE 0.60 |
| Muminul-Hoque (GitHub) | no | calendar + weather | days 1–20 train, rest test | MLP (128, 64) | 34.48 | 56.78 | — |
| Sathishkumar & Cho (2020), cited in PeerJ CS (2025) | yes | — | — | CUBIST | 38.47 | 58.83 | 0.89 |
| RafiqBUTEX (GitHub) | no | — | days 21+ test | Gradient Boosting | 39.01 | 63.06 | 0.879 |
| GitHub (random cross-validation) | no | calendar + weather | random (optimistic) | MLP | 27.6 | 45.2 | 0.938 |
| MaggieShang (GitHub) | no | calendar + weather | random 20% | MLP (64, 32, 16), ReLU | 33.68 | ~52.5 | 0.910 |
| GitHub (count models) | no | calendar + weather | chronological | linear regression | 78.16 | 105.01 | — |
| same | | | | Poisson | 58.66 | 79.59 | — |
| ArnavPawar09 (GitHub) | no | series | rolling, 1 step | ARMA(2,1) | 72.91 | 111.67 | — |

## Reference ranges for this work

- Good models with a chronological split: **RMSE 65–95, MAE 42–65**.
- Linear regression: RMSE above 100.
- With a random split: RMSE around 45. **Not comparable.**
- There is little peer-reviewed literature with a classical MLP and walk-forward validation on this
  dataset. This is an argument in favor of the contribution of the work.

## Sources

- https://link.springer.com/article/10.1007/s13748-013-0040-3
- https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
- https://findingspress.org/article/157499-probabilistic-bike-sharing-demand-forecasting-under-changing-weather-and-seasonal-regimes-with-transformer-based-models
- https://peerj.com/articles/cs-3472/
- https://github.com/Joan-Riveros/bike-sharing-ml
- https://github.com/Muminul-Hoque/bikeshare-demand-forecasting
- https://github.com/MaggieShang/Bike-Sharing-Demand-Prediction
- https://github.com/jixuanliu21/bike-sharing-demand
- https://github.com/abhi-shake-ds/Let_Them_Cook
- https://github.com/ArnavPawar09/bike-sharing-demand-prediction
- https://github.com/RafiqBUTEX/Capital-Bikeshare-Demand-Forecasting
