# Input ablation by group (exp18)

MLP network 53-14-1 (standard protocol) and 52-14-1 (Xin protocol), sigmoid, level target,
500 epochs, rate 0.10, momentum 0.90, batch 16. Each row is the network trained again, from scratch,
**without** one group of inputs, with the same 14 hidden neurons and the same seeds as the base.
Walk-forward validation 10 folds × 10 runs; paired comparison (same fold and run, n = 100).

**Δ = metric without the group − metric of the base. Positive Δ = the network gets worse without the group = the group is useful.**
95% CI of the ΔRMSE by the normal approximation; two-sided p of the paired test; Holm p = corrected by
Holm-Bonferroni for the comparisons of the protocol. Classification (fixed before the results):
important = Δ > 0.5 and Holm p < 0.05; harmful = Δ < −0.5 and Holm p < 0.05; dispensable = tie.
Final test: mean prediction of the 10 final models, for the record only (the decision is by the validation).

## Standard protocol (walk-forward up to 13/09/2012; final test 13/09 to 31/12/2012)

Base: exp06_B_h14 — validation RMSE 38.37 ± 7.24, MAE 26.08; final test RMSE 39.28, MAE 26.07.

| Group removed | Cols. | Val. RMSE | ΔRMSE | 95% CI | Δ% | p | Holm p | ΔMAE | Folds worse | Final test RMSE (Δ) | Final test MAE (Δ) | Class |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| All past demand (5 lags) | 5 | 63.69 ± 17.36 | **+25.33** | [+22.51; +28.14] | +66.0% | < 0.001 | < 0.001 | +18.98 | 10/10 | 67.44 (+28.16) | 46.29 (+20.22) | important |
| Recent demand (t−1, t−2, t−3 h) | 3 | 61.38 ± 16.05 | **+23.01** | [+20.58; +25.44] | +60.0% | < 0.001 | < 0.001 | +16.81 | 10/10 | 62.64 (+23.37) | 43.87 (+17.80) | important |
| Hour of day | 24 | 49.22 ± 8.40 | **+10.85** | [+10.18; +11.52] | +28.3% | < 0.001 | < 0.001 | +7.97 | 10/10 | 50.59 (+11.31) | 34.43 (+8.36) | important |
| Year (2012) | 1 | 41.30 ± 8.86 | **+2.94** | [+2.18; +3.70] | +7.7% | < 0.001 | < 0.001 | +1.72 | 7/10 | 42.63 (+3.35) | 27.87 (+1.80) | important |
| Weather situation (weathersit) | 4 | 41.03 ± 10.03 | **+2.66** | [+1.29; +4.03] | +6.9% | < 0.001 | < 0.001 | +1.93 | 10/10 | 40.88 (+1.60) | 26.79 (+0.72) | important |
| Day of week | 7 | 40.49 ± 9.07 | **+2.12** | [+1.19; +3.06] | +5.5% | < 0.001 | < 0.001 | +1.80 | 10/10 | 40.57 (+1.29) | 27.40 (+1.33) | important |
| Lagged demand (t−24 h, t−168 h) | 2 | 40.12 ± 8.50 | **+1.75** | [+0.62; +2.88] | +4.6% | 0.002 | 0.007 | +1.61 | 9/10 | 40.41 (+1.14) | 26.57 (+0.50) | important |
| Day type (holiday, working day) | 2 | 39.49 ± 8.65 | **+1.12** | [+0.24; +2.00] | +2.9% | 0.012 | 0.024 | +0.86 | 10/10 | 40.67 (+1.39) | 26.82 (+0.76) | important |
| Weather (temp, atemp, hum, wind) | 4 | 38.15 ± 8.00 | **−0.22** | [−1.13; +0.69] | −0.6% | 0.640 | 0.640 | −0.38 | 5/10 | 40.53 (+1.26) | 26.51 (+0.44) | dispensable |
| Annual seasonality (month, season) | 6 | 36.46 ± 7.23 | **−1.91** | [−2.72; −1.09] | −5.0% | < 0.001 | < 0.001 | −1.75 | 3/10 | 39.27 (−0.01) | 25.56 (−0.51) | harmful |

## Xin protocol (training up to Oct/2011; final test = the whole of 2012)

Base: exp10_B_xin — validation RMSE 36.56 ± 6.48, MAE 25.24; final test RMSE 71.17, MAE 43.79.

| Group removed | Cols. | Val. RMSE | ΔRMSE | 95% CI | Δ% | p | Holm p | ΔMAE | Folds worse | Final test RMSE (Δ) | Final test MAE (Δ) | Class |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| All past demand (5 lags) | 5 | 55.63 ± 19.09 | **+19.07** | [+15.94; +22.21] | +52.2% | < 0.001 | < 0.001 | +14.22 | 10/10 | 126.54 (+55.37) | 91.61 (+47.82) | important |
| Recent demand (t−1, t−2, t−3 h) | 3 | 56.20 ± 18.66 | **+19.64** | [+16.68; +22.61] | +53.7% | < 0.001 | < 0.001 | +14.17 | 10/10 | 119.61 (+48.44) | 85.23 (+41.44) | important |
| Hour of day | 24 | 46.96 ± 7.24 | **+10.40** | [+9.20; +11.61] | +28.5% | < 0.001 | < 0.001 | +6.89 | 10/10 | 71.90 (+0.73) | 45.01 (+1.22) | important |
| Weather situation (weathersit) | 4 | 39.19 ± 8.95 | **+2.63** | [+1.53; +3.73] | +7.2% | < 0.001 | < 0.001 | +1.86 | 8/10 | 72.24 (+1.07) | 44.70 (+0.91) | important |
| Day of week | 7 | 37.39 ± 6.07 | **+0.83** | [−0.04; +1.70] | +2.3% | 0.061 | 0.184 | +0.76 | 8/10 | 71.27 (+0.10) | 43.89 (+0.10) | dispensable |
| Lagged demand (t−24 h, t−168 h) | 2 | 37.02 ± 5.79 | **+0.46** | [−0.48; +1.41] | +1.3% | 0.337 | 0.337 | +0.36 | 6/10 | 75.29 (+4.12) | 48.22 (+4.43) | dispensable |
| Day type (holiday, working day) | 2 | 37.16 ± 5.44 | **+0.60** | [−0.19; +1.39] | +1.6% | 0.138 | 0.277 | +0.38 | 9/10 | 71.63 (+0.46) | 43.69 (−0.10) | dispensable |
| Weather (temp, atemp, hum, wind) | 4 | 35.61 ± 5.68 | **−0.95** | [−1.63; −0.27] | −2.6% | 0.006 | 0.025 | −0.97 | 3/10 | 64.87 (−6.30) | 38.90 (−4.89) | harmful |
| Annual seasonality (month, season) | 6 | 34.55 ± 4.68 | **−2.01** | [−2.95; −1.07] | −5.5% | < 0.001 | < 0.001 | −1.70 | 3/10 | 66.12 (−5.05) | 39.98 (−3.81) | harmful |

## Validation ΔRMSE by fold (without the group − base; positive = worse)

**Standard protocol**

| Group | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| All past demand (5 lags) | +62.4 | +20.0 | +18.0 | +30.0 | +16.2 | +27.3 | +22.1 | +18.4 | +25.0 | +13.9 |
| Recent demand (t−1, t−2, t−3 h) | +49.8 | +15.9 | +15.9 | +21.5 | +15.6 | +27.5 | +22.0 | +21.0 | +27.6 | +13.3 |
| Hour of day | +9.9 | +8.0 | +8.3 | +10.7 | +10.1 | +11.5 | +12.9 | +15.0 | +11.5 | +10.7 |
| Year (2012) | −0.2 | −0.2 | −0.3 | +6.9 | +3.0 | +7.8 | +1.8 | +2.1 | +5.1 | +3.4 |
| Weather situation (weathersit) | +13.3 | +1.5 | +0.6 | +1.6 | +1.7 | +2.4 | +2.1 | +1.2 | +0.1 | +2.2 |
| Day of week | +10.7 | +0.1 | +1.1 | +0.8 | +1.9 | +2.0 | +0.6 | +1.3 | +0.9 | +1.8 |
| Lagged demand (t−24 h, t−168 h) | +9.5 | +0.0 | +1.7 | +2.5 | +0.5 | +2.2 | +1.4 | −1.1 | +0.4 | +0.4 |
| Day type (holiday, working day) | +2.1 | +0.1 | +0.6 | +0.5 | +2.0 | +1.2 | +1.0 | +0.3 | +2.0 | +1.3 |
| Weather (temp, atemp, hum, wind) | +0.7 | −1.7 | −0.9 | +0.2 | +0.4 | +0.2 | −0.7 | −1.2 | −0.6 | +1.4 |
| Annual seasonality (month, season) | −9.7 | −2.3 | +0.8 | −4.9 | +1.3 | −0.9 | −0.7 | −1.2 | −1.7 | +0.3 |

**Xin protocol**

| Group | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 | F10 |
|---|---|---|---|---|---|---|---|---|---|---|
| All past demand (5 lags) | +18.1 | +12.9 | +47.2 | +11.3 | +17.7 | +4.1 | +14.6 | +38.2 | +18.2 | +8.4 |
| Recent demand (t−1, t−2, t−3 h) | +22.5 | +15.8 | +39.1 | +16.9 | +10.8 | +2.9 | +15.9 | +46.7 | +16.9 | +9.0 |
| Hour of day | +5.3 | +10.5 | +4.8 | +11.3 | +9.3 | +5.6 | +15.5 | +15.4 | +13.0 | +13.2 |
| Weather situation (weathersit) | −0.4 | +1.1 | +6.4 | −0.3 | +1.3 | +0.7 | +1.4 | +11.8 | +3.4 | +0.9 |
| Day of week | +0.2 | +0.0 | +1.9 | −0.1 | +3.0 | +1.1 | −0.9 | +1.2 | +1.5 | +0.5 |
| Lagged demand (t−24 h, t−168 h) | +0.6 | +3.0 | −1.8 | −1.3 | +4.3 | +0.1 | −1.0 | +1.2 | −0.4 | +0.0 |
| Day type (holiday, working day) | +0.7 | +0.6 | −2.5 | +0.7 | +2.4 | +0.1 | +1.1 | +1.0 | +1.7 | +0.1 |
| Weather (temp, atemp, hum, wind) | −0.6 | −2.3 | −2.7 | −0.7 | +1.4 | +0.1 | −0.7 | −3.0 | +0.3 | −1.3 |
| Annual seasonality (month, season) | +0.9 | −0.5 | −10.0 | −1.1 | +1.0 | −0.6 | −0.7 | −7.3 | +0.5 | −2.4 |

