# A Small MLP for Hourly Bike-Sharing Demand

Code, data and decision log for the Washington, DC study in the article *Input Design versus Model
Complexity in Hourly Bike-Sharing Forecasting: Evidence from Washington and Seoul* (Prudente Aguiar and
Bruno Clemente Guingo), which grew out of the final assignment of the Machine Learning course of the
first author's master's program at the Universidade Católica de Petrópolis.

The Seoul replication has its own repository:
https://github.com/prudenteaguiar-google/bike-sharing-mlp-seoul

The task is one-hour-ahead regression of `cnt` (bicycles rented per hour) on the UCI Bike Sharing
dataset (Capital Bikeshare, Washington, D.C., 2011–2012). The model is a one-hidden-layer MLP
(sigmoid, backpropagation with momentum) written from scratch in NumPy, and the forecast is the mean
of a committee of 10 networks.

## Main results

| Protocol | Model | RMSE | MAE |
|---|---|---|---|
| Xin (2026): train to 31/10/2011, test all of 2012 (8,438 h) | MLP 46-14-1 (this work) | **66.12** | **39.98** |
| | N-BEATS (best model in Xin, 2026) | 75.88 | 51.33 |
| Standard: walk-forward validation, 10 folds × 10 runs | MLP 47-14-1 | 36.46 | 24.33 |
| Standard: final test, 13/09–31/12/2012 | MLP 47-14-1 | 39.27 | |
| Held-out week, 10–16/12/2012 (run once) | MLP 47-14-1 | 30.84 | 21.63 |

Most of the gain came from input formulation (recent demand in, month and season out), not from
architecture: Elman, deep MLP, ELM, RBF and LSTM networks tied with or lost to the one-layer MLP.

## Method in brief

- Chronological split. The z-score of continuous inputs and the min-max scaling of the target are
  fitted **per fold**, on the training part only.
- Walk-forward validation: 10 chronological folds × 10 runs = 100 trainings per configuration.
  It is the only selection criterion; the final test only confirms.
- Paired comparisons (same fold, run and seed); tie if |Δ| < 0.5 or p > 0.05; Holm correction for
  families of comparisons. Every rule was written in the decision log before each experiment.
- The week of 10–16/12/2012 was held out and predicted a single time, after the configuration was
  frozen (`04_final_validation.py`; do not run it again).

## Repository layout

| Path | Content |
|---|---|
| `data/raw/` | UCI Bike Sharing `hour.csv`, `day.csv`, `Readme.txt` (CC BY 4.0, DOI 10.24432/C5W894) |
| `data/seoul/raw/` | Seoul Bike Sharing Demand (UCI, CC BY 4.0), for the planned second dataset |
| `src/data.py` | Data loading, lags by clock time, splits |
| `01_exploratory_analysis.py` | Exploratory analysis → `results/figures/`, `results/tables/` |
| `02_preprocessing.py` | Builds the network input files (`data_bike_A`, `data_bike_B`, `data_bike_B_xin`) |
| `mlp.py` | The MLP (NumPy) |
| `params.py`, `params_expNN_*.txt` | Parameter reader and one parameter file per configuration (69 files) |
| `03_train_network.py` | Training and walk-forward evaluation of one configuration |
| `elman.py`, `closed_form.py`, `lstm.py` | Alternative networks: Elman (exp03), ELM and RBF (exp14), LSTM in PyTorch (exp19) |
| `05_combine.py` | Combination of two trained networks (exp05) |
| `ablation_table.py` | Input-ablation table (exp18) → `docs/input_ablation_*` |
| `06_calibrated_interval.py` | 80% prediction interval calibrated on validation residuals (exp20) |
| `04_final_validation.py` | Held-out week (already run once; see the warning in the script) |
| `results_final_validation_exp18_B_no_annual_seasonality/` | Predictions and report of the held-out week |
| `experiments.txt`, `overview.py`, `overview.txt` | Registry of all 71 configurations and their side-by-side comparison |
| `gradient_check.py` | Numerical check of backpropagation in the two-hidden-layer MLP |
| `docs/decision_log.md` | Decision log, written before each experiment and its results (translated from Portuguese) |
| `docs/benchmarks.md` | Results from the literature on this dataset, and which are comparable |
| `docs/environment.txt` | Software and hardware used |

## Reproducing

```bash
pip install -r requirements.txt
python 01_exploratory_analysis.py
python 02_preprocessing.py --scenario A
python 02_preprocessing.py --scenario B
python 02_preprocessing.py --scenario B --protocol xin
python 03_train_network.py --params params_exp18_B_no_annual_seasonality.txt
python overview.py
```

Seeds are fixed: the same data and parameter file reproduce the results exactly
(`docs/environment.txt`). The raw outputs of all runs (`results_exp*/`, about 210 MB) and the run
logs are not in this repository; they will be archived on Zenodo with the article.

The original work was carried out in Portuguese. This repository is its English version: code,
names, comments, parameter files and the decision log were translated, and the translated code was
checked to give results identical to the original, number for number, with the same seeds.

## Citation

Aguiar, P., & Guingo, B. C. (2026). *Input Design versus Model Complexity in Hourly Bike-Sharing
Forecasting: Evidence from Washington and Seoul*. Manuscript submitted for publication.

## License

The code is released under the MIT License (see [LICENSE](LICENSE)). The datasets in `data/` are
redistributed from the UCI Machine Learning Repository under their own license, CC BY 4.0.
