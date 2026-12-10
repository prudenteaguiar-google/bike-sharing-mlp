<!--
Translation note. This file is a complete, entry-by-entry English translation of the decision log,
which was written in Portuguese, in this order, as the work progressed (append-only: entries were
never edited or deleted after being written). Dates are the original ones (DD/MM/YYYY). File, folder,
configuration and parameter names were replaced by the English names used in this repository.
Documents that exist only in the Portuguese course version are marked as such. The Portuguese
original will be archived on Zenodo together with the raw results and logs.
-->

# Decision log — Final Machine Learning project

Proposal 6 of the assignment: **regression of hourly bicycle demand (Bike Sharing)**.
This file records each decision and its reason, to feed the written report and the
slides. The numbers quoted come from the scripts. If a script changes, the corresponding
section must be updated.

---

## 1. Dataset (item 1 of the assignment)

- **Source:** UCI Machine Learning Repository, *Bike Sharing Dataset* (Fanaee-T and Gama, 2014),
  Capital Bikeshare system of Washington, D.C. License CC BY 4.0. Downloaded on 28/10/2026.
- **File used:** `hour.csv`, with 17,379 hourly records from 01/01/2011 to 31/12/2012.
- **Output variable:** `cnt`, the total number of bicycles rented in the hour (from 1 to 977).
- **Excluded from the inputs:**
  - `casual` and `registered`: they add up exactly to `cnt` (checked on every row). Using them
    would hand the answer to the network, and the assignment forbids it.
  - `instant`, an index with no meaning.
  - `dteday`: the date enters decomposed into year, month, day of the week and hour.

## 2. Exploratory analysis (item 2) — `01_exploratory_analysis.py`

- **Missing values (NaN):** none. **Duplicates:** none.
- **Hidden missingness:** of the 17,544 hours in the period, **165 do not exist in the file**. The largest
  gaps are 29–30/10/2012 (Hurricane Sandy, 36 h) and 18 and 26–27/01/2011.
- **Skewed target:** mean 189.5, median 142, skewness 1.28. Many early-morning hours
  with few rentals and peaks of up to 977.
- **Daily profile:** two peaks on working days (8 h and 17–18 h, commuting to work) and a
  single curve in the middle of the day on weekends. That is why the hour enters as one-hot.
- **Trend:** 2012 has much higher demand than 2011 (growth of the system).
- **Category imbalance:** weather 4 (heavy rain) has only 3 hours in the whole dataset.
- **Correlation temp × atemp = 0.988:** practically redundant. Both are kept, as in the original
  dataset (a point to discuss under limitations).

## 3. General strategy: same methodology as the previous project

We follow the previous project (`projeto_rede_neural`: WDBC, Iris, Wine, Abalone,
Yeast and the Petrobras series):

| Element | How it is done |
|---|---|
| Network | own MLP in NumPy, 1 hidden layer, **sigmoid in all layers**, backpropagation with momentum (`mlp.py`, copied without changes) |
| Parameters | editable `.txt` file (`params_A.txt`, `params_B.txt`), read by `params.py` (copied) |
| Hidden neurons | ceiling of (inputs + outputs) / 2 |
| Validation | **walk-forward**, 10 folds × 10 runs (100 trainings), with mean ± standard deviation |
| Test | held-out **final test** (last 15%), evaluated by 10 models trained on the whole training set |
| Reference | naive predictors and the metric **U = RMSE of the network / RMSE of the reference** |

How this meets the assignment:
- *training, validation and test*: the walk-forward is the validation and the final test is the test;
- *preserve the temporal order*: the walk-forward and the final test at the end of the series guarantee this;
- *at least two configurations + a simple reference*: scenarios A and B, plus two references.

## 4. Two network configurations (item 5)

| | Scenario A — static MLP | Scenario B — sliding-window MLP |
|---|---|---|
| Question | how many bicycles in an hour with this calendar and this weather? | how many bicycles in the next hour, knowing the latest ones? |
| Inputs | 48 (calendar + weather) | 53 (A + rentals from 1, 2, 3, 24 and 168 h before) |
| Topology | 48-25-1 | 53-27-1 |
| Analogue in the previous project | MLP of the classification datasets | sliding-window MLP (TDNN) of Petrobras |

**Information available at the time of predicting hour t (requirement of the assignment):**
calendar of t; weather of t (a reliable weather forecast is assumed, a limitation to be declared);
in scenario B, the rentals already observed at t-1, t-2, t-3, t-24 and t-168. The `cnt` of t itself,
`casual` and `registered` never enter.

**Same hours in both scenarios:** only hours whose 5 lags exist are included. Left out are the
first week (161 h) and the hours whose lag falls in a gap (441 h). **16,777 hours** remain.
The filter also applies to scenario A, so that A, B and the references are compared
on exactly the same hours.

**Lags looked up by the clock, not by the previous row:** with 165 hours missing, "the previous
row" is not always "the previous hour".

## 5. Preprocessing and normalization (item 3) — `02_preprocessing.py`

**Input encoding**
- binary (year 2012, holiday, working day): kept as 0/1;
- hour (24), day of the week (7), season (4) and weather (4): **one-hot**. They are categories, not
  quantities: hour 8 is not "8 times" hour 1;
- month: **sine and cosine**, because it is cyclic and December is a neighbour of January;
- temp, atemp, hum, windspeed and the past rentals: **Z-score**.

**Why Z-score only on the continuous ones:** in the previous project all variables were continuous
measurements and all received Z-score. Here the one-hot columns are already in 0/1, which is a scale
suited to the sigmoid. Standardizing them would replace 0/1 with meaningless values (for example, weather 4,
with 3 hours in the dataset, would become a value near 70 when active). This is recorded as an adaptation
of the method.

**The weather was already normalized by the authors** (temp ÷ 41, atemp ÷ 50, hum ÷ 100, windspeed ÷ 67).
Even so, the Z-score is applied, to put the four on the same scale (mean 0, standard deviation 1).

**Target:** min-max to **[0.1 ; 0.9]**, as in Petrobras. The output is a sigmoid and only produces
values in (0, 1). The margin represents from -121 to 1,099 bicycles, and the final test (1 to 976) fits
in this range. Negative predictions are clipped at zero.

**Chronological split**
- training (walk-forward): 14,260 h, from 08/01/2011 to 13/09/2012;
- final test: 2,517 h, from 13/09/2012 to 31/12/2012. It stays out of everything until the end.

**Leak-free normalization, recomputed PER FOLD (improvement over the previous project):**
in the previous project the Z-score was computed once over the whole training set, before the walk-forward,
and so fold 1 already "knew" the scale of the months it was going to validate. Here the preprocessing writes
the inputs **without normalizing**, and the network computes mean, standard deviation, minimum and maximum **with the training set of
each fold**. The final models use the parameters of the full training set (`scale.txt`).

## 6. Reference predictors and metrics (items 5 and 6) — `03_train_network.py`

- **Hour × working-day mean:** mean cnt of each of the 48 combinations (24 hours × working day or
  not), computed only with the training set of the fold.
- **Same hour yesterday:** the "tomorrow = today" of Petrobras adapted to hourly data.
- **Metrics:** RMSE, MAE and R² in bicycles per hour, plus **U** against each reference.
- **MAPE dropped:** with hours of 1 to 5 rentals, an error of 3 bicycles becomes an error of 100% or more.
  The mean would be dominated by the early-morning hours.
- **Predicted × actual examples:** the table of the 24 hours of a working day and the file
  `test_predictions.csv` with all hours of the final test.

## 7. Training parameters

The same as those of the Petrobras series (`parametros_tdnn.txt`), to keep comparability:
500 epochs, rate 0.10, momentum 0.90, batch 16, minimum error 1e-7 (practically switched off),
seed 100, initial walk-forward fraction 0.40.

**Measured time:** about 50 ms per epoch with the full training set, that is, about 25 s per model.

## 8. Results (run of 29/10/2026)

Sources: `results_data_bike_A/` and `results_data_bike_B/` (network_report.txt,
walkforward_summary.txt) and `logs/run_A.log` and `logs/run_B.log`. About 32 min per
scenario. The 500 epochs were completed in every training (the minimum error was not reached).

### Walk-forward validation (100 trainings, mean ± standard deviation)

| | RMSE | MAE | R² | U vs hour mean | U vs yesterday | beats hour mean | beats yesterday |
|---|---|---|---|---|---|---|---|
| A — static 48-25-1 | 62.5 ± 14.8 | 44.1 ± 13.2 | 0.851 ± 0.102 | 0.636 | 0.548 | 85 of 100 | 98 of 100 |
| B — window 53-27-1 | 39.7 ± 9.5 | 27.3 ± 8.0 | 0.942 ± 0.042 | 0.396 | 0.345 | 99 of 100 | 100 of 100 |

Fold 1 is the worst in both scenarios (A: RMSE 83 ± 25; B: 52 ± 17). It trains only with
Jan–Aug/2011, has never seen 2012 and has the smallest dataset. The error falls and stabilizes as the
training set grows.

### Final test (2,517 h, 13/09 to 31/12/2012)

| Predictor | RMSE | MAE | R² |
|---|---|---|---|
| **B — mean of the 10 models** | **39.1** | **26.1** | **0.967** |
| B — individual model | 40.8 ± 0.6 | 27.6 | 0.964 |
| **A — mean of the 10 models** | **60.4** | **40.2** | **0.921** |
| A — individual model | 71.4 ± 11.3 | 50.9 | 0.887 |
| Reference: hour × working-day mean | 133.7 | 90.9 | 0.613 |
| Reference: same hour yesterday | 130.1 | 78.2 | 0.634 |

U of the mean of the models: A = 0.45 (vs hour mean) and 0.46 (vs yesterday); B = 0.29 and 0.30.

### Reading

1. **Both networks beat both references by a wide margin** (U between 0.29 and 0.46). This is the opposite of
   Petrobras, where no network beat the naive predictor. Bicycle demand has structure
   (time of day, working day, weather) that the network learns, and the next-day stock price does not.
2. **B is much better than A** (RMSE 39 versus 60). Knowing the rentals of the last hours captures the
   current level of demand, which calendar and weather alone do not explain (events, growth
   of the system throughout 2012).
3. **A is unstable across initializations** (standard deviation of 11.3 in the RMSE of the individual models), and the
   mean of the 10 models improves a lot (71.4 → 60.4). **B is stable** (± 0.6). This is an argument
   for using the committee (*ensemble*) in scenario A.
4. **The "hour × working-day mean" reference was weak in the final test** (worse than "yesterday"). It
   uses the mean of 2011–2012 and does not follow the higher level at the end of 2012. It is a simple
   reference, as the assignment asks, but this must be said when interpreting U.

### Comparison with the literature (see `benchmarks.md`)

- **Scenario A** (static, chronological split): RMSE 60.4 and MAE 40.2 are in the range of the best
  static models with a chronological split (Boosting: RMSE 70.0, MAE 43.1, R² 0.899, test
  Jul–Dec/2012). It is a competitive result for an MLP with one hidden layer.
- **Scenario B** (with history): RMSE 39.1 and MAE 26.1. It is below the best result of Xin
  (2026), with N-BEATS (75.9 / 51.3). **Caution: this is not a direct comparison.** Xin trains only up to
  Oct/2011 and tests the whole year 2012, a much harder scenario. Here the training goes up to
  Sep/2012 and the test is the following 3.5 months.

## 9. Limitations and improvements (for the discussion)

- The weather of the predicted hour is treated as known (in practice it would be a weather forecast).
- temp and atemp are almost redundant.
- There was no systematic hyperparameter search: those of the previous project were used.
- The first fold of the walk-forward trains only with 2011 and has never seen `year_2012 = 1`.
- No early stopping by validation: the 500 epochs are always completed (as in the previous
  project). Monitoring the validation error per epoch could avoid overfitting.
- The "hour × working-day mean" reference does not follow the growth trend. A linear
  regression would be a more demanding additional reference.
- In scenario B the prediction is only 1 hour ahead. Predicting several hours would require using the
  network's own predictions as input, and the error would tend to grow.

---

## Entry of 29/10/2026 — organization of the experiments and comparative overview

**Decision log rule:** from here on this file is append-only. Nothing that has already been
written is deleted or rewritten. When something becomes outdated, a new entry records
the change.

**Goal of the next phase:** tune the network (parameters, neurons, network type, weights)
to beat the current benchmarks, one step at a time, comparing each attempt.

**Each experiment now has a name:** parameter file + results folder + log.
The initial run became **exp01** (baseline). Files renamed, without retraining:
- `params_A.txt` / `params_B.txt` → `params_exp01_A.txt` / `params_exp01_B.txt`
  (with `output = results_exp01_A` / `_B`);
- `results_data_bike_A` / `_B` → `results_exp01_A` / `_B`;
- `logs/run_A.log` / `_B.log` → `logs/exp01_A.log` / `_B.log`.
Sections 3 to 8 above cite the old names; the numbers remain the same.

**Registry and overview:**
- `experiments.txt`: list of experiments (folder | description). Lines are never deleted,
  because the attempts that got worse also tell the story.
- `overview.py` → `overview.txt`: reads the recorded results (it trains nothing) and builds
  (1) the benchmarks, (2) the configurations tested, (3) the walk-forward validation and
  (4) the final test against the target of each scenario. Same spirit as the `panorama.py` of the previous
  project.

**Selection rule (important methodological decision):** the winning configuration is chosen
by the **walk-forward validation**, never by the final test. If we kept tuning the network while looking at the
final test, it would stop being a blind test and start working as training. The final test
only confirms the choice at the end.

**Targets to beat (comparable benchmarks, chronological split):**
- Scenario A: Boosting (Joan-Riveros), RMSE 69.99 and MAE 43.11.
- Scenario B: N-BEATS (Xin, 2026), RMSE 75.88 and MAE 51.33.

**Status of the baseline (exp01), final test:**
- A: RMSE 60.37 and MAE 40.23 → already better than the target (−9.6 / −2.9).
- B: RMSE 39.11 and MAE 26.12 → better than the target (−36.8 / −25.2).

**Recorded caveat:** the target of scenario B (Xin) uses another protocol (training up to Oct/2011,
test on the whole of 2012), much harder than ours. To claim rigorously that we beat
N-BEATS, the best model will have to be repeated under that same protocol. This is left as a future step.

---

## Entry of 29/10/2026 — held-out week for the final validation

**Decision:** hold out a whole week, hour by hour, as the **final validation**: the test
that shows whether the network can correctly predict the demand per hour.

**Why not the last week of the dataset:** the last week (25 to 31/12/2012) is Christmas and
New Year. Daily demand drops to 440–3,100 rentals, against ~5,100 in November and
4,100–6,600 from 01 to 20/12. The 26/12 had only 441 rentals, and 24/12 is marked in the dataset
as an ordinary working day. It would be an atypical week, which does not represent normal use.
**Chosen: the last complete typical week, Monday 10/12 to Sunday 16/12/2012 (168 h).**

**How the week is protected:**
- outside the training, the normalization, the walk-forward **and also the final test**;
- predicted **only once, at the end**, with the winning configuration, by `04_final_validation.py`.
  The script refuses to run again if the results folder already exists (only with `--repeat`,
  and with the reason recorded here);
- it simulates the network "going into production" on 10/12: the models train with all the
  previous hours (16,259 h: training + final test up to 09/12), with the normalization fitted on these
  data, and predict the 168 hours. In scenario B, each hour uses the actual rentals of the
  previous hours (1-hour-ahead prediction).

**Criterion for "predicting correctly"** (final validation report): RMSE, MAE and R² of the week;
U against the two references; predicted × actual total of each day; predicted × actual peak of each
day; and the percentage of hours with an error of up to 20% of the actual value, counting only the hours with at
least 20 rentals (in the early-morning hours, an error of 3 bicycles would already be 100%).

**Effect on the sets (section 5 updated by this entry):**
- training (walk-forward): unchanged, 14,260 h (checked: files identical to the previous ones);
- final test: 2,517 → **2,349 h** (13/09 to 31/12/2012 without 10–16/12). The holiday period
  (17 to 31/12) remains in the final test;
- final validation: **168 h** (10 to 16/12/2012).

**exp01 run again** with the new final test (same seeds, so the walk-forward validation
comes out identical and only the final test numbers change). The final test numbers
of section 8 and of the previous entry included the week and are replaced by those of the next
entry.

**Test of the script:** `04_final_validation.py` was run once with 1 epoch and 1 model, only
to check that the code works. The output was deleted and was not analysed.

---

## Entry of 29/10/2026 — exp01 with the final test without the held-out week

exp01 run again (`logs/exp01_A.log`, `logs/exp01_B.log`). The **walk-forward validation
came out identical** to that of the first run, as expected (same training data and same
seeds): A with RMSE 62.55 ± 14.84; B with 39.72 ± 9.51. This confirms reproducibility.

**Final test (2,349 h, 13/09 to 31/12/2012 without 10–16/12)**, which replaces the numbers of the
previous sections:

| Predictor | RMSE | MAE | R² |
|---|---|---|---|
| B — mean of the 10 models | 39.65 | 26.48 | 0.967 |
| B — individual model | 41.33 ± 0.64 | — | — |
| A — mean of the 10 models | 61.43 | 40.69 | 0.920 |
| A — individual model | 72.25 ± 11.02 | — | — |
| Reference: hour × working-day mean | 137.41 | 94.30 | 0.601 |
| Reference: same hour yesterday | 131.79 | 79.65 | 0.633 |

Against the targets: A is −8.56 (RMSE) and −2.42 (MAE) below Boosting; B is −36.23 and
−24.85 below N-BEATS (with the protocol caveat already recorded). The conclusions do not
change: the difference with respect to the previous final test is less than 1.1 in RMSE.
`overview.txt` updated.

---

## Entry of 29/10/2026 — exp01_B under the Xin (2026) protocol: direct comparison with N-BEATS

**Goal:** find out whether the network really beats the best comparable benchmark (N-BEATS, RMSE 75.88,
MAE 51.33), under the same protocol as the paper and not under ours, which is easier.

**Setup** (`02_preprocessing.py --scenario B --protocol xin` → `data_bike_B_xin`;
`params_exp01_B_xin.txt` = exp01_B without any change to the network):
- training up to 31/10/2011 (6,727 h), with a 10 × 10 walk-forward inside it;
- Nov–Dec/2011 (1,444 h) not used: they are Xin's validation, and here the walk-forward plays that role;
- test = the whole of 2012 **without the week 10–16/12** (8,438 h), so that the final validation stays blind.
  It is a small deviation from Xin (168 of ~8,600 h), accepted and declared.

**Adaptation 1, new general preprocessing rule:** inputs that are constant in the training set are
discarded. Under the Xin protocol, `year_2012` is always 0 in the training set. The weight of this input never
receives a gradient, keeps the random value of the initialization and, in the test (where it is 1),
would inject noise. Topology: 52-27-1. Under the standard protocol nothing changes (files checked).

**Result:**

| | RMSE | MAE | R² |
|---|---|---|---|
| exp01_B_xin, mean of the 10 models | **72.00** | **44.66** | 0.882 |
| exp01_B_xin, individual model | 73.17 ± 2.97 | — | — |
| N-BEATS (Xin, 2026) | 75.88 | 51.33 | — |
| Random Forest (Xin, 2026) | 88.21 | 52.70 | — |
| XGBoost (Xin, 2026) | 89.13 | 51.79 | — |
| Reference: same hour yesterday | 129.05 | 77.33 | 0.621 |
| Reference: hour × working-day mean | 153.44 | 106.22 | 0.464 |

**The MLP with one hidden layer beats N-BEATS under its own protocol: −3.88 in RMSE and −6.67 in
MAE.** The advantage is clear in MAE (−13%) and small in RMSE (−5%). Even the individual
models (73.17 ± 2.97) are below N-BEATS on average.

**Diagnosis — the sigmoid ceiling is the main limitation:**
- the target is scaled with the minimum and maximum of the training set (1 to 651); with the margin of [0.1 ; 0.9],
  the network can only predict up to **732** rentals;
- in 2012 there are **245 hours above 732** (2.8%), with a peak of 977. In them the network underestimates on average
  by **244 bicycles** (RMSE 248.5), and the largest prediction in the whole test is 641;
- these 245 hours account for ~35% of the squared error. **Without them, the RMSE would be 59.1 and the MAE
  38.7**;
- the monthly error grows together with demand: RMSE 39 in Jan/2012 → 84 in Aug → 102 in Sep → 99
  in Oct → back to 62 in Nov and 53 in Dec, when the peaks fall below ~760;
- the walk-forward validation (RMSE 37.05 ± 6.74, entirely within 2011) does not see the problem,
  because the growth of the system only appears in 2012. It is a classic case of **distribution
  shift** between training and test.

**Consequence for the tuning phase:** the first target should be the way the output is represented
(target scale or output neuron), and not the number of neurons. This limit also
exists under the standard protocol, but there it weighs less because the training already goes up to Sep/2012 (maximum
977).

---

## Entry of 30/10/2026 — exp02: linear output neuron

**Motivation:** the diagnosis of exp01_B_xin showed that the sigmoid output, with the target in
[0.1 ; 0.9], imposes a prediction ceiling (732 rentals under the Xin protocol). 245 hours of 2012
are above it, and they account for ~35% of the squared error. Increasing the neurons does not
solve it, because the ceiling comes from the activation function, not from the capacity of the network.

**Options considered:**
1. linear output neuron — **chosen**: it is the standard for regression networks, it applies to
   A and B and changes only the output;
2. predicting the relative change (e.g.: cnt ÷ cnt of 168 h before) — only works for scenario B,
   kept as a future candidate;
3. widening the min-max margin (e.g.: [0.1 ; 0.6]) — discarded for now: the ceiling only rises and the
   resolution falls.

**What changes (a single variable relative to exp01):**
- `mlp.py`: new class `MLPLinearOutput`, which inherits from the original `MLP` (kept without
  changes). Only two lines change: `a2 = a1 @ W2 + b2` (no sigmoid) and
  `delta2 = a2 - y` (without the derivative `a2(1 - a2)`). Sigmoid hidden layer, Xavier, momentum, batches and
  stopping remain the same;
- `params.py`: new parameter `output_activation` (sigmoid | linear). Without the key, it defaults to
  sigmoid, so the exp01 files still reproduce the original network;
- the target scale remains the min-max [0.1 ; 0.9] of the training set. With the linear output, values
  above 0.9 are no longer unreachable;
- rate 0.10, momentum 0.90, batch 16 and 500 epochs: the same as exp01.

**Checks before running:**
1. the original network reproduces exactly the previous numbers (quick test: folds 95.47 and
   142.16, identical to those of 28/10);
2. numerical gradient check of the linear output: relative error ~1e-9 (W1 and W2);
3. stability: with rate 0.1 and momentum 0.9 the training error falls without diverging (40 epochs,
   scenario B).

**Experiments:** `params_exp02_A.txt`, `params_exp02_B.txt` and
`params_exp02_B_xin.txt` (copies of the exp01 files with `output_activation = linear`), run in
parallel. The overview gained the column "Output".

---

## Entry of 30/10/2026 — result of exp02 (linear output): negative result, and a better diagnosis

Times: A 49 min, B 54 min, B_xin 20 min (the three in parallel).

**Walk-forward validation (selection criterion):**

| | exp01 (sigmoid) | exp02 (linear) |
|---|---|---|
| A | 62.55 ± 14.84 | 63.69 ± 16.27 |
| B | 39.72 ± 9.51 | 40.00 ± 10.93 |
| B_xin | 37.05 ± 6.74 | 39.95 ± 10.68 |

**The linear output made all three cases worse in the validation**, with more variation across runs.
By the selection rule, **exp01 remains the best configuration** in all three.

Final test, for the record only (not used for choosing): A 61.43 → 70.37; B 39.65 → 38.85;
B_xin 72.00 → 74.31 (still below N-BEATS, 75.88).

**The exp02 hypothesis was incomplete.** Under the Xin protocol, the hours above 732 are still
underestimated by ~250 bicycles (RMSE 256 on them, against 248 in exp01), and the largest prediction
rose only from 641 to 698. The linear output removed the *formal* ceiling, but the network did not start to
predict higher values. Investigation done with a final model of exp02_B_xin:
- the theoretical ceiling of the linear output is ~2,905 rentals (b2 + sum of the positive output weights),
  so there is no longer a mathematical barrier;
- only 2.3% of the hidden activations are saturated in the test;
- **conclusion: the limit is not the activation function, it is the very nature of the network.** An MLP
  interpolates within the range it saw in training and does not learn to "keep rising" outside it.
  In 2012 the past rentals (inputs of scenario B) reach levels never seen in 2011, and
  the network responds as it would to the highest level it knows. This corrects the diagnosis of the
  previous entry: the sigmoid ceiling exists, but it was not the only obstacle, nor the main one.

**Lesson for the report (a good point for the discussion):** neural networks do not extrapolate
trends. To deal with a growing system, the growth has to enter the
**formulation of the problem**, not the architecture. For example, predicting the change relative to
a known level (option 2 of the previous entry), so that the level comes from the input through
arithmetic and does not need to be learned.

**Decision:** keep `output_activation = sigmoid` (exp01) as the base. The linear output code
stays in the project, documented, as a recorded experiment.

---

## Entry of 30/10/2026 — exp03: change the network type (Elman), everything else the same as exp01

**User's decision:** change the network and keep everything else the same as exp01 (data,
per-fold normalization, 10 × 10 walk-forward, final test, rate 0.10, momentum 0.90,
500 epochs, sigmoid, seed).

**Alternatives evaluated:**
- **Elman (recurrent) — chosen.** It is the change of network *type* most consistent with the previous
  project: it repeats the MLP × Elman comparison of Petrobras, now on a dataset in which the networks
  learn. It tests whether the internal memory (context layer) captures the current level of
  demand better;
- MLP with 2 hidden layers: changes the architecture, not the type;
- RBF: trains by least squares, so rate, momentum and epochs would not apply and
  "everything else the same" would not be possible;
- LSTM/GRU: would require PyTorch and would depart from the project's NumPy method.

Recorded caveat: none of these networks alone solves the extrapolation of growth
diagnosed in exp02. All of them learn within the range of the training set.

**Implementation:**
- `elman.py` copied **without changes** from the previous project (diff checked, only the header
  was added);
- `params.py`: new parameter `network` (mlp | elman), default mlp;
- `03_train_network.py` and `04_final_validation.py`: `build_network` chooses the network, and `predict`
  warms up the Elman memory by running through the hours immediately before (the training set of the
  fold) before predicting, as in the `rede_tdnn.py` of Petrobras;
- exp03 parameters = exp01 + `network = elman` (diff checked in the three files).

**Unavoidable differences of the Elman network (they come from the network itself, not from a choice):**
- it trains in chronological order, one hour at a time (batch = 1; the `batch = 16` of the file is
  ignored). As a result, 500 epochs of Elman make 16× more weight updates than 500 epochs
  of the MLP. In the previous project this led to using 200 epochs for Elman; here they stay at 500, to
  keep "everything the same as exp01" as requested;
- the series has gaps (missing hours and the held-out week): the context steps over them
  as if the hours were consecutive. The effect should be small, because the memory of Elman
  with a truncated gradient is short;
- topology: 53-27(+27 context)-1 in B; 729 more parameters (matrix Wc 27 × 27).

**Checks:** the MLP reproduces exactly the previous numbers (folds 95.47 and 142.16).
Quick Elman test (B, 2 folds, 3 epochs) without errors. Measured time: ~30 µs per hour of
data per epoch, which gives ~4.5 h for A and B and ~1.5 h for B_xin, in parallel.

**Correction of a recording error in exp02 (results not affected):** the line
"Activation function" of the exp02 reports says "sigmoid in all layers", but the network
used a linear output. The change to this text in the code had not been applied. The actual configuration
is recorded in the same report and in the log, in the parameter line
"Output activation.......: linear". Because of this, the "Output" column of the overview, which read the
wrong line, showed "sigmoid" for exp02. Fixed: the report now writes the actual
activation ("sigmoid in the hidden layer, X in the output"), and the overview reads the recorded parameter. The overview
also gained the column "Network". The exp02 result files were not edited.

---

## Entry of 30/10/2026 — result of exp03 (Elman): worse than the MLP in everything

Times: A 8.2 h, B 8.3 h, B_xin 5.1 h (the three in parallel). There were periods in which the
laptop throttled the processor speed (trainings that took ~150–200 s reached
1,000–1,800 s), which lengthened the run. The results are not affected, only the time.

**Walk-forward validation (selection criterion):**

| | exp01 MLP | exp03 Elman |
|---|---|---|
| A | **62.55** ± 14.84 | 66.52 ± 14.87 |
| B | **39.72** ± 9.51 | 49.37 ± 12.81 |
| B_xin | **37.05** ± 6.74 | 46.60 ± 9.54 |

Elman is worse in all three cases, and in scenario B **it is worse in all 10 folds**, under both
protocols (except for a tie in fold 6 of B_xin: 37.8 × 37.7). The standard deviations across runs
are also larger. **By the selection rule, exp01 (MLP) remains the best
configuration.**

Final test, for the record only: A 66.12 (MLP 61.43); B 42.72 (MLP 39.65); B_xin **97.10**
(MLP 72.00; N-BEATS 75.88). Under the Xin protocol Elman is **worse than N-BEATS** and also gets worse
outside the peaks (RMSE 84.7 on the hours below 732, against 59.1 for the MLP).

**Interpretation (hypotheses, not tested):**
1. **The Elman memory is redundant in scenario B:** the lags of 1, 2, 3, 24 and 168 h already
   give the MLP the recent information, explicit and exact. The context adds 729 parameters
   that learn an approximate version of the same thing, with the gradient truncated at one step.
2. **Hour-by-hour training with rate 0.1 and momentum 0.9 is aggressive:** without batches, the 500 epochs
   make 16× more updates than in the MLP, and each one comes from a single hour (noisy
   gradient). This is consistent with the larger variation across runs. In the previous project
   Elman used 200 epochs precisely for this reason; here 500 were kept to maintain "everything the same as
   exp01".
3. **Recency bias:** sequential training always ends on the last hours of the period
   (e.g.: Oct/2011 under the Xin protocol), and the final weights are pulled towards their
   behaviour. In a long test (the whole of 2012) this weighs more, which may explain the larger drop
   precisely in B_xin.

**Comparison with Petrobras:** there MLP and Elman tied (RMSE 0.00895 × 0.00886), but
neither of them learned anything useful (both worse than the naive predictor). Here, on a dataset in which the
networks learn, **the sliding-window MLP is clearly superior to Elman**. A good point
for the report: explicit memory in the input (lags chosen from knowledge of the
problem: previous hour, same time yesterday, same time last week) beats learned
implicit memory.

**Decision:** exp01 (MLP, sigmoid output) remains the best configuration. Elman stays in the
project, documented, as a recorded experiment.

---

## Entry of 31/10/2026 — exp04: predicting the change relative to last week

**Motivation:** exp02 and exp03 showed that the problem with the Xin protocol does not lie in the
architecture. The network does not extrapolate the growth of the system in 2012. The proposal is to put
the growth into the **formulation of the problem**: instead of the level, the network predicts the change
relative to a known level.

**What changes (a single variable relative to exp01_B, scenario B only):**
- network target: `r = log(1 + cnt) − log(1 + cnt 168 h earlier)`, the change relative to the
  same hour of last week. The log turns the ratio into a difference: growing 30% gives
  r = +0.26 whether the base is 100 or 900;
- back to bicycles: `cnt = (1 + cnt 168 h earlier) × e^r − 1`, clipped at zero;
- the min-max [0.1, 0.9] is now applied to r, with the minimum and maximum of each fold's training
  set (the same rule as before);
- inputs, network (sigmoid MLP 53-27-1), normalization, walk-forward, rate, momentum, batch,
  epochs and seeds: the same as in exp01.

**Why 168 h (last week) and not 24 h or 1 h:** the same hour in the previous week falls on the
same day of the week (working day × weekend) and in the same phase of the daily profile, and it already
carries the current level of the system. The 24 h and 1 h bases remain as possible variants.

**Implementation:** new parameter `target` (level | change_168h) in `params.py`. In
`03_train_network.py` the class `Scale` receives the base column (`cnt_lag_168h`, taken from the
ORIGINAL input, not normalized), and `target`/`inverse` now receive the inputs. Without the
key, nothing changes. `04_final_validation.py` was adjusted in the same way. The overview gained the
column "Target".

**Checks:**
1. the previous network reproduces the earlier numbers exactly (folds 95.47 and 142.16);
2. round trip bicycles → r → bicycles: maximum error 1.25e-12;
3. **the hypothesis is confirmed in the shape of the data:** in training, r goes from −3.49 to +3.64, and the range
   representable by the sigmoid goes from −4.38 to +4.53. In the Xin protocol, **0 of the 8,438 hours of
   2012** fall outside this range (r from −4.01 to +3.23). With the level target, there were 245 hours
   above the ceiling of 732. In the standard protocol also 0 of 2,349;
4. short test (2 folds, 5 epochs) without errors.

**Experiments:** `params_exp04_B.txt` and `params_exp04_B_xin.txt` (exp01 +
`target = change_168h`, diff checked).

---

## Entry of 31/10/2026 — result of exp04 (target = weekly change): a conflict between validation and test

Times: B 32 min, B_xin 15 min (in parallel).

**Walk-forward validation (selection criterion):**

| | exp01 (level) | exp04 (168 h change) |
|---|---|---|
| B | **39.72** ± 9.51 | 47.96 ± 13.53 |
| B_xin | **37.05** ± 6.74 | 46.44 ± 8.93 |

exp04 is **worse in all 10 folds**, in both protocols, and more unstable. **By the selection
rule, exp01 remains the chosen configuration.**

**Final test (for the record only, not for choosing):**

| | exp01 | exp04 |
|---|---|---|
| B (13/09–31/12/2012) | **39.65** / 26.48 | 41.95 / 27.05 |
| B_xin (all of 2012) | 72.00 / 44.66 | **61.86 / 38.37** |

In the standard protocol the test confirms the validation (exp01 better). **In the Xin protocol the test
contradicts the validation:** exp04 is 10 points better in RMSE and beats N-BEATS by
−14.0 (RMSE) and −13.0 (MAE).

**What exp04 solved, as predicted:**
- the largest prediction for 2012 went from 641 to **1,030**: the ceiling did in fact disappear;
- in the 245 hours above 732, the error fell from 248.5 to 175.1 (the bias of −244 fell to −161);
- in the remaining hours it also improved (RMSE 59.1 → 55.0);
- the monthly error no longer explodes in the second half of the year (Sep/Oct: 102/99 → 85/86).

**Why the validation does not see this:** in the Xin protocol, the whole walk-forward takes place within
2011, without relevant growth of the system. The validation measures performance in a **stable
regime**, and in that regime the change target is worse: the ratio relative to last week is
noisy, especially in hours of little activity (dividing by small bases amplifies the error), and
any atypical event in the previous week contaminates the prediction. The advantage of exp04 only
appears in a **growth regime**, which the validation does not contain. In the standard protocol the test
(Sep–Dec/2012) is within the range of the training set, and exp04 also loses.

**Methodological conclusion (important for the project):**
1. We will not switch the choice to exp04 because of the final test. That would be using the test to
   choose, exactly what the rule forbids. **The selected configuration remains
   exp01**, which also beats N-BEATS (72.00 × 75.88).
2. The result is a legitimate finding, and it should enter the discussion as such: there is a
   **trade-off** between accuracy in a stable regime (level target) and robustness to distribution
   shift (change target). A walk-forward validation carried out only over a stable period cannot
   detect this robustness. This is a known limitation of temporal validation when the
   future has a regime that the past did not have.
3. It is recorded, transparently, that the result of exp04 in the final test of the Xin
   protocol **has already been seen**. Any future configuration that combines the two ideas must be
   justified by a prior argument and validated in the walk-forward, not by the final test number.

---

## Entry of 31/10/2026 — exp05: combination of the exp01 and exp04 networks (preparation)

**User's decision:** test the combination of the two formulations before the fine-tuning.

**Prior justification (defined before any result of the combination):** exp01 (level
target) and exp04 (weekly change target) err in different ways. The first is more accurate
in a stable regime, and the second is more robust when the system grows. The average of two
predictors whose errors are not perfectly correlated tends to err less than each one.

**Rules fixed before running:**
- **simple 50/50 average**, with no weight tuning. Choosing the weight by the validation would be one more
  adjustment; by the final test, it would be leakage;
- the combination will only be preferred to exp01 if it is **better in the walk-forward validation**.

**Implementation:**
- `03_train_network.py` now writes `validation_predictions.csv` (every validation hour, in every
  fold and run). Before, it wrote only the metrics;
- exp01_B, exp01_B_xin, exp04_B and exp04_B_xin run again to generate this file. With the
  same seeds, the metrics must come out identical (automatic check against copies of the
  earlier results);
- `05_combine.py`: trains nothing. It pairs run i of fold f of A with that of B (100 pairs),
  and final model i of A with that of B. It computes the metrics with each fold's references and writes
  them in the same format as the other folders, for the overview. It also reports the correlation between the
  errors of A and B.

**Technical incident:** when inserting the writing of the predictions by script (heredoc in the terminal), the
backslash sequences (line continuation) were converted into real line breaks, and the
code became invalid. This was detected immediately (file checked) and corrected by direct
editing. The syntax of all scripts was verified. It is the same cause as the silent failure in the
report text of exp02. From now on, code containing backslashes is only edited
directly, never through a heredoc.

---

## Entry of 31/10/2026 — result of exp05 (50/50 combination): does not beat exp01 in the validation

**Reproducibility confirmed:** exp01_B, exp01_B_xin, exp04_B and exp04_B_xin run again
gave validation metrics and final test predictions **identical** to the earlier ones (automatic
comparison of the files). Only the times change, because of the machine load; that is why the overview now
shows 37.8 min for exp01_B, against 51.6 for the run in parallel with exp01_A.

**Walk-forward validation (selection criterion):**

| | exp01 (level) | exp04 (change) | exp05 (50/50 average) |
|---|---|---|---|
| B — RMSE | **39.72** ± 9.51 | 47.96 ± 13.53 | 40.42 ± 10.57 |
| B — MAE | 27.26 | 31.14 | **26.93** |
| B_xin — RMSE | **37.05** ± 6.74 | 46.44 ± 8.93 | 39.14 ± 7.39 |
| B_xin — MAE | **25.56** | 30.75 | 26.39 |

**By the criterion (validation RMSE), exp01 remains the chosen one in both protocols.**
The combination comes very close in scenario B (+0.70 in RMSE and −0.33 in MAE, that is, slightly
better in MAE), but loses in Xin. By fold, it lies between the two, almost always close
to exp01, and is better than it in 3 of the 10 folds of B (folds 2, 4 and 6).

**Why the average gained little:** the errors of the two networks are **highly correlated**
(0.91 in B and 0.87 in Xin, measured in the final test). Both use the same inputs and the same
architecture and err in the same hours. The average only helps when the errors are independent.
Combined with a network that is almost always worse (exp04, in the validation), it tends to land in the middle.

Final test, for the record only: B 39.73 (exp01 39.65); B_xin **65.01** (exp01 72.00; N-BEATS
75.88). In Xin the combination inherits part of the robustness of exp04, but, since the choice is made by the
validation, this does not change the decision.

**Decision:** exp01 remains the chosen configuration. The combination is recorded. The lesson
for the project: combining models requires diversity of errors, and two models that differ only in
the form of the target do not have enough of it.

**Next step, agreed with the user:** fine-tuning of the exp01 MLP (neurons, rate,
epochs, etc.), one parameter at a time, choosing by the validation.

---

## Entry of 31/10/2026 — start of the fine-tuning; exp06: neurons in the hidden layer

**Record for the project and for a later article:** by the user's decision, the results
of this project will also be used in an article. For this reason `docs/environment.txt` was created, with the
versions of Python and of the libraries, the machine, the seed policy and the md5 of the dataset, which are
the data needed for another person to reproduce the experiments.

**Fine-tuning strategy (fixed before running):**
- tune **one hyperparameter at a time**, starting from exp01_B, in the order: neurons in the
  hidden layer → learning rate and momentum → epochs;
- each winning value becomes the new base for the next step;
- criterion: **mean RMSE of the walk-forward validation** (100 trainings), as in the whole
  project. The final test does not take part in the choice;
- the tuning is done in scenario B, standard protocol (the main scenario). The winner is then
  confirmed in the Xin protocol, also by the validation.

**Accepted limitation:** tuning one parameter at a time (coordinate search) does not explore interactions
between hyperparameters, as a full grid search would. It is the feasible choice at ~35 min
per configuration, and it must be stated in the project.

**exp06: grid of hidden neurons.** The rule of the earlier project, ceil((inputs+outputs)/2),
gives 27 in scenario B (exp01_B). Tested: **14** (half), **54** (double) and **80** (triple);
27 is already measured. Files `params_exp06_B_h{14,54,80}.txt`: exp01_B with only the line
`hidden` changed (diff checked). The three were run in parallel (the machine has 12 logical
cores).

---

## Entry of 31/10/2026 — result of exp06 (neurons): little difference; 14 wins by the criterion

Times (three in parallel): 14 neurons 40 min, 54 → 52 min, 80 → 58 min.

**Walk-forward validation, scenario B (selection criterion):**

| Hidden neurons | RMSE (100 trainings) | without fold 1 | fold 1 only | paired difference vs 27 | p (paired t) |
|---|---|---|---|---|---|
| **14** | **38.37** ± 7.24 | 37.96 | 42.05 | −1.35 ± 7.71 | 0.079 |
| 27 (exp01) | 39.72 ± 9.51 | 38.31 | 52.36 | — | — |
| 54 | 38.65 ± 7.27 | 37.97 | 44.78 | −1.07 ± 5.64 | 0.058 |
| 80 | 39.63 ± 9.22 | 37.99 | 54.44 | −0.09 ± 8.16 | 0.915 |

(MAE: 26.08 / 27.26 / 26.40 / 27.22. Paired difference: same fold and same run, 100
pairs. The p-value uses the normal approximation of the t-test, which is adequate with n = 100.)

**Reading:**
1. **The number of neurons hardly matters in this range.** Without fold 1, the four
   configurations lie between 37.96 and 38.31.
2. **All of the difference comes from fold 1**, the one with the smallest training set (5,704 h, only Jan–Aug/2011), which is
   unstable: the standard deviation between runs there is 17–25. The smaller networks (14) and the larger ones with more
   smoothing (54) vary less in this fold; with 27 and 80, some runs fall into poor solutions.
3. The differences are **not statistically significant** at the 5% level (p from 0.06 to 0.92).

**Decision (by the rule fixed before running: lowest mean RMSE in the validation): 14 hidden
neurons.** It is also the most parsimonious configuration: half the parameters of exp01 (771 against
1,486) and faster training. It must be presented honestly: the gain is small and not
significant; what the choice brings concretely is **less instability in the folds with short
training sets** and a smaller model.

Final test, for the record only: 14 → 39.28; 27 → 39.65; 54 → 39.79; 80 → 39.46. It is the same
conclusion: small differences.

**Practice adopted from here on:** report, together with the mean RMSE, the paired difference against
the base and the p-value, so as not to treat as a gain a difference that may be only noise between
initializations.

**New base for the fine-tuning: exp01_B with `hidden = 14`.**

---

## Entry of 31/10/2026 — exp07: learning rate (base: 14 neurons)

Second step of the fine-tuning. Base: exp06_B_h14 (rate 0.10, momentum 0.90). Grid:
**0.02, 0.05 and 0.20**; 0.10 is already measured. Only the line `rate` changes (diff checked).
With momentum 0.9 the effective step is about 10 × the rate, so 0.20 may oscillate or diverge. If
that happens, it is a result to be recorded, not a failure. Same criterion: mean RMSE of the
walk-forward validation, accompanied by the paired difference against the base and the p-value.

---

## Entry of 31/10/2026 — result of exp07 (learning rate): 0.10 remains the best

Times: ~38 min each (three in parallel).

**Walk-forward validation, scenario B, 14 neurons, momentum 0.9:**

| Rate | RMSE (100) | MAE | without fold 1 | fold 1 | final training error | paired diff. vs 0.10 | p |
|---|---|---|---|---|---|---|---|
| 0.02 | 43.84 ± 8.88 | 30.42 | 43.94 | 42.99 | 0.000597 | +5.48 ± 3.50 | <0.001 |
| 0.05 | 39.18 ± 7.72 | 26.81 | 39.04 | 40.43 | 0.000441 | +0.81 ± 1.83 | <0.001 |
| **0.10 (base)** | **38.37** ± 7.24 | **26.08** | 37.96 | 42.05 | 0.000393 | — | — |
| 0.20 | 38.75 ± 7.54 | 26.42 | 37.99 | 45.58 | 0.000370 | +0.39 ± 2.02 | 0.057 |

**Reading:**
1. **Smaller rates are significantly worse** (0.02: +5.5; 0.05: +0.8; both p < 0.001).
   The final training error is larger: in 500 epochs, the network does not finish learning
   (underfitting for lack of steps).
2. **0.20 ties with 0.10** outside fold 1 (37.99 × 37.96) and is slightly worse in fold 1
   (more unstable with the short training set). The difference is not significant (p = 0.057).
3. The curve has a plateau between 0.10 and 0.20. **The 0.10 of the earlier project was already at the
   good point.**

**Decision: keep rate = 0.10.** The base remains exp06_B_h14.

Final test, for the record only: 0.02 → 45.02; 0.05 → 40.04; 0.10 → 39.28; 0.20 → 38.70.

---

## Entry of 31/10/2026 — exp08: momentum, with the effective step held constant

**Design caution:** with momentum m, the long-run effective gradient step is
approximately rate / (1 − m). At the base (rate 0.10; m 0.90) this gives 1.0. If only the momentum
changed, with the rate fixed, the effective step would change with it: m = 0 would give 0.1, which is the same
underfitting already seen with rate 0.02. The experiment would measure "smaller step" again, and not the
effect of the momentum.

**For this reason exp08 keeps the effective step at 1.0 and varies only the momentum:**

| | momentum | rate | effective step |
|---|---|---|---|
| exp08_B_m000 | 0.00 (classic backprop) | 1.00 | 1.0 |
| exp08_B_m050 | 0.50 | 0.50 | 1.0 |
| base (exp06_B_h14) | 0.90 | 0.10 | 1.0 |
| exp08_B_m095 | 0.95 | 0.05 | 1.0 |

Question answered: **does momentum help by itself** (by smoothing the trajectory), beyond
adjusting the step size? Same criterion: validation RMSE, paired difference and p-value.

---

## Entry of 31/10/2026 — result of exp08 (momentum with constant effective step): momentum does not matter

Times: ~38 min each (three in parallel).

**Walk-forward validation, scenario B, 14 neurons, effective step rate/(1 − m) = 1.0:**

| Momentum (rate) | RMSE (100) | MAE | without fold 1 | fold 1 | final training error | paired diff. vs base | p |
|---|---|---|---|---|---|---|---|
| 0 (1.00) | 38.47 ± 7.53 | 26.10 | 38.26 | 40.45 | 0.000395 | +0.11 ± 1.45 | 0.451 |
| 0.50 (0.50) | 38.41 ± 7.43 | 26.05 | 38.18 | 40.49 | 0.000393 | +0.05 ± 1.28 | 0.705 |
| **0.90 (0.10) base** | 38.37 ± 7.24 | 26.08 | 37.96 | 42.05 | 0.000393 | — | — |
| 0.95 (0.05) | 38.33 ± 7.19 | 26.12 | 37.87 | 42.42 | 0.000391 | −0.04 ± 1.19 | 0.762 |

**Reading: with the effective step fixed, the four configurations are indistinguishable** (differences
from 0.04 to 0.11, p from 0.45 to 0.76; even the training error is the same, 0.00039). In this problem,
with mini-batches of 16, **momentum works only as a rescaling of the learning
rate**. Classic backprop (m = 0) with rate 1.0 reaches the same place as momentum
0.9 with rate 0.1. This is the result expected from theory for gradients with little noise, and the
design with a constant effective step made it possible to isolate it. It also explains exp07: what
mattered there was the effective step, not the rate itself.

**Tie rule (made explicit now, consistent with the earlier decisions):** the
configuration with the lowest mean validation RMSE wins. **But if the difference to the base is smaller than
0.5 in RMSE and not significant (p > 0.05), the base is kept**, so as not to switch
configuration because of noise between initializations. Applied to the earlier steps, it changes nothing:
in exp06 the difference for 14 was −1.35 (outside the tie range, so 14 wins); in exp07 the base
won. Here, 0.95 has the lowest RMSE (−0.04), but it is a tie.

**Decision: keep momentum 0.90 and rate 0.10.** The base remains exp06_B_h14.

Final test, for the record only: 39.38 / 39.35 / 39.28 (base) / 39.26.

---

## Entry of 31/10/2026 — exp09: number of epochs

Last step of the coordinate fine-tuning. Base: exp06_B_h14 (500 epochs). Grid: **250, 1000
and 2000** epochs; only the line `epochs` changes. exp07 suggested that the training is not yet
exhausted at 500 epochs (the training error keeps falling with larger steps), so more
epochs may help. They may also overfit, because there is no early stopping on a
validation set. Fewer epochs test whether 500 is already beyond what is needed. The cost grows linearly
(2000 epochs ≈ 4 × the time).

---

## Entry of 31/10/2026 — result of exp09 (epochs): 500 remains the best; a finding about the training set size

Times: 250 → 19 min; 1000 → 61 min; 2000 → 115 min (three in parallel).

**Walk-forward validation, scenario B, 14 neurons, rate 0.10, momentum 0.90:**

| Epochs | RMSE (100) | MAE | without fold 1 | fold 1 | final training error | paired diff. vs 500 | p |
|---|---|---|---|---|---|---|---|
| 250 | 39.40 ± 7.97 | 26.96 | 39.33 | 40.04 | 0.000447 | +1.03 ± 2.32 | <0.001 |
| **500 (base)** | **38.37** ± 7.24 | **26.08** | 37.96 | 42.05 | 0.000393 | — | — |
| 1000 | 38.82 ± 7.78 | 26.34 | 37.94 | 46.79 | 0.000361 | +0.46 ± 2.62 | 0.082 |
| 2000 | 39.16 ± 8.35 | 26.57 | 37.82 | 51.26 | 0.000335 | +0.79 ± 4.24 | 0.061 |

**Decision (lowest-RMSE rule + tie rule): keep 500 epochs.** 250 is significantly
worse; 1000 falls in the tie range (+0.46, p = 0.08); 2000 is worse (+0.79).

**Finding: the ideal number of epochs depends on the size of the training set.**
- in **fold 1** (5,704 h, the smallest training set), more epochs clearly **overfit**:
  RMSE 40.0 → 42.1 → 46.8 → 51.3 (250 → 2000 epochs);
- in the folds with a large training set, more epochs **help a little**. E.g.: fold 8, 43.5 → 41.5 → 40.8 →
  40.0; without fold 1, the RMSE falls continuously: 39.33 → 37.96 → 37.94 → 37.82;
- the training error keeps falling up to 2000 epochs (final models: 0.000326 at 250 →
  0.000259 at 2000), without stabilizing.

With a fixed number of epochs, the optimal value is a compromise between small folds (which call for
fewer) and large ones (which call for more). 500 is that compromise on average.

**Consequence (justified by the validation, not by the final test):** the natural improvement would be
**early stopping**: setting aside the end of each fold's training set as internal
validation and stopping when the error on it stops falling, so that each network trains as much as needed
for its size. It is recorded as a candidate improvement. The fact that exp09 with 2000 epochs
does better in the final test (38.38 × 39.28, final models trained with the largest set) is
consistent with this finding, but, by the rule, it does not enter the decision.

Final test, for the record only: 250 → 40.47; 500 → 39.28; 1000 → 38.99; 2000 → 38.38.

---

## Entry of 31/10/2026 — end of the coordinate fine-tuning: chosen configuration

| Hyperparameter | Initial value (exp01_B) | Tested | Chosen |
|---|---|---|---|
| Hidden neurons | 27 | 14, 54, 80 | **14** (exp06) |
| Learning rate | 0.10 | 0.02, 0.05, 0.20 | **0.10** (exp07) |
| Momentum (fixed effective step) | 0.90 | 0, 0.50, 0.95 | **0.90** (exp08) |
| Epochs | 500 | 250, 1000, 2000 | **500** (exp09) |

**Chosen configuration = exp06_B_h14:** MLP 53-14-1, sigmoid, rate 0.10, momentum 0.90,
batch 16, 500 epochs, level target. Validation: RMSE **38.37** ± 7.24 (exp01_B: 39.72 ± 9.51).

**Overall reading of the fine-tuning:** the hyperparameters inherited from the earlier project were already
close to the optimum. The only change, from 27 to 14 neurons, gains little on average (−1.35, p =
0.08) and comes mainly from greater stability in the fold with the short training set. **Performance is limited
by the formulation of the problem (inputs, target, growth of the system), and not by the
hyperparameters of the network.** It is a useful conclusion for the project and for the article.

**Next step: confirm the configuration in the Xin protocol** (exp10_B_xin: exp01_B_xin with
`hidden = 14`), also by the validation, and then compare with N-BEATS.

---

## Entry of 31/10/2026 — exp10: chosen configuration in the Xin protocol (confirmation)

Time: 12 min. Configuration: exp01_B_xin with `hidden = 14` (topology 52-14-1).

**Walk-forward validation, Xin protocol:** RMSE **36.56** ± 6.48 (exp01_B_xin, 27 hidden:
37.05 ± 6.74). Paired difference −0.49 ± 4.46, p = 0.28; without fold 1, 36.46 × 36.98.
**Confirmed:** the 14-neuron configuration is not worse in the Xin protocol. The gain has the same
direction as in the standard protocol, but here it is within the tie range (< 0.5 and not significant). This is
consistent with the conclusion of the fine-tuning: the hyperparameters change the result very little.

**Final test, Xin protocol (all of 2012 without 10–16/12, 8,438 h) — comparison with the literature:**

| Model | RMSE | MAE |
|---|---|---|
| **MLP 52-14-1 (exp10, chosen configuration), average of 10 models** | **71.17** | **43.79** |
| MLP 52-27-1 (exp01, before the fine-tuning) | 72.00 | 44.66 |
| N-BEATS (Xin, 2026) | 75.88 | 51.33 |
| Random Forest (Xin, 2026) | 88.21 | 52.70 |
| XGBoost (Xin, 2026) | 89.13 | 51.79 |

**Main result so far: the MLP chosen by the validation beats the best model of the
reference article in its own protocol: −4.71 in RMSE (−6.2%) and −7.54 in MAE (−14.7%).**
The individual models also beat it on average (72.69 ± 3.66).

The prediction ceiling is still there: largest prediction of 643, and the hours above 732 with an RMSE of 248.9.
Without them, the RMSE is 58.0. The margin that exp04 showed (predicting the change) remains the largest
opportunity, but the validation does not recognize it (see the exp04 and exp05 entries).

---

## Entry of 02/11/2026 — exp11: early stopping (the configuration is NOT closed)

**User's decision:** test early stopping and, afterwards, keep looking for
alternatives (other types of network), instead of closing the configuration now. The week of
10–16/12 remains blind.

**Why:** exp09 showed that the ideal number of epochs depends on the size of the training set
(250 → 39.40; 500 → 38.37; 1000 → 38.82; 2000 → 39.16). A fixed number of epochs is a
compromise between folds with a short training set (which call for fewer epochs) and a long one. Early stopping
lets each training find its own point.

**How it was implemented (without changing the original MLP class):**
- `mlp.train_with_stopping`: at each epoch (the same as in `MLP.train`) it measures the error on a
  MONITOR. It stops after `patience` epochs without improvement and returns to the weights of the best epoch.
- The monitor is the **last 10% of the hours of each fold's training set** (the most recent ones). They are never
  hours of the validation or of the final test: the walk-forward remains blind.
- `03_train_network.train_network`: a single training function, used in the validation, in the final models and
  in `04_final_validation.py`, so that the final validation reproduces the same procedure.
- New parameters: `early_stopping` (no | weights | epochs), `patience` (100) and `monitor_frac` (0.10).
  `epochs` becomes only the ceiling (2000). New field `best_epoch` in runs.csv.
- With `early_stopping = no`, the code path is identical to the earlier one, so exp01 to exp10 remain
  reproducible.

**The two modes (Goodfellow, Bengio and Courville, *Deep Learning*, 2016, section 7.8):**
- `weights` (alg. 7.1): keeps the network trained on the initial 90%, with the weights of the best epoch.
  Cost: it gives up precisely the most recent hours, which carry the growth in demand.
- `epochs` (alg. 7.2): uses the monitor only to find the best epoch and then trains again,
  with the same seed, on 100% of the training set up to that epoch. Cost: two trainings per run.

Base for comparison: exp06_B_h14 (validation 38.37 ± 7.24). The same rule as always: the choice is made
by the validation. A tie (< 0.5 and p > 0.05) keeps the base, which is simpler.

---

## Entry of 02/11/2026 — exp12: committee of experts by day type

**User's decision:** after early stopping, test network type no. 1 on the list of
alternatives, the committee of experts. With these results the next step will be decided.

**List of alternatives presented to the user (by expected gain):**
1. committee of experts;
2. deep MLP (two hidden layers);
3. Jordan (recurrent network that feeds back the output);
4. RBF;
5. ELM;
6. 1D CNN / TCN;
7. LSTM / GRU;
8. N-BEATS / Transformer (discarded: it is the benchmark itself and is excessive for 17 thousand hours).

Caveat recorded: no network type removes the ceiling of the sigmoid output with a level target; that
depends on the target (exp04).

**Why:** the demand profile differs greatly between the two day types (EDA). Working days have
two peaks, from commuting to and from work; weekends and holidays have a single peak, in the afternoon. A
single network of 14 neurons has to learn both profiles at the same time. In the committee, each
expert learns its own.

**How it was implemented:**
- Class `Committee` and function `train_model` in `03_train_network.py`, also used by `04`.
- New parameter: `experts` (no | working_day).
- Each expert is an MLP 53-14-1, trained only on the hours of its day type, in time
  order. The expert for non-working days uses seed + 500.
- The same normalization for both experts: Scale fitted on the whole training set of the fold.
- The column `working_day` chooses the expert. It comes from the calendar, so it is available at the
  time of prediction.
- With `experts = no`, the code path is identical to the earlier one.
- Base for comparison: exp06_B_h14. Runs in parallel with exp11 (the two are independent).

---

## Entry of 02/11/2026 — results of exp12 (experts) and of exp11 `weights` mode

Paired comparison against the base exp06_B_h14 (same fold and run, n = 100; validation
RMSE 38.37 ± 7.24, MAE 26.08 ± 5.43).

**exp12 — committee of experts (working day × non-working day):** validation RMSE 38.67. Paired
difference +0.31 ± 3.45 (p = 0.38); MAE +0.16 (p = 0.58). **Tie → the base is kept**, which is
simpler (one network, 771 parameters, against two).

RMSE by fold, base × experts:

| Fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Base | 42.05 | 30.12 | 25.51 | 31.81 | 36.49 | 47.26 | 41.74 | 41.53 | 43.57 | 43.58 |
| Experts | 38.69 | 32.68 | 27.00 | 32.63 | 36.27 | 50.23 | 42.82 | 40.36 | 42.96 | 43.08 |

Reading: the committee helps in fold 1 (short and unstable training set) and is worse in folds 2, 3 and 6. Each
expert sees less data (the one for non-working days, only ~31% of the hours), and the single network already separates
the two profiles through the `working_day` input combined with the hour, in addition to the 24 h and 168 h lags.
Final test, for the record only: 41.85 / 27.40 (base: 39.28).

**exp11 `weights` mode — early stopping with the weights of the best epoch:** validation RMSE 43.79
± 8.74. Paired difference **+5.42 ± 5.16 (p < 0.0001)**; MAE +4.24 (p < 0.0001). **Clearly
worse; discarded.** Mean best epoch 539 (min. 21, max. 1344), very close to the 500 fixed epochs
of the base: the fixed number was already close to the average optimum. The deterioration comes from the final network not using the
most recent hours of the training set (the 10% of the monitor), and it is worse in the folds in which demand is
changing (fold 4: 31.81 → 45.01; fold 7: 41.74 → 52.31). It is direct evidence, useful for the
article, that **in series with a trend the most recent data are worth more than a stopping
criterion**. That is why the `epochs` mode (which retrains on 100%) is the fair test; it is still running.
Final test, for the record only: 40.89 / 26.96.

---

## Entry of 02/11/2026 — result of exp11 `epochs` mode and conclusion on early stopping

**exp11 `epochs` mode** (finds the best epoch on the monitor and retrains on 100% of the training set up to it):
validation RMSE 39.07 ± 7.94. Paired difference against the base exp06_B_h14 **+0.70 ± 2.52
(p = 0.005)**; MAE +0.57 (p = 0.006). **Slightly worse, and the difference is significant:
discarded.** Time: 211 min of validation training, against 35 for the base (six times more).

RMSE by fold, base × `epochs`, with the mean best epoch on the monitor:

| Fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Base (500 ep.) | 42.05 | 30.12 | 25.51 | 31.81 | 36.49 | 47.26 | 41.74 | 41.53 | 43.57 | 43.58 |
| `epochs` | 43.80 | 30.01 | 25.41 | 31.27 | 39.07 | 47.47 | 45.48 | 41.11 | 43.73 | 43.34 |
| Best epoch | 648 | 490 | 365 | 431 | 255 | 819 | 269 | 713 | 881 | 519 |

Reading: in 7 of the 10 folds it gives practically the same result as the base. It loses in folds 5 and 7,
precisely those in which the monitor indicated few epochs (255 and 269). The monitor is the most
recent hours of the training set; when they belong to a period of change in demand, the error on them
rises early and the stopping interrupts a training that would still be useful. Final test, for the record only:
39.58 / 26.43 (base 39.28 / 26.02).

**Conclusion on early stopping (for the project and the article):**
1. The mean best epoch found by the monitor (539) confirms that the 500 fixed epochs, chosen
   in exp09, were already close to the optimum.
2. The `weights` mode loses a lot (+5.42) because it discards the most recent hours of the training set.
3. The `epochs` mode recovers those hours, but the monitor chooses the stopping point poorly when the
   end of the training set is in a different regime. It loses little (+0.70) and costs six times more.
4. **The base is kept: MLP 53-14-1, with 500 fixed epochs.** In a series with a trend, a
   fixed number of epochs validated by the walk-forward works better than classic early
   stopping.

---


## Entry of 02/11/2026 — exp13: deep MLP (two hidden layers)

**User's decision:** move on to type no. 2 on the list, the deep MLP, keeping all results.

**Why:** the MLP benchmarks in the literature use two or three hidden layers (128-64,
64-32-16). A second layer may better combine the interactions between hour, weather, day type
and lags, which today a single layer of 14 neurons has to represent.

**How it was implemented (mlp.py, class MLP2, inheriting from the original MLP without changing it):**
- Topology inputs → `hidden` → `hidden2` → 1, with sigmoid in all layers.
- Xavier initialization in each layer; backprop with momentum and the same mini-batches.
- `train` and `squared_error` are inherited from the MLP without change.
- Deltas: δ3 = (a3 − y)·a3(1 − a3); δ2 = (δ3·W3ᵀ)·a2(1 − a2); δ1 = (δ2·W2ᵀ)·a1(1 − a1).
- **Backprop checked against the numerical gradient** (central differences) on all weights:
  relative error < 1e-8. The test is in `gradient_check.py`, in the project.
- New parameter `hidden2` (0 = a single layer, which is the previous behaviour). The report
  records the hidden layer as "28-14", and the overview shows the topology 53-28-14-1.
- Early stopping now copies the weights through the network's `WEIGHTS` list, which works for
  both variants.

**Grid (everything else is the same as the baseline exp06_B_h14: rate 0.10, momentum 0.90, batch 16, 500 epochs):**
- 53-14-7-1: 869 weights, similar size to the baseline (771). Isolates the effect of depth.
- 53-28-14-1: 1,933 weights. More capacity.

The two run in parallel.

---

## Entry of 02/11/2026 — results of exp13 (deep MLP)

Paired comparison against the baseline exp06_B_h14 (53-14-1, validation RMSE 38.37 ± 7.24, MAE 26.08).

| Topology | Weights | Validation RMSE | Paired RMSE diff. | p | MAE diff. | Without fold 1 | Final test (RMSE / MAE) |
|---|---|---|---|---|---|---|---|
| 53-14-1 (baseline) | 771 | 38.37 ± 7.24 | — | — | — | — | 39.28 / 26.02 |
| 53-14-7-1 | 869 | 37.98 ± 7.81 | −0.39 ± 3.31 | 0.24 | −0.28 (p = 0.32) | −0.60 | 39.46 / 25.80 |
| 53-28-14-1 | 1,933 | 38.91 ± 8.55 | +0.54 ± 4.84 | 0.26 | +0.53 (p = 0.20) | −0.26 | 39.33 / 25.85 |

RMSE per fold:

| Fold | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 42.05 | 30.12 | 25.51 | 31.81 | 36.49 | 47.26 | 41.74 | 41.53 | 43.57 | 43.58 |
| 53-14-7-1 | 43.55 | 29.42 | 24.99 | 31.93 | 35.86 | 46.34 | 41.14 | 39.98 | 43.28 | 43.26 |
| 53-28-14-1 | 49.78 | 29.27 | 25.34 | 32.07 | 36.42 | 46.28 | 41.80 | 39.88 | 45.43 | 42.80 |

**Decision: tie in both cases → the baseline is kept**, as it is simpler (rule: difference
< 0.5 and p > 0.05).

**Reading:**
- The 53-14-7-1 is the best validation mean of the whole scenario B so far (37.98) and is better than
  the baseline in 8 of the 10 folds. But the gain is small (−0.39) and not significant; by the sign test
  over the folds, 8 of 10 gives p ≈ 0.11.
- The larger network (53-28-14-1) suffers in fold 1, with short training (49.78): it is too much
  capacity for little data, the same pattern seen in exp06 with 54 and 80 neurons. In the folds with
  long training, it ties with the 14-7.
- On the final test, the three are practically equal (39.28 to 39.46).
- **Cost:** 171 and 192 min of validation training, against 35 min for the baseline. The measurement
  was taken with the two running in parallel, so part of this is competition for the CPU.
- This reinforces the conclusion of the fine-tuning: **changing the network architecture (depth,
  experts, early stopping) moves the RMSE by less than 1 bike/hour**. The limit lies in the
  formulation of the problem (inputs, target and growth of the system), not in the type of MLP.
- The 53-14-7-1 is recorded as an **alternative candidate**. If a future experiment changes the
  formulation (for example the target), it is worth testing it together with the baseline.

---

## Entry of 03/11/2026 — exp14: ELM and RBF (closed-form networks, comparison for the article)

**User's decision:** continue the list of network types with the RBF and the ELM, as a quick
comparison for the article. The change of formulation (recommended) and the closure were left for later.

**What they are (new file `closed_form.py`):** in both, the hidden layer is FIXED and only the LINEAR
output is fitted, in a single regularized least-squares (ridge) computation:
β = (AᵀA + λI)⁻¹AᵀY, with A = [H | 1]. There is no backpropagation, epochs, rate, momentum or batch;
training takes fractions of a second.
- **ELM** (Huang, Zhu and Siew, 2006): sigmoid hidden layer with random weights and biases in [−1, 1],
  drawn from the seed and never adjusted.
- **RBF** (Broomhead and Lowe, 1988): hidden layer of Gaussians, with centres by k-means (k-means++
  initialization, up to 50 Lloyd iterations) over the training inputs of the fold.

They use the same interface as the MLP (`train`, `forward`), so they enter the same walk-forward,
with the same per-fold normalization, the same seeds, references and metrics. New values of
`network`: elm and rbf (they require `output_activation = linear`). New parameter `ridge` (λ).
Early stopping and the committee remain restricted to the MLP.

**Recorded incident — RBF width:** the first version used Haykin's common width,
σ = d_max/√(2k). In a 2-fold test with 200 centres the RBF predicted a constant (R² ≈ 0,
RMSE 136 and 244). In 53 dimensions this width is too narrow and almost all Gaussians
give ~0. Replaced by the P-nearest-neighbours heuristic of Moody and Darken (1989), with P = 2: each
centre has a width equal to the RMS distance to its 2 nearest centres. With it, the same test gave
RMSE 59.50 with 1000 centres. The negative result is also worth reporting in the article: width
heuristics designed for few dimensions do not transfer.

**Quick tests (2 folds, only to check the code):** the ELM with 1000 neurons and
λ = 0.001 gave RMSE 50.71, with large variation between seeds (fold 1: 67.8 to 90.8), a sign of
insufficient regularization. The RBF did badly in fold 2 (113 to 149): the Gaussians are local and do
not extrapolate to the higher demand level.

**Grid (8 experiments, selection by walk-forward validation):**
- ELM: 500 and 2000 neurons × λ = 0.001 and 1;
- RBF: 200 and 1000 centres × λ = 0.001 and 1.

The grid is necessary because, in these networks, the number of neurons and λ play the role that the
architecture and the epochs play in the MLP (Huang et al., 2012, choose λ by validation). Comparison
baseline: exp06_B_h14, MLP 53-14-1.

---

## Entry of 03/11/2026 — ELM results (exp14) and incident in the RBF queue

**Incident:** the two queues of the grid were launched in a single shell command. The `cd` to the
project folder applied only to the first queue (ELM); the second (RBF) did not find the `logs/` folder
and executed nothing. No file was written outside the project (checked). The RBF was relaunched
right afterwards, in the correct folder. The ELM results are not affected.

**ELM — walk-forward validation (100 training runs) against the MLP 53-14-1 (38.37):**

| Config. | Validation RMSE | MAE | Paired diff. | p | Final test (RMSE / MAE) | Time (min) |
|---|---|---|---|---|---|---|
| ELM 500, λ = 0.001 | 53.93 ± 9.54 | 38.74 | +15.57 | < 0.0001 | 55.58 / 38.96 | 0.9 |
| ELM 500, λ = 1 | 53.68 ± 9.55 | 38.48 | +15.32 | < 0.0001 | 55.77 / 39.02 | 0.9 |
| ELM 2000, λ = 0.001 | 53.93 ± 15.10 | 38.95 | +15.56 | < 0.0001 | 45.73 / 31.52 | 3.9 |
| **ELM 2000, λ = 1** (best on validation) | **50.35 ± 11.75** | **36.09** | **+11.98** | < 0.0001 | 45.95 / 31.61 | 3.8 |
| MLP 53-14-1 (baseline) | 38.37 ± 7.24 | 26.08 | — | — | 39.28 / 26.02 | 35 |

Mean RMSE per fold (1 to 10), ELM 2000 with λ = 1: 70, 39, 39, 44, 45, 63, 48, 48, 56, 52
(baseline: 42, 30, 26, 32, 36, 47, 42, 42, 44, 44).

**Reading:**
- The ELM is **much worse than the MLP** (+12 in validation RMSE), but it is **~10 times faster** and
  still comfortably beats the two naive references.
- With 2000 neurons, regularization matters: λ = 1 reduces the RMSE and the variance between seeds
  (standard deviation from 15.10 to 11.75), above all in fold 1, with short training (89 to 70). With
  500 neurons, λ changes almost nothing (the problem there is capacity, not overfitting).
- Interpretation for the article: the ELM uses RANDOM projections of the inputs. To obtain good
  combinations of hour × day type × weather it needs many neurons, and even then it does not reach
  the representations that backprop fits. This **justifies training the hidden layer**: with 771
  weights, all fitted, the MLP beats the ELM with 2001 output weights and 108 thousand random ones.

---

## Entry of 03/11/2026 — RBF results (exp14) and conclusion of the architecture comparison

The RBF grid ran without errors (0 tracebacks in the 4 logs).

**RBF — walk-forward validation against the MLP 53-14-1 (38.37):**

| Config. | Validation RMSE | MAE | Paired diff. | p | Final test (RMSE / MAE) | Time (min) |
|---|---|---|---|---|---|---|
| RBF 200, λ = 0.001 | 69.29 ± 19.78 | 45.50 | +30.92 | < 0.0001 | 77.52 / 52.05 | 6.8 |
| RBF 200, λ = 1 | 72.63 ± 20.92 | 47.46 | +34.27 | < 0.0001 | 81.08 / 54.06 | 6.9 |
| **RBF 1000, λ = 0.001** (best on validation) | **53.49 ± 13.08** | **34.77** | **+15.13** | < 0.0001 | 59.32 / 38.85 | 20.8 |
| RBF 1000, λ = 1 | 59.76 ± 15.65 | 38.31 | +21.40 | < 0.0001 | 68.83 / 44.30 | 20.4 |

Mean RMSE per fold (1 to 10), RBF 1000 with λ = 0.001: 47, 34, 33, 47, 63, 76, 52, 61, 65, 57
(MLP baseline: 42, 30, 26, 32, 36, 47, 42, 42, 44, 44).

**Reading:**
- The RBF is also much worse than the MLP (+15 in RMSE), but it improves considerably with more
  centres (200 → 1000: from 69 to 53).
- In the RBF, unlike the ELM, more regularization makes things WORSE: the Gaussians are already local
  and smooth, and λ = 1 only flattens the responses.
- **The per-fold pattern is the signature of locality.** In the early folds (training in 2011,
  validation still at the same demand level) the RBF stays close to the MLP (fold 3: 33 × 26). In the
  folds of summer 2012 (5 and 6), when demand rises to levels that training has hardly seen, it
  shoots up (63 and 76 × 36 and 47). A Gaussian responds only near its centres: new inputs (higher
  demand lags) fall into regions without a centre, and the output falls back towards the mean. The
  MLP's sigmoid extrapolates monotonically and suffers less.
- The MAE of the RBF 1000 (34.77) is lower than that of the best ELM (36.09), but the RMSE is higher
  (53.49 × 50.35): the RBF gets the typical hours more right and misses the peak hours badly.

**Summary table of the architectures, all in scenario B, standard protocol and the same walk-forward
(for the article):**

| Network | Hidden-layer training | Best configuration | Validation RMSE | Final test (RMSE / MAE) |
|---|---|---|---|---|
| **MLP 1 hidden** | backprop | 53-14-1 | **38.37** | **39.28 / 26.02** |
| MLP 2 hidden | backprop | 53-14-7-1 | 37.98 (tie) | 39.46 / 25.80 |
| Committee of 2 MLPs | backprop | 2 × 53-14-1 | 38.67 (tie) | 41.85 / 27.40 |
| MLP + early stopping | backprop | `epochs` mode | 39.07 (worse) | 39.58 / 26.43 |
| MLP with linear output | backprop | 53-27-1 (exp02) | 40.00 | (see overview) |
| Elman | backprop | 53-27-1 (exp03) | 49.37 | (see overview) |
| ELM | random, fixed | 2000 neurons, λ = 1 | 50.35 | 45.95 / 31.61 |
| RBF | k-means, fixed | 1000 centres, λ = 0.001 | 53.49 | 59.32 / 38.85 |

**Conclusion of the comparison:** the MLP with one hidden layer, small (14 neurons) and trained by
backprop remains the choice. Variants of the MLP tie with it; networks with a fixed hidden layer
(ELM and RBF) lose by 12 to 15 bikes/hour; the recurrent one (Elman) loses by 11. The RBF
shows, in an almost textbook way, the problem of extrapolation in a growing series.

Complement to the summary table above (values taken from overview.txt): final test (RMSE / MAE)
of the MLP with linear output (exp02_B) = 38.85 / 25.59; of the Elman (exp03_B) = 42.72 / 29.01.

---

## Entry of 03/11/2026 — exp15: target relative to the recent level (change of formulation)

**User's decision:** after the architecture comparison, "try a little more", following the
recommendation to attack the formulation rather than the network.

**Context recorded in the conversation (for the article):** the user pointed out that the simplest
network, the first one, is the best. This agrees with the forecasting literature: in the M3 and M4
competitions (Makridakis et al.), simple, well-calibrated methods tied with or beat complex methods.

**Why:** the remaining weak point is the growth in demand. In the Xin protocol, the hours
above 732 have an RMSE of 249 because of the sigmoid ceiling. exp04 (change relative to the SAME
HOUR 168 h earlier) was the best on the Xin final test (61.86), but lost on validation. The
hypothesis is that the base of a single isolated hour is noisy: rain or a holiday in the previous
week distort the forecast.

**What changes:** the target becomes r = log(1 + cnt) − log(1 + m), where m is the **mean cnt of the
168 preceding hours**.
- m is computed from hour.csv by the clock (`src/data.recent_mean`); missing hours are left out of
  the mean.
- The window ends 1 h before the predicted hour, so m is known at forecast time (scenario B already
  uses the 1 h lag). There is no leakage.
- To return to bikes: cnt = (1 + m)·eʳ − 1.
- **m is NOT a network input.** The 53 (Xin: 52) inputs remain the same; m only defines the target.
  This way the comparison isolates the effect of the target.
- It is the same idea as the local per-window normalization that models such as N-BEATS use
  internally.

**Implementation:**
- `Scale.fit(X, y, B)`: X for the Z-score, B (the base) for the target.
- `target_bases()` returns B = X (level and change, behaviour identical to before) or B = m.
- Applied in 03 (folds and final models) and in 04 (final validation).
- New value `target = relative_168h`.

**Checks:**
- m matches the manual calculation in 3 hours (start, middle and end of the series). In the hours
  with missing data, the window has 161 and 167 hours instead of 168.
- The round trip target → inverse returns cnt with a maximum error of 1e-12.
- Raw target: mean −0.55, standard deviation 1.33, from −5.00 to 1.52. The variation over the day
  remains in the target; what is removed is the level of the system.

**Experiments (chosen configuration: MLP 53-14-1 / 52-14-1, everything else the same):**
- exp15_B_rel: standard protocol, baseline exp06_B_h14.
- exp15_B_xin_rel: Xin protocol, baseline exp10_B_xin.

**Rule fixed BEFORE seeing the results:** the validation of each protocol decides, as always.
A tie or a loss keeps the level target. In that case, the conclusion is that the network does not
extrapolate the growth and that this limitation is not visible through validation.

---

## exp15 — results of the target relative to the 168 h mean: discarded in both protocols

Both ran to the end, without any Traceback in the logs. The comparison is paired (same fold and
same run, n = 100).

**Walk-forward validation (what decides):**

| Experiment | RMSE | MAE | Baseline | Baseline RMSE | Difference | p | Folds won |
|---|---|---|---|---|---|---|---|
| exp15_B_rel | 53.55 ± 15.28 | 35.96 | exp06_B_h14 | 38.37 | +15.19 | 5e-30 | 0 of 10 |
| exp15_B_xin_rel | 49.37 ± 9.95 | 32.76 | exp10_B_xin | 36.56 | +12.81 | 1e-54 | 0 of 10 |

In the standard protocol, fold 1 (the one with the shortest training) reached an RMSE of 74.18, with a
standard deviation of 27.90 across runs, against 42.1 for the baseline. In other words, training
became unstable.

**Decision (rule fixed beforehand):** clear loss in both protocols. **The level target is kept.**

**Final test** (for the record only; it does not change the decision):

| Experiment | RMSE | MAE | R² |
|---|---|---|---|
| exp15_B_rel | 49.22 | 32.05 | 0.949 |
| exp06_B_h14 (baseline) | 39.28 | 26.07 | 0.967 |
| exp15_B_xin_rel | 95.59 | 69.75 | 0.792 |
| exp10_B_xin (baseline) | 71.17 | 43.79 | 0.885 |

**Error by demand band on the final test** (RMSE / bias = mean of predicted − actual):

| cnt band | n (standard) | exp15_B_rel | exp06_B_h14 | n (Xin) | exp15_B_xin_rel | exp10_B_xin |
|---|---|---|---|---|---|---|
| < 100 | 787 | 17.0 / +1.3 | 21.5 / +11.5 | 2792 | 36.6 / +19.6 | 17.8 / +1.5 |
| 100–400 | 1075 | 51.8 / +0.1 | 38.9 / +4.0 | 3927 | 108.2 / +85.4 | 41.8 / −19.4 |
| 400–732 | 403 | 73.5 / −5.3 | 49.9 / −15.7 | 1472 | 126.2 / +92.5 | 116.0 / −103.0 |
| ≥ 732 | 84 | 68.7 / +13.1 | 86.6 / −71.2 | 247 | 126.7 / +95.9 | 248.2 / −243.7 |

**Reading, which applies to the article:**
- **The relative target solves the problem it was designed for.** Above 732 rentals, the bias of the
  baseline (−71 in the standard protocol and −244 in Xin, an effect of the sigmoid ceiling) practically
  disappears or changes sign. The RMSE of these hours falls from 86.6 to 68.7 in the standard protocol
  and from 248 to 127 in Xin. The network is no longer stuck at the training maximum.
- **The cost appears everywhere else.** The error is learned on a logarithmic scale and undone by
  multiplying by (1 + m). Thus, a small error in r becomes a large error in bikes precisely in the
  common hours of medium and high demand. Moreover, the MSE in log minimizes the relative error, not
  the absolute error that the RMSE measures.
- **In Xin, there is a positive bias of +65 over the whole year 2012.** The network learned in 2011 an
  "hour / week level" relation that does not hold in the following year, and the log error is
  amplified by the level, which is higher in 2012.
- **Conclusion:** changing the form of the target trades one error for another. There was no net gain.
  The extrapolation limitation of the MLP with sigmoid output remains a known limitation, to be
  discussed in the work, and not something this formulation solves.
- This reinforces the observation from exp14: **the formulation of the problem and the scale of the
  error matter more than the architecture.** The simplest configuration (exp06_B_h14, MLP 53-14-1,
  level target) remains the chosen one.

Files: `results_exp15_B_rel/`, `results_exp15_B_xin_rel/`, `logs/exp15_*.log`.

---

## exp16 — target range: headroom under the sigmoid ceiling (network exp06_B_h14 with no other changes)

**Context:** the user asked to go back to the network that worked best (MLP 53-14-1, level target) and
to test targeted changes to it. The first is the target range.

**Why:** the min-max maps the largest training cnt to 0.9. The sigmoid output goes at most to 1.0,
so the network never predicts more than lo + (1 − 0.1)/(0.9 − 0.1)·(hi − lo), about 1.125 times the
training maximum. Checked in the data:
- **Standard protocol:** training maximum 977, ceiling 1099; 0 of the 2349 hours of the final test
  exceed it.
- **Xin protocol:** training maximum (2011) 651, ceiling **732**; **245 of the 8438** hours of 2012
  exceed it (and 467 exceed 651). This is the origin of the RMSE of 248 and the bias of −244 in the
  hours above 732 (exp15).
- In the early folds of the walk-forward, which train on only part of 2011, the ceiling is also low.

**What changes:** a single new parameter, `target_max`. With `auto` (the default) it takes the value
from scale.txt (0.9), and all previous experiments remain identical. Values tested:
- 0.7: ceiling of 1.5 times the training maximum (Xin: 976);
- 0.6: ceiling of 1.8 times (Xin: 1171).

The target_min of 0.1 is kept. The expected price is the loss of resolution: the same range of
bikes occupies a smaller stretch of the sigmoid.

**Implementation:** `params.py` (key `target_max`), `03_train_network.target_max()` used in 03
(folds and final models) and in 04 (final validation), and the label in the overview (for example,
"level/0.6").

**Checks:**
- The predictable ceiling is 732 with `auto`, 1171 with 0.6 and 976 with 0.7 (computed by the Scale
  itself).
- The round trip of the target is exact (error of 1e-13).
- Quick test (Xin, 2 folds, 20 epochs): runs without error and already predicts 733, above the old
  ceiling.

**Experiments:** exp16_B_tmax06, exp16_B_tmax07 (baseline exp06_B_h14), exp16_B_xin_tmax06 and
exp16_B_xin_tmax07 (baseline exp10_B_xin).

**Rule fixed BEFORE the results:**
- The walk-forward validation of each protocol decides, in a paired comparison with the baseline.
- If both values win, the one with the lower validation RMSE is kept. A tie (difference < 0.5 or
  p > 0.05) or a loss keeps 0.9.
- Recorded expectation: gain in Xin; in the standard protocol, neutral or a slight loss.

---

## exp16 — results of the target range: 0.9 is kept (and the ceiling hypothesis was wrong)

All four ran to the end, without any Traceback. The comparison is paired with the baseline (same fold
and same run, n = 100).

**Walk-forward validation (what decides):**

| Experiment | RMSE | Difference | p | MAE | MAE difference | p | Folds won |
|---|---|---|---|---|---|---|---|
| exp06_B_h14 (baseline) | 38.37 | — | — | 26.08 | — | — | — |
| exp16_B_tmax07 | 38.55 | +0.19 | 0.21 | 26.45 | +0.38 | 0.0004 | 3 of 10 |
| exp16_B_tmax06 | 39.27 | +0.91 | 9e-06 | 27.11 | +1.03 | 8e-11 | 2 of 10 |
| exp10_B_xin (baseline) | 36.56 | — | — | 25.24 | — | — | — |
| exp16_B_xin_tmax07 | 37.92 | +1.36 | 1e-13 | 26.43 | +1.19 | 9e-18 | 1 of 10 |
| exp16_B_xin_tmax06 | 38.96 | +2.40 | 4e-35 | 27.37 | +2.13 | 2e-44 | 0 of 10 |

**Decision (rule fixed beforehand):**
- Standard protocol: 0.7 ties on RMSE (and loses on MAE); 0.6 loses.
- Xin protocol: both lose.
- **target_max = 0.9 is kept.** The trend is monotonic: the smaller the target_max, the worse.

**Final test** (for the record only; RMSE / bias by cnt band):

| Experiment | RMSE | MAE | Largest prediction | 400–732 | ≥ 732 |
|---|---|---|---|---|---|
| exp06_B_h14 | 39.28 | 26.07 | 882 | 49.9 / −15.7 | 86.6 / −71.2 |
| exp16_B_tmax07 | 39.51 | 26.35 | 900 | 51.0 / −19.3 | 84.6 / −67.2 |
| exp16_B_tmax06 | 40.07 | 26.85 | 906 | 52.1 / −21.7 | 83.8 / −66.4 |
| exp10_B_xin | 71.17 | 43.79 | **643** | 116.0 / −103.0 | 248.2 / −243.7 |
| exp16_B_xin_tmax07 | 68.49 | 42.73 | 667 | 111.1 / −97.7 | 234.7 / −229.2 |
| exp16_B_xin_tmax06 | 67.20 | 42.38 | 682 | 109.8 / −96.2 | 224.5 / −218.4 |

**Reading, which applies to the article (important finding):**
- **The sigmoid ceiling hypothesis was wrong.** In Xin, the baseline never predicted more than 643,
  BELOW the ceiling of 732. The output was not saturated. With the headroom, the largest prediction
  rose only to 667 and 682, far from the 976 and 1171 allowed, and the bias above 732 remained at
  about −220.
- **The limitation lies in the learned function, not in the output range.** The MLP interpolates well
  within what it has seen and does not extrapolate to demand levels that never appeared in training
  (2011, maximum 651). This holds for any network trained only on the past, and is consistent with
  exp15 (exp15: the relative target lets the network extrapolate, but the error grows everywhere else).
- **The Xin walk-forward validation cannot reward the headroom.** Its folds lie within 2011, where
  there is no growth to extrapolate, and so the headroom shows up only as a loss of resolution. The Xin
  final test improves slightly with 0.6 (71.17 → 67.20), but choosing by it would mean using the test
  as validation, which the rule forbids. This is recorded as a known tension between the protocol and
  the non-stationarity of the series.
- **For the text:** "the network underestimates the 2012 peaks because it never saw that level of
  demand, not because the sigmoid output prevents it". The statement is demonstrated by two
  experiments (exp15 and exp16).

Files: `results_exp16_*/`, `logs/exp16_*.log`.

---

## exp17 — batch size (network exp06_B_h14, standard protocol)

**Why:** it is the only training hyperparameter not yet varied. Neurons, rate, momentum,
epochs and target range have already been tested, from exp06 to exp09 and in exp16.

**Detail that defines the design:** in `mlp.py`, the gradient is the MEAN over the batch. With the same
rate, changing the batch changes the number of updates per epoch: 14260/16 ≈ 891 in the baseline, about
3565 with batch 4 and about 223 with batch 64. Hence there are three variants:
- **exp17_B_b4:** batch 4, rate 0.10 (only the batch changes);
- **exp17_B_b64:** batch 64, rate 0.10 (only the batch changes; fewer steps);
- **exp17_B_b64_lr040:** batch 64, rate 0.40. This is the linear scaling rule (Goyal et al., 2017): the
  rate grows in proportion to the batch, to compensate for the fewer steps.

Batch 1 (pure stochastic) is left for later, if the trend indicates it is worth the cost, of 2 to 4
times the baseline's time.

**Rule fixed BEFORE the results:**
- Paired comparison with the baseline on the walk-forward validation.
- A tie (difference < 0.5 or p > 0.05) or a loss keeps batch 16.
- If more than one variant wins, the one with the lowest RMSE is kept.
- If any wins in the standard protocol, it is confirmed in the Xin protocol before being adopted.

---

## exp17 — results of the batch size: batch 16 is kept

All three ran to the end, without any Traceback. The comparison is paired with exp06_B_h14
(n = 100). The times add up the 100 training runs; the three experiments ran in parallel, so they are
only comparable among themselves.

| Experiment | Val. RMSE | Difference | p | Val. MAE | Difference | p | Folds won | Final training error | Time | Final test RMSE / MAE |
|---|---|---|---|---|---|---|---|---|---|---|
| exp06_B_h14 (batch 16, rate 0.10) | 38.37 | — | — | 26.08 | — | — | — | 0.000393 | 35 min* | 39.28 / 26.07 |
| exp17_B_b4 (batch 4) | 39.25 | +0.88 | 0.002 | 26.66 | +0.58 | 0.011 | 4 of 10 | 0.000357 | 268 min | 38.78 / 25.28 |
| exp17_B_b64 (batch 64, rate 0.10) | 42.51 | +4.15 | 5e-40 | 29.44 | +3.36 | 2e-36 | 0 of 10 | 0.000549 | 22 min | 43.36 / 29.33 |
| exp17_B_b64_lr040 (batch 64, rate 0.40) | 38.43 | +0.06 | 0.72 | 26.16 | +0.08 | 0.62 | 4 of 10 | 0.000391 | 22 min | 39.57 / 26.38 |

\* time of the baseline running alone, on another occasion.

**Decision (rule fixed beforehand):** b4 loses, b64 loses and b64_lr040 ties. **Batch 16 is kept.**
Since no variant won, there is nothing to confirm in the Xin protocol.

**Reading:**
- **batch 64 with the same rate:** loses because it is undertrained. With 4 times fewer steps, the
  final training error is 40% higher (0.000549 against 0.000393).
- **batch 64 with rate 0.40:** the linear scaling rule works precisely. The final training error is
  identical (0.000391 against 0.000393), and so is the validation (difference of +0.06 with
  p = 0.72). What matters is the product rate × number of steps, not the gradient noise.
  With batch 16 the network is already in the regime in which the batch size does not change the result.
- **batch 4:** trains MORE (lower training error, 0.000357) and validates WORSE. This is a sign of
  overfitting, consistent with exp09 (more epochs did not help). It costs about 7.7 times the time
  of batch 64. Its final test is slightly better (38.78), but validation decides.
- **Batch 1 (pure stochastic):** will not be run. The trend of batch 4 (more steps → more fitting to
  the training data → worse validation) and the cost (estimated at more than 10 h) do not justify it.
- **Practical note:** batch 64 with rate 0.40 gives the same result in about 2/3 of the time. It may
  serve for exploratory experiments, but the reference configuration does not change, so as to
  keep comparability with everything that has already been done.

Files: `results_exp17_*/`, `logs/exp17_*.log`.

---

## exp18 — input ablation by group (network exp06_B_h14 / exp10_B_xin)

**Why:** to know what the network actually uses. If any group gets in the way, the configuration
improves. In any case, the input importance table is useful for the work and for the article (the
user asked for a "really robust" table).

**Design (leave-one-group-out):**
- ONE whole group of columns is removed at a time and the network is retrained from scratch, with the
  same protocol and the same seeds as the baseline.
- The 14 hidden neurons are kept fixed, to isolate the effect of the information. Only the input
  layer shrinks.
- The groups gather the columns of ONE piece of information: removing only part of a one-hot would
  make no sense.

| Group | Columns | No. |
|---|---|---|
| recent_demand | cnt 1, 2 and 3 h earlier | 3 |
| lagged_demand | cnt 24 h and 168 h earlier | 2 |
| demand | the 5 lags (the network becomes static: only calendar and weather) | 5 |
| weather | temp, atemp, hum, windspeed | 4 |
| weather_situation | weathersit, one-hot | 4 |
| hour | hour of the day, one-hot | 24 |
| weekday | day of the week, one-hot | 7 |
| day_type | holiday, working_day | 2 |
| annual_seasonality | month (sine and cosine) and season (one-hot) | 6 |
| year | year_2012 (only in the standard protocol; in Xin the column does not exist) | 1 |

There are 10 experiments in the standard protocol and 9 in Xin, that is, 19 × 100 training runs.

**Implementation:**
- Parameter `remove` (default "none"), resolved by `03_train_network.kept_columns()`
  using `INPUT_GROUPS`. It also accepts column names.
- The filter is applied right after `load()`, in 03, and also in 04 (including in the held-out
  week).
- The preprocessing does not change. The Z-score is still fitted on the training data of each fold,
  only with the columns that remain.
- `working_day` is only required when experts = working_day.

**Checks:**
- The number of removed columns matches in each group and in both protocols.
- The `year` group in Xin gives an explicit error.
- Quick test with day_type: 51 inputs, no error.
- **Exact reproduction:** with remove = none, 10 folds × 1 run give a MAXIMUM RMSE difference of
  0.0 relative to the recorded exp06_B_h14.

**Table for the work and the article** (generated by script, in `docs/`):
- One row per group and protocol:
  - paired ΔRMSE and ΔMAE (without the group − baseline; **positive = the group helps**);
  - 95% CI of the ΔRMSE (normal approximation, n = 100);
  - p of the paired test and p corrected by Holm-Bonferroni (10 or 9 comparisons per protocol,
    to control for chance when testing many groups);
  - percentage change;
  - folds in which the network gets worse;
  - final test (RMSE and MAE, with Δ).
- Sorted by importance (ΔRMSE) in the standard protocol.
- A complementary table shows the ΔRMSE per fold.

**Rule fixed BEFORE the results:**
- A group is "important" if ΔRMSE > 0.5 and the Holm p is less than 0.05; "dispensable" if there is a
  tie; "harmful" if ΔRMSE < −0.5 with Holm p less than 0.05.
- If any group is harmful in the standard protocol and not important in Xin, its removal (combined, if
  there is more than one) is tested as a candidate for a new configuration, with the usual rule.
- Dispensable groups are NOT removed just because they tie. The configuration only changes with a
  significant gain.

---

## exp18 — ablation results: annual seasonality HURTS (first improvement since exp06)

The 19 experiments ran to the end, without any Traceback (5 in parallel).
- **Full table:** `docs/input_ablation_table.md`, with the unrounded numbers in
  `docs/input_ablation_table.csv` and the ΔRMSE per fold in `docs/input_ablation_by_fold.csv`.
- **Script:** `python ablation_table.py` regenerates everything.

**Summary** (validation ΔRMSE = without the group − baseline; positive = the group helps):

| Group removed | Standard: ΔRMSE (Holm p) | Class | Xin: ΔRMSE (Holm p) | Class |
|---|---|---|---|---|
| All past demand | +25.33 (< 0.001) | important | +19.07 (< 0.001) | important |
| Recent demand (1–3 h) | +23.01 (< 0.001) | important | +19.64 (< 0.001) | important |
| Hour of the day | +10.85 (< 0.001) | important | +10.40 (< 0.001) | important |
| Year (2012) | +2.94 (< 0.001) | important | — (does not exist) | — |
| Weather situation | +2.66 (< 0.001) | important | +2.63 (< 0.001) | important |
| Day of the week | +2.12 (< 0.001) | important | +0.83 (0.18) | dispensable |
| Lagged demand (24 h, 168 h) | +1.75 (0.007) | important | +0.46 (0.34) | dispensable |
| Day type | +1.12 (0.024) | important | +0.60 (0.28) | dispensable |
| Continuous weather | −0.22 (0.64) | dispensable | **−0.95 (0.025)** | **harmful** |
| **Annual seasonality (month, season)** | **−1.91 (< 0.001)** | **harmful** | **−2.01 (< 0.001)** | **harmful** |

**Decision (rule fixed beforehand):**
- Annual seasonality is harmful in the standard protocol and also in Xin. Its removal is the
  candidate, and exp18_B_no_annual_seasonality ALREADY is that complete experiment (10 × 10, same
  seeds, paired).
- Result: **36.46 ± 7.23 against 38.37 ± 7.24**; ΔRMSE −1.91, 95% CI [−2.72, −1.09], Holm p
  < 0.001; ΔMAE −1.75; the network improves in 7 of 10 folds.
- By the usual rule (difference > 0.5 and p < 0.05), **the reference configuration becomes the
  MLP 47-14-1 without month and season** (exp18_B_no_annual_seasonality; in Xin, 46-14-1).
- **Confirmation in Xin:** −2.01, p < 0.001, improvement in 7 of 10 folds.
- **Robustness:**
  - Fold 1 has the largest gain (−9.7). Without it, the mean of the other 9 folds is still −1.05, and
    the median of the 10 is −1.07.
  - The selection among 10 groups is controlled by the Holm correction.
- **Final test** (for the record): in the standard protocol, 39.27 against 39.28 (equal; MAE 25.56
  against 26.07). In Xin, **66.12 against 71.17**.
- Weather is harmful only in Xin, so by the fixed rule it does NOT enter the removal. Only the
  combination (without annual_seasonality and without weather) could be tested, as a new experiment
  and with the usual rule.

**Reading, which applies to the article:**
- **The network is dominated by recent demand and by the hour of the day.** Without the 1 to 3 h lags,
  the RMSE rises 60%; without the hour, 28%. Scenario B (with past demand) is what makes the
  performance possible: the RMSE without demand (63.7) is equal to that of scenario A (exp01_A, 62.6).
- **Why month and season hurt:** with less than 2 years of data, each month appears once or twice in
  training. The one-hot and the sine/cosine of the month let the network MEMORIZE the demand level of
  that month in 2011. Since the system grew, in 2012 that level is wrong. The useful seasonal
  information already arrives through other paths (the demand of the last hours and of the previous
  week tracks the current level, and the temperature tracks the season), and it arrives without this
  year bias.
  - This is consistent with fold 1, which has the largest gain: it is the fold that has seen each
    month the least.
  - It is also consistent with Xin, in which training has only one year.
- **The year is important in the standard protocol (+2.94), but zero in folds 1 to 3**, whose training
  does not yet include 2012. It works as a learned 2012 level: the network uses the year indicator to
  correct for the growth of the system.
- **Continuous weather is almost dispensable:** the weather situation (weathersit), plus the
  temperature implicit in recent demand, already carries the effect.
  - In Xin, removing the weather variables still improves the final test from 71.17 to 64.87,
    comfortably below N-BEATS (75.88).
  - Even so, weather is NOT removed under the rule, because the decision is made by the validation of
    the standard protocol.
- One more piece of evidence for the general conclusion: **choosing the right inputs (the formulation)
  yielded more than any change of architecture or training** (exp11 to exp17).

---

## Entry of 07/11/2026 — configuration closed and final validation on the held-out week

**User's decision:** run the final validation now (week of 10 to 16/12/2012) with the best of the
experiments. The proposed exp19 (also removing the weather inputs and readjusting the neurons) was
NOT run beforehand. Since the week can only be used once, the configuration is closed here, and any
later experiment can no longer be evaluated on it.

**Closed configuration (chosen by walk-forward validation, as always):**
exp18_B_no_annual_seasonality — MLP 47-14-1, sigmoid, level target in [0.1; 0.9], no month
(sine/cosine) and no season (one-hot), 500 epochs, rate 0.10, momentum 0.90, batch 16.
- Walk-forward validation: RMSE 36.46 ± 7.23, the lowest among all configurations of the standard
  protocol.
- Confirmed in the Xin protocol (exp18_B_xin_no_annual_seasonality, 34.55).

**Run:**
`python 04_final_validation.py --params params_exp18_B_no_annual_seasonality.txt`
- 10 models trained on all 16,259 hours before 10/12/2012 (training + final test up to 09/12),
  seeds seed + 800000 + i.
- Normalization fitted on these data, and the forecast for the 168 h is the mean of the 10 models.
- The script writes `results_final_validation_exp18_B_no_annual_seasonality/` and refuses to run
  again.

**Rule:** the result is reported as it is. No configuration will be adjusted after seeing the
week.

---

## Entry of 07/11/2026 — result of the final validation (week of 10 to 16/12/2012)

Single run, no errors: 10 models of about 25 s each. The log is in
`logs/validacao_final_exp18_B_sem_sazonal_anual.log` and the results in
`results_final_validation_exp18_B_no_annual_seasonality/` (report.txt and week_predictions.csv).

**Result (168 h, mean of the 10 models):**

| Predictor | RMSE | MAE | R² |
|---|---|---|---|
| **MLP network 47-14-1 (mean of the 10)** | **30.84** | **21.63** | **0.969** |
| Individual models | 29.64 to 35.05 | 20.88 to 25.06 | — |
| Reference: hour × working-day mean | 55.40 | 37.51 | 0.899 |
| Reference: same hour yesterday | 102.97 | 58.21 | 0.650 |

- U against the hour × working-day mean: 0.557; U against yesterday: 0.300.
- **"Hit" hours** (error ≤ 20% of the actual value, among the 145 with at least 20 rentals): **117,
  or 80.7%**.

**By day:**

| Day | Actual | Predicted | Error | Actual peak | Predicted peak |
|---|---|---|---|---|---|
| Mon 10/12 | 5,170 | 4,775 | −7.6% | 616 | 623 |
| Tue 11/12 | 5,501 | 5,291 | −3.8% | 724 | 652 |
| Wed 12/12 | 5,319 | 5,051 | −5.0% | 688 | 651 |
| Thu 13/12 | 5,532 | 5,291 | −4.3% | 679 | 665 |
| Fri 14/12 | 5,611 | 5,304 | −5.5% | 636 | 581 |
| Sat 15/12 | 5,047 | 5,146 | +2.0% | 456 | 486 |
| Sun 16/12 | 3,786 | 3,801 | +0.4% | 417 | 403 |

**Complementary analysis** (done on week_predictions.csv; it changes nothing in the network):
- **Bias:** −7.8 bicycles/h overall. On working days it is −11.8 (underestimates 4% to 8% of the
  daily total); on weekends, +2.4 (practically no bias).
- **Error by time of day (RMSE / bias):**
  - early morning (0–5 h): 9.3 / −3.3;
  - morning (6–9 h): 30.3 / −11.9;
  - midday (10–15 h): 34.8 / −14.9;
  - late afternoon (16–19 h): 48.5 / +1.0;
  - night (20–23 h): 22.1 / −8.5.
- **Largest errors:**
  - Thu 13/12 at 17 h: actual 550, predicted 663;
  - Mon 10/12 at 13 h: actual 220, predicted 110;
  - Sun 16/12 at 16 and 17 h: actual 400 and then 243, predicted 310 and 350. It is a sharp drop
    from one hour to the next, which the network only sees afterwards, because it forecasts with a
    1 h lag.
- **Working-day peaks are tracked well:** the difference lies between −72 (Tue) and +7 (Mon).
- **Uncertainty among the 10 models:** mean standard deviation of 8.0 bicycles/h (maximum 23.5). The
  ±2 standard deviation interval covers only 48% of the hours, that is, the variation between
  initializations underestimates the real error. The dominant uncertainty comes from the data (what
  the network does not know), and not from the initial weights.

**Reading:**
- The performance on the week (30.84) is consistent with the walk-forward validation (36.46) and with
  the final test (39.27). It is even lower, because December has lower demand and the week is
  typical, with no holiday and no storm. **There is no sign of overfitting to the validation.**
- The network errs 44% less than the hour × working-day mean and 70% less than the same hour
  yesterday. On Monday, "yesterday" is Sunday, and for this reason that reference is especially poor
  in this week.
- The pattern of slightly underestimating working days is the same one seen in the 2012 peaks: the
  demand of December 2012 is above the level the network associates with December... actually,
  without the month inputs, the network associates the level with the last hours and with the year.
  The 4% to 8% difference is small and is recorded as residual bias.

**Status:** configuration closed and final validation completed. It is not run again.

**Clarification of the previous entry (last item of the Reading):** the sentence about "the level
the network associates with December" came out confusing. The correct statement is: the network
(without the month and season inputs) estimates the level from the demand of the last hours and from
the year indicator. On the working days of the week it falls 4% to 8% below the actual value, a small
residual bias, in the same direction as the peak underestimation seen in the other evaluations.

---

## Entry of 10/11/2026 — final course document (HTML)

**Generated:** `docs/trabalho_final.html` (course document in Portuguese, not in this repository),
which consolidates everything that was done, with emphasis on the literature benchmark. No new
training; the numbers come from the results files.

**New data computed only for the figures** (from the already saved `test_predictions.csv` and
`runs.csv`):
- Xin protocol, final configuration (exp18_B_xin_no_annual_seasonality): the 10 individual models have
  RMSE from 62.97 to 71.41 in 2012, **all below N-BEATS (75.88)**; in exp10, 2 of the 10 were above;
- monthly RMSE in 2012: 30.4 (Jan) to 94.8 (Sep); the network beats both references in every month;
- mean monthly forecast 11% to 16% below the actual value from March to October;
- the 247 hours with cnt ≥ 732 concentrate 36.6% of the squared error (bias −228.7); without them,
  RMSE 53.4 (exp10: 58.0); largest forecast of the year: 644.

**Structure:** dataset, challenge, cleaning and normalization, literature selection and Xin
protocol, method, the 18 experiments, comparisons (benchmark, error in 2012, experiments, ablation,
final test in both protocols), final validation, conclusion and next steps (publication).

---

## Entry of 11/11/2026 — article: decisions and design of exp19 (LSTM) and exp20 (calibrated interval)

**Student's decisions:** short article in *Findings* (Transport Findings section), in English.
Before writing, two complementary studies that answer a reviewer's most likely questions: an LSTM as
a modern recurrent reference (exp19) and a calibrated prediction interval (exp20).

**Findings guidelines** (findingspress.org/for-authors, consulted on 11/11/2026): at most 1,000
words of text (excluding references), abstract of up to 100 words, up to 3 figures and 3 tables,
sections QUESTIONS, METHODS and FINDINGS; supplementary material allowed, not counted in the limit,
but the article must stand on its own without it.

**Status of the two studies (recorded BEFORE running):** the MLP configuration is already closed and
the week of 10 to 16/12/2012 has already been used. The two studies are **after the closure** and
will be declared as such. They do not change the chosen configuration; they are evaluated only by
the walk-forward validation and by the final test (standard and Xin). The held-out week is NOT used.

### exp19 — LSTM (PyTorch)

- **Question:** does a modern recurrent network that sees the whole last 24 hours beat the MLP that
  sees only the chosen lags (1, 2, 3, 24 and 168 h)?
- **Input:** sequence of the 24 hours ending at the forecast hour. Each step is the SAME input vector
  of the final MLP for that hour (47 in the standard protocol, 46 in Xin: no month and season). The
  last step is exactly the MLP input. The LSTM receives everything the MLP receives, plus the 23
  previous hours.
- **Clock-based window:** an hour missing from the window (gap in the dataset, hour outside the lag
  filter, Nov–Dec/2011 in Xin, or the held-out week) repeats the last available hour. The forecast
  hours are exactly those of the MLP, and the comparison remains paired.
- **Network:** 1-layer LSTM + sigmoid output; same normalization as the MLP, per fold; target in
  [0.1; 0.9]; mean squared error.
- **Sizes:** 14 units (that of the MLP) and 64 (typical size). Choice between the two by validation.
- **Training (standard LSTM practice, so that it cannot be accused of being poorly trained):** Adam,
  rate 0.001, batch 64, up to 100 epochs; early stopping with the most recent 10% of training hours as
  monitor and patience 10; then retrains with 100% of the training data up to the best epoch ("epochs"
  mode of exp11).
- **Library:** PyTorch 2.14.0 (CPU). First time a machine learning library takes part in a training
  run in this work; the MLP remains in our own NumPy code. Justification: the LSTM is an external
  reference, and a standard implementation avoids the criticism of an implementation error.
- **Protocol:** walk-forward 10 × 10 with the same seeds as the MLP, paired comparison against
  exp18_B_no_annual_seasonality (36.46) and exp18_B_xin_no_annual_seasonality (34.55), the usual tie
  rule (|Δ| < 0.5 or p > 0.05), final test in both protocols.
- **Measured cost:** 0.6 s (14 units) to 1.0 s (64) per epoch on the largest fold.

### exp20 — 80% prediction interval calibrated on the residuals (no new training)

- **Question:** can the final MLP achieve an 80% interval that actually contains 80% of the hours?
  Xin's (2026) article measures this: coverage of the P10–P90 interval in 2012 of 44.84% (N-BEATS,
  width 57.47), 70.72% (Random Forest, 123.05) and 72.14% (TFT, 142.95).
- **Residuals:** already saved walk-forward validation predictions of the final configuration, with
  the mean of the 10 runs per hour (like the final forecast, which is the mean of 10 models).
- **Three methods, fixed now:**
  1. **global:** 10% and 90% quantiles of the residual (actual − predicted), the same for all hours;
  2. **by band of the prediction:** the same quantiles within each band of the prediction (5 bands by
     the quintiles of the prediction in the calibration set), because the error grows with demand;
  3. **relative:** quantiles of the relative residual (actual − predicted) / (predicted + 10), an
     interval proportional to the prediction.
  Lower limit always clipped at zero.
- **Choice of method without touching the test:** for each fold k = 2..10, calibrate with the
  residuals of folds 1..k−1 and evaluate on fold k. Criterion: lowest mean *interval score*
  (Gneiting and Raftery, 2007: width + (2/α) × distance of the values falling outside, α = 0.2); the
  mean coverage is reported alongside.
- **Evaluation, a single time after the choice:** calibration with all validation residuals and
  application to the final test of the standard protocol (2,349 h) and to the year 2012 of the Xin
  protocol (8,438 h). Metrics: coverage, mean width and interval score; in Xin, comparison with the
  article's table.
- **Declared risks:** the residuals come from models trained on less data than the final ones (the
  interval tends to be wide); in Xin the calibration is on 2011 and the test is 2012, a year of
  growth, so coverage should drop at the peaks. This is a result to be reported.

---

## Entry of 11/11/2026 — exp20: results of the calibrated interval

Source: `06_calibrated_interval.py` → `results_exp20_calibrated_interval/report.txt` (log in
`logs/exp20_faixa_calibrada.log`). No new training; design in the previous entry.

**Choice of method (calibrate on folds 1..k−1, evaluate on fold k), mean interval score:**

| Method | Standard: coverage / width / IS | Xin: coverage / width / IS |
|---|---|---|
| global | 75.9% / 61.0 / 129.9 | 82.3% / 71.5 / 114.6 |
| **by band of the prediction** | **78.4% / 70.5 / 113.3** | **81.4% / 69.7 / 104.2** |
| relative | 81.1% / 104.7 / 127.4 | 81.0% / 95.4 / 120.6 |

**By band of the prediction** wins in both protocols (lowest interval score), as fixed.

**Single evaluation on the final test (by-band method):**

| Protocol | Hours | Coverage (nominal 80%) | Mean width | Interval score |
|---|---|---|---|---|
| Standard (13/09–31/12/2012) | 2,349 | **78.8%** (9.1% below, 12.1% above) | 73.6 | 121.2 |
| Xin (all of 2012) | 8,438 | **64.7%** (4.5% below, 30.8% above) | 71.9 | 232.7 |

Comparison with Xin (2026), P10–P90 interval in 2012 (coverage / width): N-BEATS 44.84% / 57.47;
XGBoost 59.14% / 74.84; Random Forest 70.72% / 123.05; TFT 72.14% / 142.95.

**Reading:**
- In the standard protocol the interval is **calibrated** (78.8% against 80%).
- In Xin, 64.7% with width 71.9: it covers more than N-BEATS (44.8%) and XGBoost (59.1%) with a
  similar width, and less than Random Forest and TFT, which need intervals 1.7 to 2 times wider.
- The failure lies entirely in the 2012 peaks: coverage of 78.8% below 100 rentals, 33.0% between 400
  and 599, 2.0% between 600 and 731 and 0% above 732. Almost all of the coverage error is the interval
  lying **below** the actual value (30.8% of the hours above the upper limit). It is the same failure
  to extrapolate the level, now also measured in the uncertainty: the calibration on 2011 does not
  know the 2012 level.
- The other two methods on the final test were recorded in the report, after the choice and without
  changing the choice.

---

## Entry of 11/11/2026 — exp19: LSTM results

Source: `results_exp19_{B,B_xin}_lstm{14,64}/` (logs in `logs/exp19_*.log`); paired analysis in
`scratchpad/analisar_exp19.py` and `scratchpad/teste_exp19.py`. Design in the entry of 11/11/2026
(before running). Prior check: with the modified code, the MLP reproduces exp18 with a difference of
0.0.

**Walk-forward validation 10 × 10, paired against the final MLP (same folds and seeds, n = 100):**

| Protocol | Model | Val RMSE | Δ vs MLP | p | Verdict | LSTM wins | Mean best epoch | Time per model |
|---|---|---|---|---|---|---|---|---|
| Standard | MLP (exp18) | 36.46 | — | — | — | — | — | 31 s |
| Standard | LSTM 14 | 36.70 | +0.24 | 0.31 | tie | 49/100 | 37 | 92 s |
| Standard | LSTM 64 | 36.89 | +0.43 | 0.093 | tie | 42/100 | 17 | 75 s |
| Xin | MLP (exp18) | 34.55 | — | — | — | — | — | 13 s |
| Xin | LSTM 14 | 33.87 | −0.68 | 0.00023 | LSTM better | 64/100 | 55 | 56 s |
| Xin | LSTM 64 | 33.71 | −0.84 | 0.000027 | LSTM better | 67/100 | 25 | 46 s |

14 versus 64 units: tie in both protocols (standard +0.18, p 0.38; Xin −0.16, p 0.35).
The design did not fix a tie-breaking rule; by the lowest mean validation RMSE, **14 units in the
standard protocol and 64 in Xin** are kept. Both appear below, and the reading does not change with
the choice.

**Final test (evaluated a single time, after the validation):**

| Protocol | MLP (committee) | LSTM 14 | LSTM 64 | N-BEATS (Xin, 2026) |
|---|---|---|---|---|
| Standard, 2,349 h | 39.27 | **38.46** | 38.26 | — |
| Xin, 2012 (8,438 h) | **66.12** | 72.49 | **70.68** | 75.88 |

- Standard: the LSTM is 2% better (7/10 and 9/10 paired individual models win), within what the
  validation called a tie. The gain is at the peaks (hours ≥ 732: 85.8 → 79.8 with 64 units).
- Xin: the validation advantage (2011) **does not transfer to 2012**: the LSTM loses in every demand
  band, and the negative bias at the peaks grows (hours ≥ 732: −228.7 for the MLP, −241.2 to −255.3
  for the LSTM). Only 1 of the 20 individual LSTM models beats its MLP pair. Even so, both LSTMs stay
  below N-BEATS.

**Reading:**
1. Recurrence over 24 hours brings no gain that the validation recognizes in the standard protocol:
   the chosen lags (1, 2, 3, 24 and 168 h) already carry the useful information of the sequence.
2. In Xin the LSTM fits 2011 better, but extrapolates the 2012 level worse. The central limitation of
   the work (extrapolating growth) is not solved by a richer architecture; it is a matter of the
   formulation of the input and the target.
3. The MLP does the same with 3 to 4 times less training time and without a library. For the
   article, the LSTM enters as a recurrent reference: with the same data and inputs, it does not beat
   the MLP consistently.
4. The MLP + LSTM average was computed only as a description (standard 38.14; Xin 67.95) and is
   **not** a candidate: it was not designed beforehand and the final test has already been seen.

---

## Entry of 12/11/2026 — article: check of Xin's design, outline and first version

**Student's decisions:** sole author for now (will consult the professor about co-authorship);
code and results will be published as supplementary material; approved title:
"A small MLP outperforms N-BEATS for hourly bike-sharing demand: the role of input formulation".

**Check of Xin's (2026) article, DOI 10.32866/001c.157499, on the article's page:**
- **1-hour-ahead** forecast, with a fixed 24 h window of past demand (the same horizon as our work,
  which makes the comparison direct);
- covariates: hour, weekday, month, season and weathersit one-hot; holiday and working day 0/1;
  temp, atemp, hum and windspeed standardized. There are 57 (24 + 7 + 12 + 4 + 4 + 2 + 4), the
  number in the article;
- target log(1 + y), pinball loss, point = P50 (median: favors MAE, not RMSE);
- hyperparameter choice by the lowest pinball loss on validation (Nov–Dec/2011); a single seed (42);
- missing widths of the P10–P90 interval: Informer-lite 98.03 (coverage 57.74%) and Transformer
  89.74 (46.14%).

**Consequence:** with the same horizon, the same split and the same base covariates, the
differences between the two works are of formulation (168 h lag, no month/season, level target,
committee of 10 networks, walk-forward). This is the thesis of the article.

**New numbers computed for the article (paired validation, n = 100):**
- final configuration against the baseline: standard −3.26 (p < 0.001); Xin −2.50 (p < 0.001);
- attempts at the ceiling, in Xin, against exp10_B_xin: relative target +12.81, range [0.1; 0.6]
  +2.40, range [0.1; 0.7] +1.36 (all worse, p < 0.001). In the standard protocol: +15.19, +0.91 and
  +0.19 (the last one ties). None won on validation;
- 20 variants evaluated in 2012: 16 below N-BEATS. The best in 2012 (change target, exp04_B_xin,
  61.86) lost on validation by +9.40 and was not chosen; this goes into supplement S1 as proof that
  the choice was made by validation.

**Files:** `docs/artigo/roteiro.md` (outline) and `docs/artigo/artigo_v1.md` (first version, 971
words of main text; abstract 94) (not in this repository). Figures and supplement still to be done.

---

## Entry of 12/11/2026 — article: figures and PDF for the professor

- `docs/artigo/gerar_figuras.py` generates the 3 figures (SVG and 300 dpi PNG in `docs/artigo/figuras/`) only from saved results: fig1 2012 benchmark (Xin), fig2 input ablation with 95% CI in both protocols, fig3 bias and coverage of the 80% interval by band of actual demand.
- `docs/artigo/montar_pdf.py` builds `artigo_v1.html` and `artigo_v1.pdf` (5 pages, A4) from `artigo_v1.md`, which remains the single source of the text.
- The notes to figures 1 and 2 were moved into the captions. In the METHODS section, "without one week" became "excluding one week".
- The official Findings submission format (file template, whether captions count toward the 1,000 words, publication fee) could not be confirmed: the author page did not load. Checking this before submission remains pending.

- **Authorship (12/11/2026):** the student confirmed that he will be the sole author (Prudente Aguiar, Universidade Católica de Petrópolis, Petrópolis, RJ, Brazil).

---

## Entry of 12/11/2026 — article v2: adjustment to the Findings rules and submission package

**Source of the rules:** the Findings "For Authors" page, read on 12/11/2026 (the text comes embedded
in the page data). Copy in `docs/artigo/findings_for_authors.md`. The student also sent the official
LaTeX template (the same as on Overleaf).

**What the rules require and what changed from v1 to v2 (`docs/artigo/artigo_v2.md`; v1 is kept
as it was):**
- title in Title Case;
- author with name, affiliation and contact (e-mail);
- 3 to 8 keywords (there are 6);
- mandatory sections: QUESTIONS, METHODS, FINDINGS, ACKNOWLEDGMENTS and REFERENCES;
- no conclusions, speculation or implications: the final paragraph of v1 (the recommendation to
  include an MLP in benchmarks) was removed;
- abstract without acronyms: RMSE, MAE, UCI and LSTM were spelled out or removed;
- acronyms defined the first time they appear: RMSE, MAE, UCI, TFT, MLP, LSTM;
- Oxford comma, American spelling ("gray", "modeling") and "DC", not "D.C.";
- single-letter variables: the formula U = RMSE_model / RMSE_reference became text;
- citations (Author, Year), references in APA style and with DOI;
- **use of AI:** the journal allows it and requires describing the use in the METHODS section and
  acknowledging it in the acknowledgments. Both passages were included. The student needs to confirm
  that the sentence about his role ("made the design decisions and checked the reported results") is
  true before submitting;
- conflicts of interest and funding declared before the references;
- **count:** limit of 1,000 words, only the references are excluded. To be safe, the main text with
  acknowledgments and declarations was kept at 995 (abstract 99). The monthly RMSE and the coverage
  numbers of each of Xin's models were removed from the text (they remain in Table 2).

**Files required at submission:** PDF for review, source in .docx or .tex, figures in .jpeg and
.bib. Built by `docs/artigo/montar_artigo.py` in `docs/artigo/submissao_v2/` (main.tex in the
journal's template, bibliography.bib, fig1–3.jpeg at 600 dpi, review PDF) and in the zip
`submissao_v2_overleaf.zip`.

**LaTeX:** there is no compiler installed on this computer, and the download of Tectonic was blocked
by the session's security policy. main.tex has not yet been compiled: compile it on Overleaf
(Upload Project) before submitting. References with `apalike` (the page asks for APA; the template
uses `chicago`).

**Cost:** US$ 150 on acceptance (can be waived upon request to the editors). License
CC BY-SA 4.0; copyright stays with the author; preprint allowed. A single round of external review
(single-blind); the journal may use a declared AI reviewer, in addition to the human one.

**Pending items for submission:** repository URL; supplement files S1 to S3; compile on Overleaf;
ORCID and account in the submission system (Scholastica).

---

## Entry of 13/11/2026 — full article (long version, no length limit)

**Student's decision, following the professor:** 1,000 words are too few to show the work and
compare it with other research. The submission to *Findings* is on hold. The professor suggests
other journals or a high-quality conference and asked for a full version, without worrying about
length, because cutting is easier than adding. The short version (v2) remains stored as it is.

**New folder:** `docs/article/`. No new training; everything is read from the already saved results.
- `analyze_results.py`: recomputes the paired comparisons of all configurations against the
  reference in force at each experiment, the final-test metrics, the month-by-month error and the
  error by demand band in 2012 (Xin), and miscellaneous numbers → `tables/`. The numbers match the
  overview, the final course document and the previous entries of this decision log.
- `make_figures.py`: 9 figures (data; protocols and walk-forward; ablation; overview of the
  experiments; RMSE by fold; 2012 benchmark; 2012 month by month; extrapolation and coverage by band;
  held-out week).
- `article.md`: text in English (single source), about 10,200 words in sections 1–8, abstract of
  306, 14 tables in the text and 2 appendices (all configurations; ablation by fold).
- `build_article.py`: generates `article.html` and `article.pdf` (33 pages, A4).

**Two research questions:**
- RQ1: what determines the accuracy of the 1 h ahead forecast under a chronological protocol, the
  formulation of the inputs or the architecture and training?
- RQ2: how the predictor behaves when demand leaves the range seen in training (2012 growth) and
  whether output, target, architecture or calibrated interval solve this.

**Points recorded while writing (without changing any decision):**
- exp05 (combination) in the standard protocol: RMSE +0.70 (p = 0.02), worse; MAE −0.33. The text
  says "worse in RMSE".
- exp06 (14 neurons): Δ −1.35, p = 0.079. By the tie rule (made explicit in exp08) it would be a tie,
  and the tie goes to the simpler configuration, which is also the 14-neuron one. The decision is the
  same under both rules; the article explains this.
- Count: 67 configurations before the closure (two are combinations, without their own training) and
  4 after (LSTM); about 7,150 training runs before and 440 after. On the final test: 51
  configurations in the standard protocol and 20 in Xin.
- Fold dates of the standard protocol: fold 1 trains from 08/01 to 18/09/2011; the validation runs
  from 19/09/2011 to 13/09/2012; folds 4 to 10 validate in 2012.

**Pending items before submitting:** check each reference (authors, pages and DOI; they were written
from memory); repository URL; choose the journal or conference and adapt to its template; review by
the professor.

---

## Entry of 17/11/2026 — check of the references of the full article

The 38 references of `docs/article/article.md`, written from memory, were checked against external
sources:
- 24 DOIs in Crossref (authors, title, journal, year, volume, issue and pages): all match.
- 2 DOIs in DataCite (UCI Bike Sharing dataset; Goyal et al. on arXiv): they match.
- 12 without DOI (Arthur and Vassilvitskii; Broomhead and Lowe; Gibbs and Candès; Glorot and Bengio;
  Goodfellow et al.; Holm; Kingma and Ba; Oreshkin et al.; Paszke et al.; Theil; Vaswani et al.; and
  the article number of Li et al.) checked in ACM DL, PMLR, NeurIPS, OpenReview, dblp and on the
  Complex Systems website: they match.
- Cross-check text × list: every reference is cited and every citation has a reference.

**Only correction (format, not content):** Harris et al. (2020) and Paszke et al. (2019) had
"et al." in the list; under APA 7 (21 or more authors) they now list the first 19, an ellipsis and
the last one. PDF regenerated.

Items still pending: repository URL; choice of journal or conference; review by the professor.

---

## Entry of 24/11/2026 — final course document updated to match the full article

**Student's request:** prepare the presentation to the professor with the final course document
(`docs/trabalho_final.html`) consistent with the full article. No new training; numbers taken
from the entries of 11/11/2026 and from `docs/article/tables/paired_comparisons.csv`.

**Included:**
- Section 6: "Twenty experiments"; new Phase 4 (studies for the article, after the closure) with the
  cards of exp19 (LSTM) and exp20 (calibrated interval), in the same format as the others.
- 7.1: rows for LSTM 64 and Informer-lite (Xin, 2026) and columns for coverage and width of the 80%
  interval, as in Table 9 of the article; benchmark chart with the same rows.
- 7.3: exp19 and exp20 in the summary table and in the variants chart; LSTM 14 in the families chart;
  note with the count (67 configurations before the closure and 4 after; about 7,150 and 440
  training runs).
- 7.4: LSTM 14 and 64 in the final-test table.
- Held-out week, conclusions 5 and 7, abstract, cover (20 groups) and next steps (RQ1 and RQ2, full
  article done, journals without fees, Seoul dataset in preparation). References: Gneiting and
  Raftery, Hochreiter and Schmidhuber, Kingma and Ba, Paszke et al.

**Corrected to match the article (without changing any decision):**
- exp05: label "tie" → "discarded" (RMSE +0.70, p = 0.02; MAE −0.33), on the card and in table 7.3.
- Fold 1 of exp01: "January to August 2011" → 8/01 to 18/09/2011 (5,704 h).
- Conclusion 5: "1 of 17 groups" → "of the 12 groups after exp06 and before the closure".

---

## Entry of 25/11/2026 — GitHub repository

**Student's request:** create the repository for the professor to access now and, later, the
journal and the readers of the article. In the personal account, not in the CROSS one.

**Done:** private repository https://github.com/prudenteaguiar-google/bike-sharing-mlp (branch main),
first commit 9f32362, 258 files, about 16 MB. Commit author: Prudente Aguiar
(personal e-mail; redacted on 10/12/2026). New at the root: README.md (in English, for the journal and the readers),
requirements.txt (versions from docs/environment.txt) and .gitignore.

**Student's decision on the content:** included are the code, the raw data (Washington and Seoul),
the 71 parameter files, the logs, the decision log, the overview, experiments.txt, the tables and
figures, the held-out week and docs/. Left out are the raw results (results_exp*/, about 210 MB),
which can be regenerated with the same seeds and will go to Zenodo with the article, and the derived
inputs (data_bike_*/), which 02_preprocessing.py recreates.

**Pending:** invite the professor as a collaborator; choose the license (suggestion: MIT for the
code, CC BY 4.0 for the data); before making it public, review the working notes in docs/artigo/ and
archive the results on Zenodo to obtain the DOI.

---

## Entry of 25/11/2026 — GitHub repository entirely in English (mirror)

**Student's decision:** everything on GitHub must be in English; the local work folder remains in
Portuguese, unchanged.

**How it was done:**
- GitHub now receives a separate English copy, in `C:\$User\Mestrado\bike-sharing-mlp`, and not this
  folder. The local git repository of this folder loses its link to GitHub, so that nothing in
  Portuguese is pushed by mistake.
- In the copy, the following are translated: the code (including the names of files, folders,
  functions, variables, columns and parameter keys), the 71 parameter files, the experiment register,
  this decision log (in full, entry by entry, with the original dates), `benchmarks.md` and
  `environment.txt`. The name glossary is kept in `bike-sharing-mlp/_sync/GLOSSARY.md` (outside
  GitHub).
- Left out of GitHub: the course documents (final course document, reports, presentation and its
  script), the short version of the article for Findings (on hold) and the logs, which go to Zenodo
  in the original, together with the raw results.
- Outputs that can be rebuilt without training (overview, ablation and article tables, figures,
  exp20) are generated again by the English code, from the already saved results, converted to the
  English names (only names of files, columns and labels; no value changes). The held-out week is NOT
  run again: its report is translated, with a note.

**Check required before pushing:** the Portuguese code and the English code, with the same seeds,
must give identical numbers (preprocessing and short training runs of each network type), and the
regenerated outputs must match the originals number by number.

**History:** the Portuguese content already pushed to GitHub (commits 9f32362 and af129b0, private
repository, with no third-party access) is replaced by a new history, in English only.


---

## Entry of 25/11/2026 — English mirror completed and pushed

**Checks made before pushing (all passed):**
- Preprocessing: the numeric files of `data_bike_A`, `data_bike_B` and `data_bike_B_xin` produced by
  the English code are byte-identical to those of the Portuguese original.
- Networks (sigmoid and linear MLP, MLP2, early stopping, Elman, ELM, RBF, LSTM): the same predictions
  with the same seed (`np.array_equal`); `gradient_check.py` gives the same relative errors.
- Training: 16 configurations run with both codes with k = 2, 1 run and 3 epochs (exp01_A,
  exp01_B_xin, exp02_B, exp03_B, exp04_B, exp11 in both modes, exp12, exp13, exp14 ELM and RBF, exp15,
  exp16, exp18 standard and Xin, exp19 LSTM): every CSV and every number of the reports identical.
- Outputs regenerated by the English code from the converted results (names only; no value changes):
  overview (3,143 numbers), ablation tables, exp05, exp20, article tables and figures, and the article
  (visible HTML text identical; PDF with the same 33 pages and the same text). The held-out week was
  not run again: its report was translated, with a note.
- Scan for Portuguese words and names in the 143 published files: nothing left.

**Push:** private repository https://github.com/prudenteaguiar-google/bike-sharing-mlp, now with a
single commit (3fffef3), English only; the previous history, in Portuguese, was replaced (force push).
English copy: `C:\$User\Mestrado\bike-sharing-mlp`; translation and sync tools in `_sync/` (not on
GitHub). The Portuguese folder remains in Portuguese, with no link to GitHub.

**Rule from now on:** any change to the work that should reach GitHub is made in the Portuguese folder
and then carried to the English copy, with the same check (identical numbers) before pushing.

**Findings of the code review (reported, not fixed, because the translation could not change the
behaviour):** in the LSTM with early stopping, `final_error`/`epochs_run` and the error curves measure
the monitor, not the training set; in the committee of experts (exp12) the parameter count considers a
single network; the committee's +500 seed would collide with the fold seeds with 500 runs or more; the
report lists rate and momentum also for ELM and RBF, where they do not apply. None changes a published
result.

---

## Entry of 30/11/2026 — advisor's review and preparation of the TMLR submission

**What arrived:** the advisor finished his review and typeset the article in LaTeX with the TMLR template. He
asked that the GitHub link be replaced by an anonymous link, because review is double-blind; after that, he
approves the submission.

**His main changes:** a new title ("Revisiting Hourly Bike-Sharing Demand Forecasting: Input Formulation, Model
Complexity, and Distribution Shift"); a more cautious tone throughout (the comparison with N-BEATS is called
descriptive, because our test excludes the held-out week; the sigmoid "does not explain the error alone"; the
paired tests are a decision heuristic, not inferential evidence); Table 1 reduced to the rows of Xin (2026);
appendices A and B removed; a new fold-level sensitivity paragraph. No number changed.

**Check:** the new fold-level analysis was recomputed from the per-fold ablation table: removing month and
season improves 7 of 10 folds, and the 95% interval (t, 10 folds) includes zero in both protocols (standard
-1.91 [-4.23, 0.42]; Xin -2.01 [-4.66, 0.64]); removing recent demand worsens all 10 folds in both. This matches
the text.

**Fixes made in a working copy** (the advisor's folder was left untouched): the ELM/RBF formula corrupted by the
PDF conversion; three paragraphs broken mid-sentence; missing bold paragraph titles in Phases 2 and 3; plain-text
formulas in exp08 and exp15; removed the paragraph that cited gradient boosting (69.99) from a row the advisor
removed from Table 1; the GitHub link replaced by an Anonymous GitHub placeholder, to be filled in. The PDF for
submission must be compiled in Overleaf.

---

## Entry of 30/11/2026 — article submitted to TMLR

The article was submitted to TMLR through OpenReview, with the anonymous PDF compiled in Overleaf. The code is
at the anonymous link https://anonymous.4open.science/r/bike-sharing-mlp-AF57/ (identifying terms hidden and
checked in the four files that named the author). Form answers: Changes Since Last Submission, first
submission; Competing Interests, N/A; Human Subjects Reporting, N/A. Do not delete the repository or revoke the
Anonymous GitHub app until the review ends.

---

## Entry of 01/12/2026 — replication on the Seoul data (completed)

**Question:** do the RQ1 conclusions from Washington hold on a second system, with nothing re-tuned? Does the
RQ2 level bias disappear when the test does not require extrapolating the level?

**Data:** Seoul Bike Sharing Demand (UCI), 8,760 hours from 01/12/2017 to 30/11/2018, one year only. The 295
hours with the system closed are treated as missing hours, so they are neither targets nor lags. That leaves
7,807 eligible hours. Training and walk-forward run to 14/09/2018 (6,600 h). The test runs from 15/09 to
30/11/2018 without the held-out week (1,039 h). The held-out week is 19–25/11/2018 (168 h, run once).

**Inputs:** 52, the same groups as Washington, with Seoul's own weather. There is no year flag.

**Network:** Washington's final network, transferred unchanged: 14 hidden units, learning rate 0.10, momentum
0.90, batch 16, 500 epochs, and the same seed scheme.

The design, the decision rules and the hypotheses were registered before any training, in the Seoul log.

**Results (walk-forward validation, paired n = 100, Holm across 9 groups):**
- Lags cut validation RMSE by 48.8% (325.17 → 166.44). In Washington the cut was 37%.
- **Important:** recent demand (+98% when removed), all past demand (+95%), hour of day (+41%).
- **Harmful:** none.
- **Dispensable:** the other six groups. Month and season are among them (−3.2%, Holm p 0.24), whereas they
  were harmful in Washington. Two groups sit at the threshold, with Holm p 0.055: seasonal lags (removing
  them improves 9/10 folds) and day type (removing it worsens 10/10).
- **Final configuration: full B (52-14-1).**
- **Test** (record only): RMSE 99.59, R² 0.970, bias +2.8.
- **Held-out week:** RMSE 70.18, MAE 54.46, R² 0.971. The naive baselines score 240.67 and 303.07.

**Comparison with Washington:**
- RQ1 holds: input formulation dominates, with the same order of importance.
- Month and season are harmful only in Washington. This fits the article's explanation: with two years of a
  growing system, the network memorizes the 2011 level of each month, and Seoul has no earlier level to
  memorize.
- RQ2 is reinforced. Seoul's test has no hour above the training maximum, and the bias vanishes: +0.3%
  overall and −0.3% to +1.0% in each month. In Washington under the Xin protocol it is −11.9%, with 52.9% of
  the squared error above the training maximum. The bias vanishes even though September to November were
  never seen in training. The network needs to have seen the level, not the month.

**Correction for the article:** the future-work sentence says that Seoul has a "longer history". The UCI
Seoul data cover one year only.

---

## Entry of 06/12/2026 — TMLR desk rejection and new version for the Journal of Forecasting

**Rejection:** TMLR rejected submission 15342 without review ("desk rejection"), with no individual
comments. The e-mail cites the journal's criteria and the volume of submissions. The likely reason is the
criterion of interest to the machine-learning audience, not the correctness of the results.

**Decision:** submit to the Journal of Forecasting (Wiley): free-format submission (LaTeX accepted), no
submission fee, single-anonymized review (no anonymization needed).

**New version** (kept outside this repository, like the other manuscript files):
- new title: "Does Model Complexity Pay Off in Hourly Bike-Sharing Demand Forecasting? A Controlled Study
  with Replication in Washington, DC and Seoul";
- abstract and introduction rewritten for a forecasting audience; a third research question (replication);
- the Seoul study moves into the main text: data, a replication design recorded before any training, and
  results (A vs B and the held-out week, the ablation side by side with Washington, level bias, and the
  three evaluation layers in both systems);
- discussion, threats to validity and conclusions updated; the "longer history" sentence about Seoul is
  corrected.

No number was recomputed.

---

## Entry of 07/12/2026 — co-authorship (Journal of Forecasting version)

At the student's request, the advisor, Bruno Clemente Guingo, joins the article as second author. The first
author remains the corresponding author. The text moved from singular to plural where it referred to "the
author" (AI-use and competing-interest statements; "the first author's earlier work" as the origin of the
hyperparameters). Line numbering was removed: the journal does not require it.

---

## Entry of 09/12/2026 — advisor's review (Journal of Forecasting version)

The advisor reviewed the Journal of Forecasting version, which becomes the official version for submission.
His changes: a new title, "Input Design versus Model Complexity in Hourly Bike-Sharing Forecasting: Evidence
from Washington and Seoul"; his second affiliation is FAETERJ Petrópolis; the keyword "neural networks" was
removed; the sentence about the Seoul repository was rewritten. No number changed. His compiled PDF came out
without the bibliography, so it must be recompiled with BibTeX before submission.

---

## Entry of 10/12/2026 — repositories made public, MIT License

**Decision** (student and advisor): make this repository and the Seoul repository public now, before the
Journal of Forecasting submission, instead of after acceptance. The anonymity needed for TMLR ended with the
desk rejection, and the new journal's review is single-anonymized, so reviewers can see the authors. Public
repositories let reviewers check the code directly.

**Done:** MIT License for the code (copyright Prudente Aguiar and Bruno Clemente Guingo); the UCI datasets
keep their own license, CC BY 4.0. README updated with the new title, both authors, a link to the Seoul
repository and a License section. In the manuscript, the anonymous link and the sentence "will be made public
upon acceptance" are replaced by the two GitHub links.

**Still pending:** Zenodo archive and DOI for the raw results (to be decided later).

**Before going public (same day):** the old manuscript folder `docs/article/` (the earlier single-author
version, with a different title and stronger claims) was removed, so that the public repository does not
circulate a version different from the one submitted. The personal e-mail and a local path were redacted from
two lines of this log, the only edit to earlier entries. The git history was restarted from a single commit
with the current files, authored with the GitHub no-reply address, so that neither the old article nor the
personal e-mail remains in the history. The earlier history is described in this log.
