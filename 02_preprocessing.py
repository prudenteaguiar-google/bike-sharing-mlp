"""
Step 2: preprocessing of the Bike Sharing dataset for the neural network.

Follows the pattern of the author's earlier course project (projeto_rede_neural/preprocessamento_tdnn.py):
writes .txt files matched line by line, which the network consumes without reprocessing.

Scenarios
---------
    A  static MLP: calendar + weather of the predicted hour             (48 inputs)
    B  sliding-window MLP: A + rentals from 1, 2, 3, 24 and 168 h before (53 inputs)

In scenario B the memory is in the INPUT, as in the Petrobras TDNN: the network sees the
rentals of the past hours and predicts the next hour.

Same hours in both scenarios
----------------------------
An hour only enters if all its lags exist in the dataset (without the first
week and without hours next to gaps). The filter also applies to scenario A,
which does not use lags: this way A, B and the reference predictors are evaluated
on exactly the same hours, and the comparison between them is fair.

Split
-----
The last 15% of the hours form the final test and never take part in anything:
not in training, not in the normalization, not in the walk-forward validation.

Within that stretch, the week of 10 to 16/12/2012 is also removed from the final
test and becomes the FINAL VALIDATION: the last complete typical week, predicted hour by
hour a single time, at the end of the work, by 04_final_validation.py. The final test
keeps the rest (13/09 to 09/12 and 17 to 31/12).

Normalization
-------------
The inputs are written ALREADY ENCODED but NOT YET NORMALIZED. The reason is the
walk-forward validation: each fold trains on a different stretch of the series, so
the mean, the standard deviation, the minimum and the maximum must be recomputed with the training set of
EACH fold. If they were computed once over the whole training set, fold 1 would already
know the scale of the months it is going to validate, which is leakage.

scale.txt stores the parameters of the full training set. They are the ones used by the
final models, which train on the whole training set and predict the final test.

    Continuous inputs: Z-score, z = (x - mean) / std
    0/1 inputs (one-hot and binary): stay as they are
    Target cnt: min-max to [0.1 ; 0.9], because the network output is sigmoid

Output
------
data_bike_<scenario>/
    train_inputs.txt      (N x E)  encoded inputs, not normalized
    train_outputs.txt     (N x 1)  original cnt
    test_inputs.txt       (M x E)  final test
    test_outputs.txt      (M x 1)
    week_inputs.txt       (168 x E) final validation
    week_outputs.txt      (168 x 1)
    columns.txt           name of each input and whether it gets a Z-score
    scale.txt             parameters of the full training set
    series.txt            date/time, cnt and what the references use (training + final test)
    week_series.txt       the same, for the final validation week

Usage
-----
    python 02_preprocessing.py --scenario A
    python 02_preprocessing.py --scenario B
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from src.data import (TARGET, LAGS, FORBIDDEN_COLUMNS, CONTINUOUS, HOLDOUT_FRACTION, ROOT,
                      FINAL_WEEK, add_lags, load, lag_columns,
                      make_features, in_final_week, holdout_split)

TARGET_MIN, TARGET_MAX = 0.1, 0.9     # useful range of the output sigmoid
ORIGINAL_SCALE = {"temp": "°C / 41", "atemp": "°C / 50", "hum": "% / 100",
                  "windspeed": "km/h / 67"}


def get_params() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Preprocesses the Bike Sharing dataset for the neural network.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--scenario", choices=("A", "B"), required=True,
                   help="A = calendar + weather; B = A + rentals of the past hours")
    p.add_argument("--protocol", choices=("standard", "xin"), default="standard",
                   help="standard = last 15%% as the final test; xin = Xin (2026) "
                        "protocol: training up to Oct/2011, test in 2012")
    p.add_argument("--decimals", type=int, default=6)
    return p.parse_args()


def title(text: str) -> None:
    print(f"\n{'-' * 78}\n{text}\n{'-' * 78}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    a = get_params()
    with_lags = a.scenario == "B"
    xin = a.protocol == "xin"
    destination = ROOT / f"data_bike_{a.scenario}{'_xin' if xin else ''}"

    print("=" * 78)
    print(f"PREPROCESSING -- Bike Sharing, scenario {a.scenario} "
          f"({'sliding window' if with_lags else 'static'})"
          + ("  |  XIN PROTOCOL" if xin else ""))
    print("=" * 78)

    df = add_lags(load())
    print(f"\nRecords read........: {len(df)}")
    print(f"Period..............: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f"Target..............: {TARGET} (rentals in the hour)")
    print(f"Excluded from inputs: {', '.join(FORBIDDEN_COLUMNS)} (they add up to the target), "
          f"instant, dteday")

    # ------------------------------------------------------------------
    # Hours common to both scenarios
    # ------------------------------------------------------------------
    title("STEP 1 - Hours used (the same in scenarios A and B)")
    complete = df[lag_columns()].notna().all(axis=1)
    first_week = df["datetime"] < df["datetime"].min() + np.timedelta64(max(LAGS), "h")
    print(f"Lags considered: {', '.join(f'{h} h' for h in LAGS)}")
    print(f"  no history (first week)............: {int(first_week.sum()):5d} hours")
    print(f"  lag falls on a missing hour........: "
          f"{int((~complete & ~first_week).sum()):5d} hours")
    df = df[complete].reset_index(drop=True)
    print(f"  hours used.........................: {len(df):5d}")
    if not with_lags:
        print("  (scenario A does not use the lags, but uses the same hours as B)")

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------
    title("STEP 2 - Network inputs (categories become numbers)")
    X = make_features(df, with_lags)
    normalize = [c in CONTINUOUS or c.startswith("cnt_lag_") for c in X.columns]
    groups = {
        "binary (0/1)": ["year_2012", "holiday", "working_day"],
        "month as sine/cosine": ["month_sin", "month_cos"],
        "hour one-hot (0/1)": [c for c in X if c.startswith("hour_")],
        "weekday one-hot (0/1)": [c for c in X if c.startswith("weekday_")],
        "season one-hot (0/1)": [c for c in X if c.startswith("season_")],
        "weather one-hot (0/1)": [c for c in X if c.startswith("weather_")],
        "continuous weather (Z-score)": CONTINUOUS,
    }
    if with_lags:
        groups["past rentals (Z-score)"] = lag_columns()
    for name, cols in groups.items():
        print(f"  {name:<32} {len(cols):>2}")
    print(f"  {'TOTAL':<32} {X.shape[1]:>2}   ({sum(normalize)} get a Z-score)")
    if with_lags:
        print("\nInformation available at the time of predicting hour t:")
        print("  calendar of t, weather of t (a reliable weather forecast is assumed)")
        print("  and the rentals already observed at t-1, t-2, t-3, t-24 and t-168.")
        print("  The cnt of t itself, casual and registered do NOT enter.")

    # ------------------------------------------------------------------
    # Split
    # ------------------------------------------------------------------
    n = len(df)
    dates = df["datetime"]
    week = in_final_week(dates).to_numpy()
    if xin:
        # Xin (2026): training before 01/11/2011, validation Nov-Dec/2011, test 2012.
        # Here the validation is the walk-forward within training, so Nov-Dec/2011
        # is not used; and the final validation week leaves the test so it stays blind.
        title("STEP 3 - Split of the Xin (2026) protocol")
        idx_tr = np.flatnonzero(dates < "2011-11-01")
        idx_te = np.flatnonzero((dates >= "2012-01-01").to_numpy() & ~week)
        not_used = int(((dates >= "2011-11-01") & (dates < "2012-01-01")).sum())
    else:
        title(f"STEP 3 - Chronological split (final test = last {HOLDOUT_FRACTION:.0%})")
        cut = holdout_split(n)
        not_used = 0
        idx_tr = np.arange(cut)
        idx_te = np.flatnonzero((np.arange(n) >= cut) & ~week)
    idx_week = np.flatnonzero(week)
    print(f"Training (walk-forward): {len(idx_tr):5d} h   {dates.iloc[idx_tr[0]]:%d/%m/%Y %Hh} to "
          f"{dates.iloc[idx_tr[-1]]:%d/%m/%Y %Hh}")
    if xin:
        print(f"Not used...............: {not_used:5d} h   Nov-Dec/2011 (validation in the "
              f"Xin protocol; here the walk-forward plays that role)")
    print(f"Final test.............: {len(idx_te):5d} h   {dates.iloc[idx_te[0]]:%d/%m/%Y %Hh} to "
          f"{dates.iloc[idx_te[-1]]:%d/%m/%Y %Hh}, without the week below")
    print(f"Final validation.......: {len(idx_week):5d} h   {dates.iloc[idx_week[0]]:%d/%m/%Y %Hh} to "
          f"{dates.iloc[idx_week[-1]]:%d/%m/%Y %Hh}  (Monday to Sunday)")
    print("The final test stays out of everything until the end of the experiment. The final")
    print("validation week stays out even of the final test: it is only predicted at the end.")

    # An input that is constant in training never receives a gradient: its weight keeps
    # the random value of the initialization and, if it changes in the test, it injects noise.
    # E.g.: in the Xin protocol the training is only 2011, and year_2012 is always 0.
    constants = [c for c in X.columns if X[c].iloc[idx_tr].nunique() == 1]
    if constants:
        print(f"\nInputs constant in training, discarded: {', '.join(constants)}")
        normalize = [f for c, f in zip(X.columns, normalize) if c not in constants]
        X = X.drop(columns=constants)
        print(f"  remaining inputs: {X.shape[1]}")

    # ------------------------------------------------------------------
    # Normalization parameters of the full training set
    # ------------------------------------------------------------------
    title("STEP 4 - Normalization: parameters of the full training set")
    Xv = X.to_numpy(dtype=float)
    y = df[TARGET].to_numpy(dtype=float)
    cols_norm = [c for c, f in zip(X.columns, normalize) if f]
    idx_norm = [j for j, f in enumerate(normalize) if f]
    mean = Xv[np.ix_(idx_tr, idx_norm)].mean(axis=0)
    std = Xv[np.ix_(idx_tr, idx_norm)].std(axis=0)
    std[std == 0] = 1.0

    print("Continuous inputs, Z-score  z = (x - mean) / std:")
    print(f"  {'column':<16}{'scale in data':>16}{'mean':>12}{'std':>12}")
    for c, m, d in zip(cols_norm, mean, std):
        print(f"  {c:<16}{ORIGINAL_SCALE.get(c, 'rentals'):>16}{m:>12.4f}{d:>12.4f}")

    lo, hi = float(y[idx_tr].min()), float(y[idx_tr].max())
    print(f"\nTarget cnt, min-max to [{TARGET_MIN} ; {TARGET_MAX}]:")
    print(f"  y' = {TARGET_MIN} + (cnt - min) / (max - min) x {TARGET_MAX - TARGET_MIN:.1f}")
    print(f"  training: min {lo:.0f}   max {hi:.0f}")
    margin_low = lo - (TARGET_MIN / (TARGET_MAX - TARGET_MIN)) * (hi - lo)
    margin_high = hi + ((1 - TARGET_MAX) / (TARGET_MAX - TARGET_MIN)) * (hi - lo)
    print(f"  range representable by the sigmoid: {margin_low:.1f} to {margin_high:.1f}")
    for name, idx in (("final test", idx_te), ("final validation", idx_week)):
        y_c = y[idx]
        outside = int(((y_c < margin_low) | (y_c > margin_high)).sum())
        print(f"  {name}: cnt from {y_c.min():.0f} to {y_c.max():.0f} -> "
              + ("fits in the range  [OK]" if outside == 0 else f"WARNING: {outside} hour(s) outside the range"))
    print("\nThese values serve the final models. In the walk-forward validation the network")
    print("recomputes mean, std, minimum and maximum with the training set of EACH fold.")

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------
    destination.mkdir(parents=True, exist_ok=True)
    fmt = f"%.{a.decimals}f"

    def save(name, M, format=fmt):
        np.savetxt(destination / name, M, fmt=format, delimiter=" ")
        print(f"  {name:<22} {M.shape[0]:>5} x {M.shape[1]:>3}"
              f"   {(destination / name).stat().st_size / 1024:>8.1f} KB")

    title(f"Files written to {destination.name}")
    for prefix, idx in (("train", idx_tr), ("test", idx_te), ("week", idx_week)):
        save(f"{prefix}_inputs.txt", Xv[idx])
        save(f"{prefix}_outputs.txt", y[idx].reshape(-1, 1), "%d")

    with open(destination / "columns.txt", "w", encoding="utf-8") as f:
        f.write("# index name zscore(1=yes, 0=stays at 0/1 or sine/cosine)\n")
        for j, (c, z) in enumerate(zip(X.columns, normalize)):
            f.write(f"{j} {c} {int(z)}\n")

    with open(destination / "scale.txt", "w", encoding="utf-8") as f:
        f.write("# parameters of the full training set (used by the final models)\n")
        f.write(f"# derived only from the {len(idx_tr)} training hours ({dates.iloc[idx_tr[0]]:%Y-%m-%d} to {dates.iloc[idx_tr[-1]]:%Y-%m-%d})\n")
        f.write(f"scenario {a.scenario}\nprotocol {a.protocol}\n")
        f.write(f"target_name {TARGET}\n")
        f.write(f"target_lo {lo:.12f}\ntarget_hi {hi:.12f}\n")
        f.write(f"target_min {TARGET_MIN}\ntarget_max {TARGET_MAX}\n")
        f.write(f"n_train {len(idx_tr)}\nn_test {len(idx_te)}\nn_week {len(idx_week)}\n")
        f.write(f"final_week {FINAL_WEEK[0]} {FINAL_WEEK[1]}\n")
        f.write("# variable mean std\n")
        for c, m, d in zip(cols_norm, mean, std):
            f.write(f"var {c} {m:.12f} {d:.12f}\n")

    # For the reference predictors: the mean by hour x day type needs
    # hr and workingday; the seasonal naive uses the cnt of the same hour yesterday.
    # series.txt follows the order training + final test (it is what the network indexes);
    # the final validation week goes into a separate file.
    for file, parts in (("series.txt", (("train", idx_tr), ("test", idx_te))),
                        ("week_series.txt", (("week", idx_week),))):
        with open(destination / file, "w", encoding="utf-8") as f:
            f.write("# datetime cnt hr workingday cnt_yesterday split\n")
            for split, idx in parts:
                for r in df.iloc[idx].itertuples():
                    f.write(f"{r.datetime:%Y-%m-%dT%H} {r.cnt} {r.hr} {r.workingday} "
                            f"{int(r.cnt_lag_24h)} {split}\n")
    print("  columns.txt, scale.txt, series.txt, week_series.txt")

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    title("VERIFICATION")
    ok = True
    for name, cond in [
        ("training + final test + week (+ not used) = total",
         len(idx_tr) + len(idx_te) + len(idx_week) + not_used == n),
        ("final week complete (168 h)", len(idx_week) == 168),
        ("final week after training", len(idx_week) and idx_week[0] > idx_tr[-1]),
        ("no missing values in the inputs", not np.isnan(Xv).any()),
        ("chronological order", dates.is_monotonic_increasing),
        ("final test after training", idx_te[0] > idx_tr[-1]),
        ("casual/registered out of the inputs",
         not any(c in X.columns for c in FORBIDDEN_COLUMNS)),
    ]:
        ok &= bool(cond)
        print(f"  {name:<40} [{'OK' if cond else 'FAILED'}]")

    n_hidden = -(-(X.shape[1] + 1) // 2)
    print(f"\nDerived topology....: {X.shape[1]} -> {n_hidden} -> 1")
    print(f"  hidden layer = ceiling of ({X.shape[1]}+1)/2 = {(X.shape[1] + 1) / 2}")
    print(f"\nNext step:\n  python 03_train_network.py --params params_exp01_{a.scenario}.txt")
    print("\nDone." if ok else "\nWARNING: a verification check failed.")


if __name__ == "__main__":
    main()
