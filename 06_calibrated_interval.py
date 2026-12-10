"""
exp20: 80% prediction interval calibrated by the validation residuals.

No new training. Uses the predictions already written by the final configuration
(exp18, without month and season), in both protocols:

    validation_predictions.csv  -> residuals (mean of the runs per hour)
    test_predictions.csv        -> final prediction (mean of the 10 models)

Three methods, fixed before running (decision log, 11/11/2026):

    global    pred + [q10, q90] of the residual (actual - pred)
    band      the same quantiles within 5 bands of the prediction (quintiles of the
              prediction in the calibration): the error grows with the demand
    relative  pred + [q10, q90] x (pred + 10), with residual (actual - pred) / (pred + 10)

The lower limit is clipped at zero (a count is not negative).

Choice of the method WITHOUT touching the test: for k = 2..10, calibrates on folds 1..k-1
and evaluates on fold k. The smallest mean interval score wins (Gneiting and Raftery,
2007), with alpha = 0.2:

    IS = (upper - lower) + (2/alpha)(lower - y)[y < lower] + (2/alpha)(y - upper)[y > upper]

Then, a single time: calibrates with the whole validation and applies to the final test.

Usage
-----
    python 06_calibrated_interval.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
ALPHA = 0.2
Q_LOW, Q_HIGH = ALPHA / 2, 1 - ALPHA / 2
METHODS = ("global", "band", "relative")
PROTOCOLS = {
    "standard": "results_exp18_B_no_annual_seasonality",
    "xin": "results_exp18_B_xin_no_annual_seasonality",
}
DEST = ROOT / "results_exp20_calibrated_interval"


def calibrate(method: str, actual: np.ndarray, pred: np.ndarray) -> dict:
    """Parameters of the interval fitted only with (actual, pred) of the calibration."""
    if method == "global":
        r = actual - pred
        return {"q": np.quantile(r, [Q_LOW, Q_HIGH])}
    if method == "relative":
        r = (actual - pred) / (pred + 10)
        return {"q": np.quantile(r, [Q_LOW, Q_HIGH])}
    edges = np.quantile(pred, [0.2, 0.4, 0.6, 0.8])
    group = np.searchsorted(edges, pred)
    r = actual - pred
    return {"edges": edges,
            "q": np.array([np.quantile(r[group == g], [Q_LOW, Q_HIGH]) for g in range(5)])}


def apply(method: str, par: dict, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if method == "global":
        low, high = pred + par["q"][0], pred + par["q"][1]
    elif method == "relative":
        low, high = pred + par["q"][0] * (pred + 10), pred + par["q"][1] * (pred + 10)
    else:
        q = par["q"][np.searchsorted(par["edges"], pred)]
        low, high = pred + q[:, 0], pred + q[:, 1]
    return np.maximum(low, 0.0), np.maximum(high, 0.0)


def evaluate(actual: np.ndarray, low: np.ndarray, high: np.ndarray) -> dict:
    inside = (actual >= low) & (actual <= high)
    penalty = (2 / ALPHA) * (np.maximum(low - actual, 0) + np.maximum(actual - high, 0))
    return {"coverage": float(inside.mean() * 100), "width": float((high - low).mean()),
            "interval_score": float((high - low + penalty).mean()),
            "below": float((actual < low).mean() * 100), "above": float((actual > high).mean() * 100)}


def validation_mean(folder: Path) -> pd.DataFrame:
    v = pd.read_csv(folder / "validation_predictions.csv")
    return (v.groupby(["fold", "index"], as_index=False)
             .agg(datetime=("datetime", "first"), actual=("actual", "first"),
                  predicted=("predicted", "mean"), n_runs=("run", "count")))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    DEST.mkdir(exist_ok=True)
    lines = ["EXP20 -- 80% PREDICTION INTERVAL CALIBRATED BY THE VALIDATION RESIDUALS",
             "=" * 78, f"alpha = {ALPHA} (quantiles {Q_LOW:.2f} and {Q_HIGH:.2f}); lower limit clipped at zero",
             "Configuration: exp18, without month and season (the final configuration). No new training.", ""]
    chosen = {}
    for prot, name in PROTOCOLS.items():
        folder = ROOT / name
        val = validation_mean(folder)
        assert (val.n_runs == val.n_runs.max()).all(), "fold with missing runs"
        lines += [f"PROTOCOL {prot.upper()} ({name})", "-" * 78,
                  f"Validation residuals: {len(val)} hours, mean of {val.n_runs.max()} runs per hour", "",
                  "1. Choice of the method: calibrates on folds 1..k-1, evaluates on fold k (k = 2..10)",
                  f"{'Method':<10}{'Coverage %':>13}{'Width':>10}{'Int. score':>12}"
                  + "".join(f"{'f' + str(k):>8}" for k in range(2, 11))]
        means = {}
        for met in METHODS:
            res = []
            for k in range(2, 11):
                cal, ev = val[val.fold < k], val[val.fold == k]
                par = calibrate(met, cal.actual.to_numpy(), cal.predicted.to_numpy())
                low, high = apply(met, par, ev.predicted.to_numpy())
                res.append(evaluate(ev.actual.to_numpy(), low, high))
            means[met] = {c: float(np.mean([r[c] for r in res])) for c in res[0]}
            m = means[met]
            lines.append(f"{met:<10}{m['coverage']:>13.1f}{m['width']:>10.1f}{m['interval_score']:>12.1f}"
                         + "".join(f"{r['coverage']:>8.1f}" for r in res))
        best = min(METHODS, key=lambda mt: means[mt]["interval_score"])
        chosen[prot] = best
        lines += ["(columns f2..f10: coverage % in each evaluated fold)",
                  f"Chosen method (smallest mean interval score): {best}", ""]

        par = calibrate(best, val.actual.to_numpy(), val.predicted.to_numpy())
        te = pd.read_csv(folder / "test_predictions.csv")
        actual, pred = te.actual.to_numpy(), te.predicted.to_numpy()
        low, high = apply(best, par, pred)
        r = evaluate(actual, low, high)
        lines += [f"2. Final test ({len(te)} h, {te.datetime.iloc[0]} to {te.datetime.iloc[-1]}), method {best}",
                  f"   Coverage...........: {r['coverage']:.1f}%  (nominal 80%; below {r['below']:.1f}%, above {r['above']:.1f}%)",
                  f"   Mean width.........: {r['width']:.1f} bicycles",
                  f"   Interval score.....: {r['interval_score']:.1f}"]
        if best == "band":
            lines.append("   Prediction bands (edges): " + ", ".join(f"{b:.1f}" for b in par["edges"]))
            lines += [f"     band {g + 1}: [{q[0]:+.1f}; {q[1]:+.1f}]" for g, q in enumerate(par["q"])]
        else:
            lines.append(f"   Residual quantiles: [{par['q'][0]:+.3f}; {par['q'][1]:+.3f}]")
        # all methods also on the final test, for the record only (the choice has already been made)
        lines.append("   Record, all methods on the final test (not used to choose):")
        for met in METHODS:
            l2, h2 = apply(met, calibrate(met, val.actual.to_numpy(), val.predicted.to_numpy()), pred)
            rr = evaluate(actual, l2, h2)
            lines.append(f"     {met:<9} coverage {rr['coverage']:5.1f}%  width {rr['width']:6.1f}  IS {rr['interval_score']:6.1f}")
        # coverage by band of actual demand
        bands = [0, 100, 200, 400, 600, 732, 10000]
        lines.append("   Coverage by band of actual demand:")
        for lo, hi in zip(bands, bands[1:]):
            sel = (actual >= lo) & (actual < hi)
            if sel.any():
                rr = evaluate(actual[sel], low[sel], high[sel])
                lab = f"{lo}-{hi - 1}" if hi < 10000 else f"{lo}+"
                lines.append(f"     {lab:<9} {sel.sum():>5} h  coverage {rr['coverage']:5.1f}%  width {rr['width']:6.1f}")
        lines.append("")
        pd.DataFrame({"datetime": te.datetime, "actual": actual, "predicted": pred,
                      "lower": np.round(low, 3), "upper": np.round(high, 3)}
                     ).to_csv(DEST / f"interval_test_{prot}.csv", index=False)

    lines += ["Reference: Xin (2026), P10-P90 interval in 2012 (UCI): N-BEATS 44.84% / 57.47;",
              "XGBoost 59.14% / 74.84; Random Forest 70.72% / 123.05; TFT 72.14% / 142.95;",
              "Informer-lite 57.74% / 98.03; Transformer 46.14% / 89.74 (coverage / width)."]
    text = "\n".join(lines)
    (DEST / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
