"""
Step 5 (exp05): combination of two networks by the simple mean of the predictions.

Why combine
-----------
exp01 (target = level) and exp04 (target = change with respect to last week)
make errors in different ways: the first is more accurate in a stable regime, the
second is more robust when the system grows. The mean of two predictors
with weakly correlated errors tends to err less than each of them.

The weight is FIXED at 50/50, decided before seeing any result. Choosing the
weight by looking at the validation would be one more tuning; by looking at the final test, it would be
leakage.

Nothing is trained here. The script reads the predictions written by 03_train_network.py:
    validation_predictions.csv  each validation hour, in each fold and run
    test_predictions.csv        each final-test hour, in each final model
and combines them hour by hour:
    validation: run i of fold f of A with run i of fold f of B
                (100 pairs -> 100 combined "runs")
    final test: model i of A with model i of B, and the mean of the sets

The output has the same format as the network results folders, so that
overview.py compares the combination with the other experiments.

Usage
-----
    python 05_combine.py --a results_exp01_B --b results_exp04_B --output results_exp05_B
"""

import argparse
import csv
import importlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

net = importlib.import_module("03_train_network")
metrics, statistics = net.metrics, net.statistics

ROOT = Path(__file__).parent
KEYS = ["rmse", "mae", "r2", "u_mean", "u_seasonal"]


def read_report(folder: Path) -> dict:
    """'Name.....: value' lines of network_report.txt (the first of each name counts)."""
    fields = {}
    for line in (folder / "network_report.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z][^:]*?)\.{2,}:\s*(.+?)\s*(\[.*\])?$", line)
        if m:
            fields.setdefault(m.group(1).strip().lower(), m.group(2).strip())
    return fields


def read_csv(file: Path) -> list[dict]:
    with file.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Combines two networks by the mean of the predictions.")
    p.add_argument("--a", required=True, help="results folder of network A")
    p.add_argument("--b", required=True, help="results folder of network B")
    p.add_argument("--output", required=True)
    p.add_argument("--weight", type=float, default=0.5, help="weight of A (B receives 1 - weight)")
    a = p.parse_args()
    pa, pb, dest = ROOT / a.a, ROOT / a.b, ROOT / a.output
    w = a.weight

    cfg_a, cfg_b = read_report(pa), read_report(pb)
    for key in ("data folder", "folds (k)", "runs per fold", "initial fraction"):
        if cfg_a.get(key) != cfg_b.get(key):
            sys.exit(f"A and B differ in '{key}': {cfg_a.get(key)} x {cfg_b.get(key)}")

    # data and folds, for the references of each fold (fitted only with its training set)
    data_folder = ROOT / cfg_a["data folder"]
    series = net.read_series(data_folder / "series.txt")
    n_tr = len(net.np.loadtxt(data_folder / "train_outputs.txt", ndmin=1))
    k, fraction = int(cfg_a["folds (k)"]), float(cfg_a["initial fraction"])
    folds = net.walk_forward_blocks(n_tr, k, fraction)

    # ------------------------------------------------------------ validation
    val = {}
    for name, folder in (("a", pa), ("b", pb)):
        d = defaultdict(dict)
        for r in read_csv(folder / "validation_predictions.csv"):
            d[(int(r["fold"]), int(r["run"]))][int(r["index"])] = float(r["predicted"])
        val[name] = d
    if val["a"].keys() != val["b"].keys():
        sys.exit("A and B do not have the same folds and runs")

    times = defaultdict(float)
    for folder in (pa, pb):
        for r in read_csv(folder / "runs.csv"):
            times[(int(r["fold"]), int(r["run"]))] += float(r["training_time"])

    records = []
    for (n_fold, run) in sorted(val["a"]):
        tr, va = folds[n_fold - 1]
        pred_a = np.array([val["a"][(n_fold, run)][i] for i in va])
        pred_b = np.array([val["b"][(n_fold, run)][i] for i in va])
        pred = w * pred_a + (1 - w) * pred_b
        m = metrics(series["cnt"][va], pred, net.mean_reference(series, tr, va),
                    series["yesterday"][va])
        records.append({"fold": n_fold, "run": run, "seed": 0,
                        "epochs_run": 0, "early_stopped": 0, "final_error": 0.0,
                        "training_time": times[(n_fold, run)], "ms_per_epoch": 0.0,
                        "n_train": len(tr), "n_test": len(va), **m})

    # ------------------------------------------------------------ final test
    ta, tb = read_csv(pa / "test_predictions.csv"), read_csv(pb / "test_predictions.csv")
    if [r["datetime"] for r in ta] != [r["datetime"] for r in tb]:
        sys.exit("A and B do not have the same hours in the final test")
    models = [c for c in ta[0] if c.startswith("model_")]
    actual = np.array([float(r["actual"]) for r in ta])
    ref_mean = np.array([float(r["ref_hour_mean"]) for r in ta])
    ref_yest = np.array([float(r["ref_yesterday"]) for r in ta])
    comb_models = [w * np.array([float(r[c]) for r in ta]) + (1 - w) * np.array([float(r[c]) for r in tb])
                   for c in models]
    ens = (w * np.array([float(r["predicted"]) for r in ta])
           + (1 - w) * np.array([float(r["predicted"]) for r in tb]))
    m_ens = metrics(actual, ens, ref_mean, ref_yest)
    m_a = metrics(actual, np.array([float(r["predicted"]) for r in ta]))
    m_b = metrics(actual, np.array([float(r["predicted"]) for r in tb]))
    indiv = [metrics(actual, cm, ref_mean, ref_yest) for cm in comb_models]

    # correlation between the errors of A and B (the gain of the mean depends on it)
    error_a = actual - np.array([float(r["predicted"]) for r in ta])
    error_b = actual - np.array([float(r["predicted"]) for r in tb])
    corr = float(np.corrcoef(error_a, error_b)[0, 1])

    # ------------------------------------------------------------ output
    glob = {c: statistics([r[c] for r in records]) for c in KEYS}
    va_a = {c: statistics([float(r[c]) for r in read_csv(pa / "runs.csv")]) for c in KEYS}
    va_b = {c: statistics([float(r[c]) for r in read_csv(pb / "runs.csv")]) for c in KEYS}

    L = [f"COMBINATION (mean {w:.0%} A + {1 - w:.0%} B), scenario B",
         "=" * 72, "",
         f"Data...: {cfg_a['data folder']}",
         f"A.....: {a.a}  (network target: {cfg_a.get('network target', 'level')})",
         f"B.....: {a.b}  (network target: {cfg_b.get('network target', 'level')})", "",
         "PARAMETERS (common to A and B)", "-" * 72,
         f"Data folder.............: {cfg_a['data folder']}",
         f"Folds (k)...............: {k}",
         f"Runs per fold...........: {cfg_a['runs per fold']}",
         f"Initial fraction.......: {fraction}",
         f"Neural network..........: 2xmlp",
         f"Output activation.......: {cfg_a.get('output activation', 'sigmoid')}",
         f"Network target..........: combined", "",
         "CONFIGURATION", "-" * 72,
         f"Number of network inputs.............: {cfg_a['number of network inputs']}",
         f"Neurons in the hidden layer..........: {cfg_a['neurons in the hidden layer']}",
         f"Learning rate........................: {cfg_a['learning rate']}",
         f"Momentum.............................: {cfg_a['momentum']}",
         f"Batch size...........................: {cfg_a['batch size']}",
         f"Number of epochs.....................: {cfg_a['number of epochs']}", "",
         f"WALK-FORWARD VALIDATION ({len(records)} pairs of runs)", "-" * 72,
         f"{'Metric':<16}{'A':>18}{'B':>18}{'Combination':>18}"]
    for c in KEYS:
        L.append(f"{c:<16}{va_a[c]['mean']:>11.3f} +/- {va_a[c]['std']:<4.1f}"
                 f"{va_b[c]['mean']:>11.3f} +/- {va_b[c]['std']:<4.1f}"
                 f"{glob[c]['mean']:>11.3f} +/- {glob[c]['std']:<4.1f}")
    L += ["", f"FINAL TEST ({len(actual)} hours) -- mean of the models of each network", "-" * 72,
          f"{'Predictor':<28}{'RMSE':>9}{'MAE':>9}{'R2':>8}",
          f"{'A':<28}{m_a['rmse']:>9.2f}{m_a['mae']:>9.2f}{m_a['r2']:>8.3f}",
          f"{'B':<28}{m_b['rmse']:>9.2f}{m_b['mae']:>9.2f}{m_b['r2']:>8.3f}",
          f"{'Combination':<28}{m_ens['rmse']:>9.2f}{m_ens['mae']:>9.2f}{m_ens['r2']:>8.3f}",
          f"Correlation between the errors of A and B in the final test: {corr:.3f}"]
    text = "\n".join(L) + "\n"
    print(text)

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "network_report.txt").write_text(text, encoding="utf-8")
    columns = ["fold", "run", "seed", "epochs_run", "early_stopped",
               "final_error", "training_time", "ms_per_epoch", "n_train", "n_test", *KEYS]
    with open(dest / "runs.csv", "w", encoding="utf-8") as f:
        f.write(",".join(columns) + "\n")
        for r in records:
            f.write(",".join(str(r[c]) if isinstance(r[c], int) else f"{r[c]:.8f}"
                             for c in columns) + "\n")
    with open(dest / "test_predictions.csv", "w", encoding="utf-8") as f:
        f.write("datetime,actual,predicted,std_models,ref_hour_mean,ref_yesterday,"
                + ",".join(models) + "\n")
        std = np.std(comb_models, axis=0, ddof=1)
        for i, r in enumerate(ta):
            f.write(f"{r['datetime']},{actual[i]:.0f},{ens[i]:.3f},{std[i]:.3f},"
                    f"{ref_mean[i]:.3f},{ref_yest[i]:.0f},"
                    + ",".join(f"{cm[i]:.3f}" for cm in comb_models) + "\n")
    with open(dest / "walkforward_summary.txt", "w", encoding="utf-8") as f:
        f.write(f"COMBINATION -- {k} folds x {cfg_a['runs per fold']} pairs of runs\n")
        f.write("=" * 72 + "\n\n\n")
        f.write(f"{'Fold':>5}{'train':>8}{'valid':>7}{'RMSE':>9}{'STD':>8}{'MAE':>9}"
                f"{'R2':>8}{'U mean':>8}{'U yest':>8}\n")
        for n_fold in range(1, k + 1):
            regs = [r for r in records if r["fold"] == n_fold]
            e = {c: statistics([r[c] for r in regs]) for c in KEYS}
            f.write(f"{n_fold:>5}{regs[0]['n_train']:>8}{regs[0]['n_test']:>7}"
                    f"{e['rmse']['mean']:>9.2f}{e['rmse']['std']:>8.2f}{e['mae']['mean']:>9.2f}"
                    f"{e['r2']['mean']:>8.3f}{e['u_mean']['mean']:>8.3f}"
                    f"{e['u_seasonal']['mean']:>8.3f}\n")
    print(f"Written to {dest}")


if __name__ == "__main__":
    main()
