"""
Comparative overview of the experiments with the network, against the benchmarks.

Reads the list in experiments.txt and, for each results folder, the files already
written by 03_train_network.py. It trains nothing.

    network_report.txt   configuration (topology, rate, momentum, batch, epochs)
    runs.csv             the 100 runs of the walk-forward validation
    test_predictions.csv predictions of each final model on the final test

Selection rule
--------------
The winning configuration is chosen by the walk-forward VALIDATION, never by the
final test. If we kept tuning the network while looking at the final test, it would stop
being a blind test: we would be fitting the network to the test, which is exactly the
leakage that all the rest of the method avoids. The final test only confirms.

Usage
-----
    python overview.py
    python overview.py --output overview.txt
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent

# Benchmarks from the literature (details and sources in docs/benchmarks.md).
# type: A = calendar and weather only; B = uses past demand; - = not reported.
# comparable: chronological split, like ours. Random splits give smaller
# errors because the model trains with hours neighbouring the test hours.
BENCHMARKS = [
    # source, model, type, split, MAE, RMSE, R2, comparable
    ("Xin (2026), Findings", "N-BEATS", "B", "training to Oct/2011, test 2012", 51.33, 75.88, None, True),
    ("Xin (2026), Findings", "Random Forest", "B", "training to Oct/2011, test 2012", 52.70, 88.21, None, True),
    ("Xin (2026), Findings", "XGBoost", "B", "training to Oct/2011, test 2012", 51.79, 89.13, None, True),
    ("Joan-Riveros (GitHub)", "Boosting", "A", "chronological, test Jul-Dec/2012", 43.11, 69.99, 0.899, True),
    ("Muminul-Hoque (GitHub)", "MLP (128, 64)", "A", "days 1-20 training, rest test", 34.48, 56.78, None, False),
    ("Sathishkumar & Cho (2020)", "CUBIST", "-", "not reported", 38.47, 58.83, 0.89, False),
    ("RafiqBUTEX (GitHub)", "Gradient Boosting", "-", "days 21+ test", 39.01, 63.06, 0.879, False),
    ("MaggieShang (GitHub)", "MLP (64, 32, 16)", "A", "random 20%", 33.68, 52.5, 0.910, False),
    ("GitHub (random CV)", "MLP", "A", "random cross-validation", 27.6, 45.2, 0.938, False),
    ("GitHub (count)", "Linear regression", "A", "chronological", 78.16, 105.01, None, True),
]


def read_registry(file: Path) -> list[tuple[str, str]]:
    exps = []
    for line in file.read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        folder, _, desc = (p.strip() for p in text.partition("|"))
        exps.append((folder, desc))
    return exps


def read_report(folder: Path) -> dict:
    """'Name.....: value' fields of network_report.txt (the first of each name counts)."""
    txt = (folder / "network_report.txt").read_text(encoding="utf-8")
    fields = {}
    for line in txt.splitlines():
        # a single dot is enough when the label almost fills the width (e.g. "Normalized max target...:")
        m = re.match(r"^([A-Za-z][^:]*?)\.+:\s*(.+?)\s*(\[.*\])?$", line)
        if m:
            fields.setdefault(m.group(1).strip().lower(), m.group(2).strip())
    m = re.search(r"scenario (\w)", txt)
    fields["scenario"] = m.group(1) if m else "?"
    return fields


def metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    error = actual - pred
    ss = float(((actual - actual.mean()) ** 2).sum())
    return {"rmse": float(np.sqrt((error ** 2).mean())), "mae": float(np.abs(error).mean()),
            "r2": 1.0 - float((error ** 2).sum()) / ss}


def read_experiment(folder: Path) -> dict:
    cfg = read_report(folder)
    with (folder / "runs.csv").open(encoding="utf-8") as f:
        val = list(csv.DictReader(f))

    def est(key):
        v = np.array([float(r[key]) for r in val])
        return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0

    with (folder / "test_predictions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    actual = np.array([float(r["actual"]) for r in rows])
    ens = np.array([float(r["predicted"]) for r in rows])
    models = [c for c in rows[0] if c.startswith("model_")]
    indiv = [metrics(actual, np.array([float(r[c]) for r in rows])) for c in models]
    ref_mean = metrics(actual, np.array([float(r["ref_hour_mean"]) for r in rows]))
    ref_yest = metrics(actual, np.array([float(r["ref_yesterday"]) for r in rows]))
    m_ens = metrics(actual, ens)

    return {
        "scenario": cfg["scenario"],
        "protocol": "xin" if cfg.get("data", "").endswith("_xin") else "standard",
        "topology": f"{cfg.get('number of network inputs', '?')}-"
                    f"{cfg.get('neurons in the hidden layer', '?')}-1",
        "rate": cfg.get("learning rate", "?"),
        "momentum": cfg.get("momentum", "?"),
        "batch": cfg.get("batch size", "?"),
        "epochs": cfg.get("number of epochs", "?"),
        "output": cfg.get("output activation", "sigmoid"),
        "network": cfg.get("neural network", "mlp"),
        # exp16: a target range other than the standard one (0.9) shows in the label (lvl/0.6)
        "target": ({"level": "level", "change_168h": "chg168", "relative_168h": "rel168",
                    "combined": "comb"}.get(cfg.get("network target", "level"), "?")
                   if cfg.get("normalized max target", "auto").split()[0] == "auto"
                   else "lvl/" + cfg["normalized max target"].split()[0]),
        "n_val": len(val),
        "val": {c: est(c) for c in ("rmse", "mae", "r2", "u_mean", "u_seasonal")},
        "time": sum(float(r["training_time"]) for r in val),
        "final": m_ens,
        "final_indiv": {c: (float(np.mean([m[c] for m in indiv])),
                            float(np.std([m[c] for m in indiv], ddof=1)) if len(indiv) > 1 else 0.0)
                        for c in ("rmse", "mae", "r2")},
        "u_mean": m_ens["rmse"] / ref_mean["rmse"],
        "u_yesterday": m_ens["rmse"] / ref_yest["rmse"],
        "ref_mean": ref_mean, "ref_yesterday": ref_yest,
        "n_test": len(actual),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Overview of the experiments against the benchmarks.")
    p.add_argument("--registry", default="experiments.txt")
    p.add_argument("--output", default="overview.txt")
    a = p.parse_args()

    registry = read_registry(ROOT / a.registry)
    exps, missing = [], []
    for folder, desc in registry:
        if (ROOT / folder / "network_report.txt").is_file():
            exps.append((folder.removeprefix("results_"), desc, read_experiment(ROOT / folder)))
        else:
            missing.append(folder)

    L = []
    w = 112
    L.append("=" * w)
    L.append("OVERVIEW OF THE EXPERIMENTS -- Bike Sharing (hour.csv), target cnt (bicycles per hour)")
    L.append("Walk-forward validation + held-out final test (13/09 to 31/12/2012, without 10 to 16/12)")
    L.append("The week of 10 to 16/12/2012 is the FINAL VALIDATION: it stays out of this overview and is")
    L.append("predicted only once, at the end, with the winning configuration (04_final_validation.py).")
    L.append("=" * w)

    # ------------------------------------------------------------ benchmarks
    L.append("\n1. BENCHMARKS FROM THE LITERATURE (details in docs/benchmarks.md)")
    L.append("-" * w)
    L.append(f"{'Source':<28}{'Model':<20}{'Type':>5}  {'Split':<34}{'MAE':>8}{'RMSE':>9}{'R2':>7}  Comparable")
    for source, model, kind, split, mae, rmse, r2, comp in BENCHMARKS:
        L.append(f"{source:<28}{model:<20}{kind:>5}  {split:<34}{mae:>8.2f}{rmse:>9.2f}"
                 f"{(f'{r2:.3f}' if r2 else '--'):>7}  {'yes' if comp else 'NO'}")
    L.append("Type: A = calendar and weather only;  B = uses past demand;  - = not reported.")
    L.append("Comparable = chronological split, like the one in this work. The others have a smaller")
    L.append("error by construction (the model trains with hours neighbouring the test hours).")

    target = {}
    for kind in ("A", "B"):
        cands = [b for b in BENCHMARKS if b[7] and b[2] == kind and b[1] != "Linear regression"]
        best = min(cands, key=lambda b: b[5])
        target[kind] = best
        L.append(f"  Target to beat in scenario {kind}: {best[1]} ({best[0]}) -- "
                 f"RMSE {best[5]:.2f}, MAE {best[4]:.2f}")
    L.append("  WARNING: the scenario B target uses another cut (tests the whole of 2012); the comparison")
    L.append("  will only be direct if the experiment is repeated with the same protocol.")

    # ------------------------------------------------------------ configurations
    L.append(f"\n2. CONFIGURATIONS TESTED")
    L.append("-" * w)
    L.append(f"{'Exp':<13}{'Scn':>4}{'Topology':>11}{'Rate':>7}{'Mom':>6}{'Batch':>6}{'Epochs':>8}"
             f"{'Net':>7}{'Output':>10}{'Target':>8}{'Trains':>9}{'Time(min)':>12}   Description")
    for name, desc, e in exps:
        L.append(f"{name:<13}{e['scenario']:>4}{e['topology']:>11}{e['rate']:>7}{e['momentum']:>6}"
                 f"{e['batch']:>6}{e['epochs']:>8}{e['network']:>7}{e['output']:>10}{e['target']:>8}{e['n_val']:>9}{e['time'] / 60:>12.1f}   {desc}")

    # ------------------------------------------------------------ validation
    L.append(f"\n3. WALK-FORWARD VALIDATION (mean +/- deviation of the runs) -- SELECTION CRITERION")
    L.append("-" * w)
    L.append(f"{'Exp':<13}{'RMSE':>18}{'MAE':>18}{'R2':>18}{'U hour mean':>15}{'U yest':>10}")
    for name, _, e in exps:
        v = e["val"]
        L.append(f"{name:<13}{v['rmse'][0]:>10.2f} +/- {v['rmse'][1]:<5.2f}"
                 f"{v['mae'][0]:>10.2f} +/- {v['mae'][1]:<5.2f}"
                 f"{v['r2'][0]:>10.4f} +/- {v['r2'][1]:<5.3f}"
                 f"{v['u_mean'][0]:>13.3f}{v['u_seasonal'][0]:>12.3f}")
    # comparing validations only makes sense within the same protocol (same training set)
    for scn in ("A", "B"):
        for prot in ("standard", "xin"):
            of_scn = [(n, e) for n, _, e in exps
                      if e["scenario"] == scn and e["protocol"] == prot]
            if of_scn:
                n, e = min(of_scn, key=lambda x: x[1]["val"]["rmse"][0])
                L.append(f"  Best in validation, scenario {scn}, protocol {prot}: {n} "
                         f"(RMSE {e['val']['rmse'][0]:.2f})")

    # ------------------------------------------------------------ final test
    L.append(f"\n4. FINAL TEST -- ONLY CONFIRMS, NOT USED TO CHOOSE")
    L.append("-" * w)
    L.append("standard protocol: 13/09 to 31/12/2012 without 10-16/12;  xin protocol: whole of 2012 "
             "without 10-16/12 (training to Oct/2011)")
    L.append(f"{'Exp':<13}{'Hours':>6}{'RMSE ens.':>11}{'MAE ens.':>11}{'R2 ens.':>10}"
             f"{'RMSE individual':>22}{'U mean':>8}{'U yest':>8}   vs scenario target (RMSE / MAE)")
    for name, _, e in exps:
        f, fi = e["final"], e["final_indiv"]
        b = target.get(e["scenario"])
        comp = (f"{f['rmse'] - b[5]:+7.2f} / {f['mae'] - b[4]:+7.2f}  "
                f"({'BETTER' if f['rmse'] < b[5] and f['mae'] < b[4] else 'worse'} than {b[1]}"
                f"{'' if e['protocol'] == 'xin' or e['scenario'] == 'A' else ', different protocol'})"
                if b else "--")
        L.append(f"{name:<13}{e['n_test']:>6}{f['rmse']:>11.2f}{f['mae']:>11.2f}{f['r2']:>10.4f}"
                 f"{fi['rmse'][0]:>14.2f} +/- {fi['rmse'][1]:<5.2f}"
                 f"{e['u_mean']:>8.3f}{e['u_yesterday']:>8.3f}   {comp}")
    L.append("\nReferences on the same final test of each experiment (RMSE / MAE / R2):")
    for name, _, e in exps:
        L.append(f"  {name:<13} hour x working-day mean {e['ref_mean']['rmse']:7.2f} / "
                 f"{e['ref_mean']['mae']:6.2f} / {e['ref_mean']['r2']:.3f}    "
                 f"same hour yesterday {e['ref_yesterday']['rmse']:7.2f} / {e['ref_yesterday']['mae']:6.2f}"
                 f" / {e['ref_yesterday']['r2']:.3f}")
    L.append("ens. = mean of the predictions of the final models; individual = mean +/- deviation "
             "of the single models.")

    if missing:
        L.append(f"\nRegistered but without results (not run yet): {', '.join(missing)}")
    L.append("\n" + "=" * w)
    L.append("Rule: the configuration is chosen by the validation (section 3). The final test (section 4)")
    L.append("only confirms; tuning the network while looking at the final test would turn it into training.")
    L.append("=" * w)

    text = "\n".join(L) + "\n"
    (ROOT / a.output).write_text(text, encoding="utf-8")
    print(text)
    print(f"Written to {ROOT / a.output}")


if __name__ == "__main__":
    main()
