"""
Table of the input ablation (exp18), for the report and the article.

Reads the results of exp18 (a network trained again WITHOUT each group of inputs)
and compares each one with the base of its protocol, in pairs (same fold and same
run, n = 100):

    delta = metric without the group - metric of the base     (positive = the group helps)

For each group: delta of RMSE and MAE, 95% CI of the RMSE delta, p of the paired
test (normal approximation), p corrected by Holm-Bonferroni within the
protocol, folds in which the network gets worse, and the final test (mean of the 10 models).
Classification, fixed before the results (decision log, exp18):
    important    delta > 0.5 and Holm p < 0.05
    harmful      delta < -0.5 and Holm p < 0.05
    dispensable  the rest (tie)

Outputs in docs/:
    input_ablation_table.md        formatted tables
    input_ablation_table.csv       the same numbers, without rounding
    input_ablation_by_fold.csv     mean RMSE delta per fold

Usage:  python ablation_table.py
"""

import csv
import importlib
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
GROUPS = importlib.import_module("03_train_network").INPUT_GROUPS

PROTOCOLS = {
    "standard": ("exp06_B_h14", "exp18_B_no_{}", "Standard protocol (walk-forward up to 13/09/2012; final test 13/09 to 31/12/2012)"),
    "xin": ("exp10_B_xin", "exp18_B_xin_no_{}", "Xin protocol (training up to Oct/2011; final test = the whole of 2012)"),
}
LABEL = {
    "recent_demand": "Recent demand (t−1, t−2, t−3 h)",
    "lagged_demand": "Lagged demand (t−24 h, t−168 h)",
    "demand": "All past demand (5 lags)",
    "weather": "Weather (temp, atemp, hum, wind)",
    "weather_situation": "Weather situation (weathersit)",
    "hour": "Hour of day",
    "weekday": "Day of week",
    "day_type": "Day type (holiday, working day)",
    "annual_seasonality": "Annual seasonality (month, season)",
    "year": "Year (2012)",
}


def read_runs(name: str) -> dict[tuple[int, int], dict]:
    with (ROOT / f"results_{name}" / "runs.csv").open(encoding="utf-8") as f:
        return {(int(r["fold"]), int(r["run"])): r for r in csv.DictReader(f)}


def final_test(name: str) -> tuple[float, float]:
    with (ROOT / f"results_{name}" / "test_predictions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    e = np.array([float(r["predicted"]) - float(r["actual"]) for r in rows])
    return float(np.sqrt((e ** 2).mean())), float(np.abs(e).mean())


def paired(d: np.ndarray) -> tuple[float, float, float, float]:
    """(mean, lower and upper limit of the 95% CI, two-sided p) -- normal approximation."""
    se = d.std(ddof=1) / math.sqrt(len(d))
    z = d.mean() / se if se > 0 else 0.0
    return float(d.mean()), float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se), \
        math.erfc(abs(z) / math.sqrt(2))


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, largest = [0.0] * len(ps), 0.0
    for pos, i in enumerate(order):
        largest = max(largest, min(1.0, (len(ps) - pos) * ps[i]))
        adjusted[i] = largest
    return adjusted


def classify(delta: float, p_holm: float) -> str:
    if p_holm < 0.05 and delta > 0.5:
        return "important"
    if p_holm < 0.05 and delta < -0.5:
        return "harmful"
    return "dispensable"


def analyze(protocol: str) -> tuple[dict, list[dict]]:
    base_name, pattern, _ = PROTOCOLS[protocol]
    base = read_runs(base_name)
    keys = sorted(base)
    b_rmse = np.array([float(base[c]["rmse"]) for c in keys])
    b_mae = np.array([float(base[c]["mae"]) for c in keys])
    ft_rmse, ft_mae = final_test(base_name)
    base_info = {"name": base_name, "rmse": b_rmse.mean(), "rmse_sd": b_rmse.std(ddof=1),
                 "mae": b_mae.mean(), "ft_rmse": ft_rmse, "ft_mae": ft_mae}

    rows = []
    for g in GROUPS:
        name = pattern.format(g)
        if not (ROOT / f"results_{name}" / "runs.csv").is_file():
            continue
        r = read_runs(name)
        if sorted(r) != keys:
            raise ValueError(f"{name}: (fold, run) pairs different from the base")
        rmse = np.array([float(r[c]["rmse"]) for c in keys])
        mae = np.array([float(r[c]["mae"]) for c in keys])
        d_rmse, ci_low, ci_high, p = paired(rmse - b_rmse)
        d_mae, _, _, p_mae = paired(mae - b_mae)
        folds = sorted({c[0] for c in keys})
        by_fold = {f: float(np.mean([rmse[i] - b_rmse[i] for i, c in enumerate(keys) if c[0] == f]))
                   for f in folds}
        fr, fm = final_test(name)
        rows.append({
            "protocol": protocol, "group": g, "label": LABEL[g],
            "rmse": rmse.mean(), "rmse_sd": rmse.std(ddof=1), "mae": mae.mean(),
            "d_rmse": d_rmse, "ci_low": ci_low, "ci_high": ci_high, "p": p,
            "d_rmse_pct": 100 * d_rmse / b_rmse.mean(),
            "d_mae": d_mae, "p_mae": p_mae,
            "folds_worse": sum(v > 0 for v in by_fold.values()), "n_folds": len(folds),
            "by_fold": by_fold,
            "ft_rmse": fr, "ft_mae": fm, "ft_d_rmse": fr - ft_rmse, "ft_d_mae": fm - ft_mae,
        })
    for row, ph in zip(rows, holm([l["p"] for l in rows])):
        row["p_holm"] = ph
        row["class"] = classify(row["d_rmse"], ph)
    return base_info, rows


def fmt(v: float, places: int = 2, sign: bool = False) -> str:
    s = f"{v:+.{places}f}" if sign else f"{v:.{places}f}"
    return s.replace("-", "−")


def fmt_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else fmt(p, 3)


def main() -> None:
    results = {p: analyze(p) for p in PROTOCOLS}
    # order of the rows: importance in the standard protocol (largest delta first)
    order = [l["group"] for l in sorted(results["standard"][1], key=lambda l: -l["d_rmse"])]

    md = ["# Input ablation by group (exp18)", "",
          "MLP network 53-14-1 (standard protocol) and 52-14-1 (Xin protocol), sigmoid, level target,",
          "500 epochs, rate 0.10, momentum 0.90, batch 16. Each row is the network trained again, from scratch,",
          "**without** one group of inputs, with the same 14 hidden neurons and the same seeds as the base.",
          "Walk-forward validation 10 folds × 10 runs; paired comparison (same fold and run, n = 100).",
          "",
          "**Δ = metric without the group − metric of the base. Positive Δ = the network gets worse without the group = the group is useful.**",
          "95% CI of the ΔRMSE by the normal approximation; two-sided p of the paired test; Holm p = corrected by",
          "Holm-Bonferroni for the comparisons of the protocol. Classification (fixed before the results):",
          "important = Δ > 0.5 and Holm p < 0.05; harmful = Δ < −0.5 and Holm p < 0.05; dispensable = tie.",
          "Final test: mean prediction of the 10 final models, for the record only (the decision is by the validation).", ""]

    for prot, (base_name, _, title) in PROTOCOLS.items():
        info, rows = results[prot]
        by_group = {l["group"]: l for l in rows}
        md += [f"## {title}", "",
               f"Base: {base_name} — validation RMSE {fmt(info['rmse'])} ± {fmt(info['rmse_sd'])}, "
               f"MAE {fmt(info['mae'])}; final test RMSE {fmt(info['ft_rmse'])}, MAE {fmt(info['ft_mae'])}.", "",
               "| Group removed | Cols. | Val. RMSE | ΔRMSE | 95% CI | Δ% | p | Holm p | ΔMAE | Folds worse | "
               "Final test RMSE (Δ) | Final test MAE (Δ) | Class |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for g in order:
            if g not in by_group:
                continue
            l = by_group[g]
            md.append(
                f"| {l['label']} | {len(GROUPS[g])} | {fmt(l['rmse'])} ± {fmt(l['rmse_sd'])} | "
                f"**{fmt(l['d_rmse'], sign=True)}** | [{fmt(l['ci_low'], sign=True)}; {fmt(l['ci_high'], sign=True)}] | "
                f"{fmt(l['d_rmse_pct'], 1, True)}% | {fmt_p(l['p'])} | {fmt_p(l['p_holm'])} | "
                f"{fmt(l['d_mae'], sign=True)} | {l['folds_worse']}/{l['n_folds']} | "
                f"{fmt(l['ft_rmse'])} ({fmt(l['ft_d_rmse'], sign=True)}) | "
                f"{fmt(l['ft_mae'])} ({fmt(l['ft_d_mae'], sign=True)}) | {l['class']} |")
        md.append("")

    md += ["## Validation ΔRMSE by fold (without the group − base; positive = worse)", ""]
    for prot, (_, _, title) in PROTOCOLS.items():
        rows = {l["group"]: l for l in results[prot][1]}
        if not rows:
            continue
        folds = sorted(next(iter(rows.values()))["by_fold"])
        md += [f"**{title.split(' (')[0]}**", "",
               "| Group | " + " | ".join(f"F{f}" for f in folds) + " |",
               "|---|" + "---|" * len(folds)]
        for g in order:
            if g in rows:
                md.append(f"| {rows[g]['label']} | "
                          + " | ".join(fmt(rows[g]["by_fold"][f], 1, True) for f in folds) + " |")
        md.append("")

    docs = ROOT / "docs"
    (docs / "input_ablation_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    fields = ["protocol", "group", "label", "rmse", "rmse_sd", "mae", "d_rmse", "ci_low", "ci_high",
              "d_rmse_pct", "p", "p_holm", "d_mae", "p_mae", "folds_worse", "n_folds",
              "ft_rmse", "ft_mae", "ft_d_rmse", "ft_d_mae", "class"]
    with (docs / "input_ablation_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["base"] + fields)
        for prot in PROTOCOLS:
            info, rows = results[prot]
            for l in rows:
                w.writerow([info["name"]] + [l[c] for c in fields])
    with (docs / "input_ablation_by_fold.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "group", "fold", "d_rmse"])
        for prot in PROTOCOLS:
            for l in results[prot][1]:
                for fo, v in l["by_fold"].items():
                    w.writerow([prot, l["group"], fo, v])

    n = sum(len(results[p][1]) for p in PROTOCOLS)
    print(f"{n} groups x protocol -> docs/input_ablation_table.md / .csv, docs/input_ablation_by_fold.csv")


if __name__ == "__main__":
    main()
