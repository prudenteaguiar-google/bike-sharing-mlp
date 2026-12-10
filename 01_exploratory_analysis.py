"""Step 1: exploratory analysis of the Bike Sharing dataset (hourly records).

Writes figures to results/figures and tables to results/tables, and prints a summary.
Usage: python 01_exploratory_analysis.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import (TARGET, FORBIDDEN_COLUMNS, FIGURES_DIR, TABLES_DIR,
                      add_lags, load, lag_columns, holdout_split)

WEATHER_NAMES = {1: "1 Clear", 2: "2 Mist/cloudy", 3: "3 Light rain/snow", 4: "4 Heavy rain/snow"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = load()
    lines = []

    # --- Overview ----------------------------------------------------------------
    lines.append(f"Records: {len(df)} | columns: {df.shape[1] - 1} (without the derived datetime column)")
    lines.append(f"Period: {df['datetime'].min()} to {df['datetime'].max()}")

    # --- Missing data ------------------------------------------------------------
    missing = df.isna().sum().rename("missing").to_frame()
    missing.to_csv(TABLES_DIR / "eda_missing_values.csv")
    lines.append(f"Missing cells (NaN): {int(missing['missing'].sum())}")
    lines.append(f"Duplicate rows: {int(df.duplicated().sum())}")

    # "Hidden" missingness: hours that do not exist in the file.
    grid = pd.date_range(df["datetime"].min(), df["datetime"].max(), freq="h")
    missing_hours = grid.difference(df["datetime"])
    pd.Series(missing_hours, name="missing_hour").to_csv(TABLES_DIR / "eda_missing_hours.csv", index=False)
    days_with_gaps = pd.Series(missing_hours.normalize()).value_counts().sort_values(ascending=False)
    lines.append(f"Expected hours: {len(grid)} | present: {len(df)} | missing: {len(missing_hours)}")
    lines.append("Days with the most missing hours: "
                 + ", ".join(f"{d.date()} ({n}h)" for d, n in days_with_gaps.head(5).items()))

    # --- Descriptive statistics --------------------------------------------------
    numeric = ["temp", "atemp", "hum", "windspeed", "casual", "registered", TARGET]
    df[numeric].describe().T.to_csv(TABLES_DIR / "eda_statistics.csv")
    assert (df["casual"] + df["registered"] == df[TARGET]).all()
    lines.append(f"Confirmed: casual + registered = cnt in every row -> {FORBIDDEN_COLUMNS} excluded from the inputs")

    # --- Target distribution -----------------------------------------------------
    target = df[TARGET]
    lines.append(f"cnt: mean {target.mean():.1f}, median {target.median():.0f}, std {target.std():.1f}, "
                 f"min {target.min()}, max {target.max()}, skewness {target.skew():.2f}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(target, bins=60, color="#3b6ea5")
    ax[0].set(title="Distribution of cnt", xlabel="bikes rented in the hour", ylabel="frequency")
    ax[1].hist(np.log1p(target), bins=60, color="#5a9e6f")
    ax[1].set(title="Distribution of log(1 + cnt)", xlabel="log(1 + cnt)", ylabel="frequency")
    save(fig, "eda_01_target_distribution.png")

    # --- Time series and split ---------------------------------------------------
    # Same split as the preprocessing: only hours with all lags, and the
    # last 15% of them as the final test.
    used = add_lags(df)
    used = used[used[lag_columns()].notna().all(axis=1)].reset_index(drop=True)
    cut = holdout_split(len(used))
    parts = {"training (walk-forward)": used.iloc[:cut], "final test": used.iloc[cut:]}
    daily = df.groupby("dteday")[TARGET].sum()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.index, daily.values, lw=0.8, color="#333")
    for (name, part), color in zip(parts.items(), ("#3b6ea5", "#c0504d")):
        ax.axvspan(part["datetime"].iloc[0], part["datetime"].iloc[-1], alpha=0.15,
                   color=color, label=f"{name} ({len(part)} h)")
    ax.set(title="Daily total of rentals and temporal split", ylabel="rentals per day")
    ax.legend(loc="upper left")
    save(fig, "eda_02_daily_series_split.png")
    for name, part in parts.items():
        lines.append(f"{name:>23}: {len(part):5d} h, from {part['datetime'].iloc[0]} to "
                     f"{part['datetime'].iloc[-1]}, mean cnt {part[TARGET].mean():.1f}")

    # --- Hourly profile: working day x weekend/holiday ---------------------------
    profile = df.groupby(["workingday", "hr"])[TARGET].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(profile.index, profile[1], marker="o", ms=3, label="working day")
    ax.plot(profile.index, profile[0], marker="o", ms=3, label="weekend / holiday")
    ax.set(title="Mean rentals by hour of the day", xlabel="hour", ylabel="mean cnt", xticks=range(0, 24, 2))
    ax.legend()
    save(fig, "eda_03_hourly_profile.png")

    # --- Monthly seasonality by year ---------------------------------------------
    monthly = df.groupby(["yr", "mnth"])[TARGET].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(monthly.index, monthly[0], marker="o", label="2011")
    ax.plot(monthly.index, monthly[1], marker="o", label="2012")
    ax.set(title="Hourly mean of rentals by month", xlabel="month", ylabel="mean cnt", xticks=range(1, 13))
    ax.legend()
    save(fig, "eda_04_monthly_seasonality.png")

    # --- Weather: categories and temperature -------------------------------------
    weather_counts = df["weathersit"].map(WEATHER_NAMES).value_counts().sort_index()
    weather_counts.rename("hours").to_csv(TABLES_DIR / "eda_weather_categories.csv")
    lines.append("Hours by weather condition: " + "; ".join(f"{k}: {v}" for k, v in weather_counts.items()))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    groups = [df.loc[df["weathersit"] == k, TARGET] for k in sorted(WEATHER_NAMES)]
    ax[0].boxplot(groups, showfliers=False)
    ax[0].set_xticks(range(1, 5), [WEATHER_NAMES[k] for k in sorted(WEATHER_NAMES)], rotation=15)
    ax[0].set(title="cnt by weather condition", ylabel="cnt")
    ax[1].scatter(df["temp"] * 41, df[TARGET], s=2, alpha=0.2, color="#3b6ea5")
    ax[1].set(title="cnt x temperature", xlabel="temperature (°C, denormalized)", ylabel="cnt")
    save(fig, "eda_05_weather.png")

    # --- Correlations ------------------------------------------------------------
    cols = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit",
            "temp", "atemp", "hum", "windspeed", TARGET]
    corr = df[cols].corr()
    corr.to_csv(TABLES_DIR / "eda_correlations.csv")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson correlation")
    save(fig, "eda_06_correlations.png")
    lines.append(f"Correlation temp x atemp: {corr.loc['temp', 'atemp']:.3f}")
    lines.append("Largest correlations with cnt: " + ", ".join(
        f"{k} {v:+.2f}" for k, v in corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).head(5).items()))

    summary = "\n".join(lines)
    (TABLES_DIR / "eda_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
