"""Score models next to the naive baselines: one function per table or plot."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASELINES = {
    "Same hour yesterday": "demand_lag_24h",
    "Same hour last week": "demand_lag_168h",
    "Mean of yesterday and last week": None,
}
BASE_COLS = ["datetime_local", "hour", "day_of_week", "is_holiday", "temperature_2m",
             "temperature_2m_observed", "CDH_observed", "demand_mwh", "cdh_change_24h",
             "prev_day_imputed_hours", "prev_day_max_temp"]
DAY_TYPES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Holiday"]
# Fixed colour per series: baselines keep theirs, trained models take these in order.
BASELINE_COLORS = {
    "Same hour yesterday": "#f47230",
    "Same hour last week": "#00b894",
    "Mean of yesterday and last week": "#8e63ce",
}
MODEL_COLORS = ["#257de0", "#6a4ce2", "#ee7fac"]


def prepare(df, predictions=None):
    """Rows to score (imputed hours removed) with one prediction column per series.
    predictions: {"model name": y_pred}, same row order as df. Baselines are always added."""
    df = df.copy()
    t = pd.to_datetime(df["datetime_utc"])
    # Retrospective error analysis uses actual weather, kept separate from model features.
    cdh = df.set_index(t)["CDH_observed"]
    # observed change in cooling need at the target hour vs. the same hour yesterday
    df["cdh_change_24h"] = cdh.to_numpy() - cdh.reindex(t - pd.Timedelta(hours=24)).to_numpy()
    # previous day, from all its hours: imputed demand hours (they feed the lags) and max temperature
    day = df["datetime_local"].dt.normalize()
    prev = day - pd.Timedelta(days=1)
    df["prev_day_imputed_hours"] = prev.map(df.groupby(day)["demand_is_imputed"].sum()).fillna(0).astype(int)
    df["prev_day_max_temp"] = prev.map(df.groupby(day)["temperature_2m_observed"].max())

    keep = ~df["demand_is_imputed"].astype(bool)
    ev = df.loc[keep, BASE_COLS].copy()
    for name, y_pred in (predictions or {}).items():
        ev[name] = np.asarray(y_pred, dtype=float)[keep.to_numpy()]
    for name, col in BASELINES.items():
        if col is None:
            ev[name] = (ev["Same hour yesterday"] + ev["Same hour last week"]) / 2
        else:
            ev[name] = df.loc[keep, col]
    print(f"{df['split'].iloc[0]}: {len(ev):,} hours scored, {(~keep).sum()} imputed hours excluded")
    return ev


def _series(ev, last_week=True):
    """Prediction columns -> colour: trained models first, then the baselines."""
    models = [c for c in ev.columns if c not in BASE_COLS and c not in BASELINES]
    out = dict(zip(models, MODEL_COLORS)) | BASELINE_COLORS
    if not last_week:
        out.pop("Same hour last week")
    return out


def _abs_err(ev, last_week=True):
    return pd.DataFrame({n: (ev[n] - ev["demand_mwh"]).abs() for n in _series(ev, last_week)})


def _day_type(ev):
    return ev["day_of_week"].map(dict(enumerate(DAY_TYPES))).where(ev["is_holiday"] == 0, "Holiday")


# ---------- tables ----------

def peak_hours(y, datetime_local):
    """Index labels of each complete local day's highest-demand hour (days with missing hours skipped)."""
    local_day = datetime_local.dt.normalize()
    observed_hours = local_day.value_counts().sort_index()

    # A complete local day has 23, 24, or 25 UTC hours around DST changes.
    days = pd.DatetimeIndex(observed_hours.index)
    day_starts = days.tz_localize("America/New_York")
    day_ends = (days + pd.DateOffset(days=1)).tz_localize("America/New_York")
    expected_hours = (
        (day_ends.tz_convert("UTC") - day_starts.tz_convert("UTC")).total_seconds() / 3600
    ).astype(int)
    complete_days = observed_hours.index[observed_hours.to_numpy() == expected_hours]
    complete_mask = local_day.isin(complete_days)
    return y.loc[complete_mask].groupby(local_day.loc[complete_mask]).idxmax().to_numpy()


def metrics_table(ev):
    """All six plan metrics, one row per series. Errors are prediction - actual, in MWh."""
    y = ev["demand_mwh"]
    peaks = peak_hours(y, ev["datetime_local"])
    ref_mae = (ev["Same hour last week"] - y).abs().mean()
    rows = {}
    for name in _series(ev):
        err = ev[name] - y
        rows[name] = {
            "MAE": err.abs().mean(),
            "RMSE": np.sqrt((err ** 2).mean()),
            "MAPE (%)": (err.abs() / y).mean() * 100,
            "Mean error": err.mean(),
            "Improvement (%)": (1 - err.abs().mean() / ref_mae) * 100,
            "Peak MAE": err.loc[peaks].abs().mean(),
        }
    return pd.DataFrame(rows).T.round(2)


def error_concentration(ev):
    """Share of hours vs share of total absolute error for the segments where persistence fails."""
    segments = {
        "Mondays + Saturdays": _day_type(ev).isin(["Mon", "Sat"]),
        "Holidays": ev["is_holiday"] == 1,
        "Summer afternoons (Jun-Aug, 12-19h)": ev["datetime_local"].dt.month.isin([6, 7, 8])
                                               & ev["hour"].between(12, 19),
    }
    err = _abs_err(ev)
    table = pd.DataFrame({seg: {"% of hours": m.mean() * 100,
                                **{f"% of error: {n}": err.loc[m, n].sum() / err[n].sum() * 100 for n in err}}
                          for seg, m in segments.items()}).T
    return table.round(1)


def worst_days(ev, n=5):
    """The n days "same hour yesterday" missed most: weather, input quality, daily MAE, biggest miss."""
    day = ev["datetime_local"].dt.date
    err = ev["Same hour yesterday"] - ev["demand_mwh"]
    table = pd.DataFrame({
        "max temp day before (°C)": ev.groupby(day)["prev_day_max_temp"].first(),
        "max temp (°C)": ev.groupby(day)["temperature_2m_observed"].max(),
        "imputed hours day before": ev.groupby(day)["prev_day_imputed_hours"].first(),
        "biggest miss of yesterday (MWh)": err.groupby(day).agg(lambda e: e[e.abs().idxmax()]),
    }).join(_abs_err(ev).groupby(day).mean().add_prefix("daily MAE: "))
    return table.sort_values("daily MAE: Same hour yesterday", ascending=False).head(n).round(1)


# ---------- plots ----------

def _new_plot(title, ylabel, xlabel=None):
    fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
    ax.set(title=title, ylabel=ylabel, xlabel=xlabel)
    ax.grid(axis="y", color="#e6e6e6")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _lines(ax, table, colors, **kw):
    for name, color in colors.items():
        ax.plot(table.index, table[name], color=color, lw=2, label=name, **kw)
    ax.legend(frameon=False)
    plt.show()


def plot_metrics(table, metrics=("MAE", "RMSE", "Peak MAE")):
    """Bar chart of the main metrics from metrics_table, one bar per series (lower is better)."""
    colors = dict(zip([n for n in table.index if n not in BASELINE_COLORS], MODEL_COLORS)) | BASELINE_COLORS
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 0.5 * len(table) + 1.5),
                             sharey=True, constrained_layout=True)
    for ax, metric in zip(axes, metrics):
        values = table[metric]
        ax.barh(values.index, values, color=[colors[n] for n in values.index])
        for y, v in enumerate(values):
            ax.text(v, y, f" {v:.0f}", va="center", fontsize=9)
        ax.set(title=metric, xlabel="MWh")
        ax.set_xlim(0, values.max() * 1.15)
        ax.grid(axis="x", color="#e6e6e6")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    plt.show()


def plot_error_by_hour(ev):
    """MAE for each hour of the day."""
    table = _abs_err(ev).groupby(ev["hour"]).mean()
    ax = _new_plot("MAE by hour of day", "MAE (MWh)", "Hour (New York time)")
    ax.set_xticks(range(0, 24, 2))
    _lines(ax, table, _series(ev))
    return table.round(0)


def plot_error_by_day_type(ev):
    """MAE by day of week, holidays apart."""
    table = _abs_err(ev).groupby(_day_type(ev)).mean().reindex(DAY_TYPES)
    colors = _series(ev)
    width = 0.8 / len(colors)
    ax = _new_plot("MAE by day type", "MAE (MWh)")
    for i, (name, color) in enumerate(colors.items()):
        ax.bar(np.arange(len(DAY_TYPES)) + (i - (len(colors) - 1) / 2) * width, table[name],
               width=width * 0.9, color=color, label=name)
    ax.set_xticks(range(len(DAY_TYPES)), DAY_TYPES)
    ax.legend(frameon=False)
    plt.show()
    return table.round(0)


def plot_error_by_month(ev):
    """MAE for each month: a model is convincingly better only if it wins most months."""
    month = ev["datetime_local"].dt.to_period("M").dt.to_timestamp()
    table = _abs_err(ev).groupby(month).mean()
    _lines(_new_plot("MAE by month", "MAE (MWh)"), table, _series(ev), marker="o", markersize=4)
    table.index = table.index.strftime("%Y-%m")
    return table.round(0)


def plot_error_by_cooling_change(ev, min_hours=50):
    """Retrospective MAE vs. observed CDH change from the same hour yesterday.
    Bins with fewer than min_hours hours are dropped."""
    change = ev["cdh_change_24h"].abs().clip(upper=6).floordiv(1)  # 1 °C bins, 6+ pooled
    table = _abs_err(ev, last_week=False).groupby(change).mean()
    table.insert(0, "hours", change.value_counts())
    table = table[table["hours"] >= min_hours]
    bin_labels = {0: "0-1", 1: "1-2", 2: "2-3", 3: "3-4", 4: "4-5", 5: "5-6", 6: "6+"}
    table.index = table.index.map(bin_labels)
    ax = _new_plot("MAE vs observed change in cooling need", "MAE (MWh)",
                   "Observed change in cooling degree-hours vs. yesterday (°C)")
    _lines(ax, table, _series(ev, last_week=False), marker="o", markersize=4)
    return table.round(0)


def _plot_week(ev, center, title):
    """Actual vs trained models and same hour yesterday over 7 days; gaps where hours were imputed."""
    week = ev[(ev["datetime_local"] - center).abs() <= pd.Timedelta(days=3.5)]
    week = week.drop_duplicates("datetime_local").set_index("datetime_local")
    week = week.reindex(pd.date_range(week.index.min(), week.index.max(), freq="h"))  # NaN = gap
    ax = _new_plot(title, "Demand (MWh)")
    ax.plot(week.index, week["demand_mwh"], color="#191919", lw=2, label="Actual")
    _lines(ax, week, _series(ev, last_week=False))


def plot_peak_week(ev):
    """The week around the split's highest-demand hour."""
    peak_t = ev.loc[ev["demand_mwh"].idxmax(), "datetime_local"]
    _plot_week(ev, peak_t, f"Week of the peak demand hour ({peak_t:%Y-%m-%d %H:00})")


def plot_worst_week(ev):
    """The week around the day "same hour yesterday" missed most (same week for every model)."""
    day = ev["datetime_local"].dt.floor("D")
    worst = (ev["Same hour yesterday"] - ev["demand_mwh"]).abs().groupby(day).mean().idxmax()
    _plot_week(ev, worst + pd.Timedelta(hours=12), f"Week of the baseline's worst day ({worst:%Y-%m-%d})")
