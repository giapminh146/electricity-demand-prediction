"""Score models next to the naive baselines: one function per table or plot."""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASELINES = {
    "Same hour yesterday": "demand_lag_24h",
    "Same hour last week": "demand_lag_168h",
}
BASE_COLS = ["datetime_local", "hour", "day_of_week", "is_holiday", "temperature_2m",
             "temperature_2m_observed", "CDH_observed", "demand_mwh", "cdh_change_24h",
             "prev_day_imputed_hours", "prev_day_max_temp"]
DAY_TYPES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Holiday"]
# Fixed colour per series, so a model keeps its colour in every plot and notebook however many
# models are shown. Hues from a colour-blind-checked categorical palette. Baselines are also drawn
# dashed (lines) or hatched (bars), so they never rely on colour alone.
BASELINE_COLORS = {
    "Same hour yesterday": "#f47230",   # orange
    "Same hour last week": "#00b894",   # aqua
}
MODEL_COLORS = {
    "LightGBM": "#257de0",              # blue
    "Random Forest": "#6a4ce2",         # violet
    "Ridge": "#ee7fac",                 # magenta
    "Linear regression": "#008a17",     # green
}
SPARE_COLORS = ["#ec4647", "#f2a600", "#191919"]   # red, yellow, black: for any other model
GROUP_COLORS = {"Past demand": "#257de0", "Calendar": "#6a4ce2", "Weather": "#f47230"}   # as 02_eda


def series_colors(names):
    """Colour for each series name: fixed for baselines and known models, spare colours in order otherwise."""
    spare = iter(c for c in SPARE_COLORS if c not in MODEL_COLORS.values())
    return {n: BASELINE_COLORS.get(n) or MODEL_COLORS.get(n) or next(spare) for n in names}


def _line_style(name):
    return "--" if name in BASELINES else "-"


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
        ev[name] = df.loc[keep, col]
    print(f"{df['split'].iloc[0]}: {len(ev):,} hours scored, {(~keep).sum()} imputed hours excluded")
    return ev


def _series(ev, last_week=True):
    """Prediction columns -> colour: trained models first, then the baselines."""
    models = [c for c in ev.columns if c not in BASE_COLS and c not in BASELINES]
    out = series_colors(models + list(BASELINES))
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
    """All six plan metrics, one row per series. Errors are prediction - actual, in MWh.
    Improvement is relative to the stronger baseline, same hour yesterday (lower MAE on validation)."""
    y = ev["demand_mwh"]
    peaks = peak_hours(y, ev["datetime_local"])
    ref_mae = (ev["Same hour yesterday"] - y).abs().mean()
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


SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def error_by_season(ev):
    """MAE per meteorological season (Dec-Feb winter, ...), one column per series."""
    season = ev["datetime_local"].dt.month.map(SEASONS)
    table = _abs_err(ev).groupby(season).mean().reindex(["Winter", "Spring", "Summer", "Autumn"])
    return table.T.round(0)


def error_by_condition(ev, extreme=0.05):
    """Number of hours and MAE of every series on the difficult subsets of the test period.
    Hottest / coldest use the observed temperature at the target hour (top / bottom `extreme` share)."""
    temp = ev["temperature_2m_observed"]
    subsets = {
        "All hours": pd.Series(True, index=ev.index),
        "Daily peak hours": ev.index.isin(peak_hours(ev["demand_mwh"], ev["datetime_local"])),
        f"Hottest {extreme:.0%} of hours": temp >= temp.quantile(1 - extreme),
        f"Coldest {extreme:.0%} of hours": temp <= temp.quantile(extreme),
        "Holidays": ev["is_holiday"] == 1,
    }
    err = _abs_err(ev)
    table = pd.DataFrame({name: {"hours": int(np.sum(m)), **err.loc[np.asarray(m)].mean()}
                          for name, m in subsets.items()}).T
    return table.astype(float).round(0)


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


def _show(fig, save=None):
    """Save to `save` (a path) at 200 dpi if given, then show."""
    if save is not None:
        fig.savefig(save, dpi=200, bbox_inches="tight")
    plt.show()


def _legend(ax):
    """Legend outside the plot on the right, so it never covers data however many series there are."""
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5))


def _lines(ax, table, colors, save=None, **kw):
    """One line per series; baselines dashed."""
    for name, color in colors.items():
        ax.plot(table.index, table[name], color=color, lw=2, ls=_line_style(name), label=name, **kw)
    _legend(ax)
    _show(ax.figure, save)


def _heatmap(table, title, save=None, groups_as_rows=False):
    """Annotated MAE heatmap of `table` (index = groups such as months, columns = series).
    By default one row per series and one column per group; groups_as_rows=True gives one row
    per group, which suits many groups (e.g. 23 months) on a portrait page. The lowest MAE of
    each group is in bold with a box, so the winner is readable without colour."""
    data = table if groups_as_rows else table.T
    values = data.to_numpy(float)
    n_rows, n_cols = data.shape
    width = max(6.0, 0.95 * n_cols + 1.5) if groups_as_rows else max(7.0, 0.62 * n_cols + 3.5)
    fig, ax = plt.subplots(figsize=(width, 0.27 * n_rows + 1.6 if groups_as_rows else 0.45 * n_rows + 1.8),
                           constrained_layout=True)
    im = ax.imshow(values, cmap="Blues", aspect="auto")
    if groups_as_rows:
        ax.xaxis.tick_top()
    # long series names are split over two lines so that the columns can stay narrow
    labels = [textwrap.fill(str(c), 10) for c in data.columns] if groups_as_rows else data.columns
    ax.set_xticks(range(n_cols), labels)
    ax.set_yticks(range(n_rows), data.index)
    ax.set_title(title)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    best = values.argmin(axis=1 if groups_as_rows else 0)   # winner within each group
    for i in range(n_rows):
        for j in range(n_cols):
            is_best = (best[i] == j) if groups_as_rows else (best[j] == i)
            r, g, b, _ = im.cmap(im.norm(values[i, j]))   # white text only on dark cells
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5
            ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center", fontsize=10,
                    color="white" if dark else "#191919",
                    fontweight="bold" if is_best else "normal")
            if is_best:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#191919", lw=1.5))
    fig.colorbar(im, ax=ax, label="MAE (MWh)", shrink=0.8)
    _show(fig, save)


METRIC_STYLE = {   # metric -> (panel title, x-axis unit, value format)
    "MAE": ("MAE", "MWh", "{:.0f}"),
    "RMSE": ("RMSE", "MWh", "{:.0f}"),
    "Peak MAE": ("Peak MAE", "MWh", "{:.0f}"),
    "MAPE (%)": ("MAPE", "%", "{:.2f}"),
    "Mean error": ("Mean error (closer to 0 is better)", "MWh", "{:+.0f}"),
}


def plot_metric(table, metric, save=None):
    """Bar chart of one metric from metrics_table, one bar per series (baselines hatched).
    Lower is better, except mean error (bias), where closer to 0 is better; it gets a zero line."""
    colors = series_colors(table.index)
    title, unit, fmt = METRIC_STYLE.get(metric, (metric, "", "{:.2f}"))
    values = table[metric]
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(table) + 1.3), constrained_layout=True)
    ax.barh(values.index, values, color=[colors[n] for n in values.index],
            hatch=["///" if n in BASELINES else "" for n in values.index], edgecolor="white", lw=0)
    for y, v in enumerate(values):   # label outside the bar end, on whichever side it points
        ax.text(v, y, f" {fmt.format(v)} ", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    span = max(values.max(), 0) - min(values.min(), 0)
    ax.set_xlim(min(values.min(), 0) - 0.2 * span * (values.min() < 0),
                max(values.max(), 0) + 0.2 * span * (values.max() > 0))
    if values.min() < 0:
        ax.axvline(0, color="#191919", lw=1)
    ax.set(title=title, xlabel=unit)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    _show(fig, save)


def plot_metrics(table, metrics=("MAE", "RMSE", "Peak MAE", "MAPE (%)", "Mean error")):
    """plot_metric for each metric: one separate figure per metric."""
    for metric in metrics:
        plot_metric(table, metric)


def plot_error_by_hour(ev, save=None):
    """MAE for each hour of the day."""
    table = _abs_err(ev).groupby(ev["hour"]).mean()
    ax = _new_plot("MAE by hour of day", "MAE (MWh)", "Hour (New York time)")
    ax.set_xticks(range(0, 24, 2))
    _lines(ax, table, _series(ev), save=save)
    return table.round(0)


def plot_error_by_day_type(ev, save=None):
    """MAE by day of week, holidays apart, as a heatmap (series x day type)."""
    table = _abs_err(ev).groupby(_day_type(ev)).mean().reindex(DAY_TYPES)
    _heatmap(table, "MAE by day type (MWh; lowest per column in bold)", save=save)
    return table.round(0)


def plot_error_by_month(ev, save=None):
    """MAE for each month as a heatmap (series x month): a model is convincingly better
    only if it wins most months."""
    month = ev["datetime_local"].dt.to_period("M").dt.to_timestamp()
    table = _abs_err(ev).groupby(month).mean()
    table.index = table.index.strftime("%Y-%m")
    _heatmap(table, "MAE by month (MWh; lowest per month in bold)", save=save, groups_as_rows=True)
    return table.round(0)


def plot_error_by_cooling_change(ev, min_hours=50, save=None):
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
    _lines(ax, table, _series(ev, last_week=False), save=save, marker="o", markersize=4)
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


def forecast_example_weeks(ev, model, holiday="2025-11-27"):
    """Start (Monday) of three example weeks, chosen by fixed rules, not by how well `model` does:
    normal = no holiday, the full week whose MAE of `model` is the median of all full weeks;
    heatwave = the week of the hottest observed day; holiday = the week that contains `holiday`."""
    t = ev["datetime_local"]
    week = t.dt.to_period("W-SUN").dt.start_time
    err = (ev[model] - ev["demand_mwh"]).abs()
    hours = week.value_counts()
    holiday_weeks = set(week[ev["is_holiday"] == 1])
    normal = err.groupby(week).mean()
    normal = normal[(hours.reindex(normal.index) >= 160) & ~normal.index.isin(holiday_weeks)]
    hottest_day = ev.groupby(t.dt.normalize())["temperature_2m_observed"].max().idxmax()
    return {
        "normal": ("Normal week (median weekly MAE)", (normal - normal.median()).abs().idxmin()),
        "heatwave": (f"Heatwave: week of the hottest day ({hottest_day:%Y-%m-%d})",
                     week[t.dt.normalize() == hottest_day].iloc[0]),
        "holiday": (f"Holiday week ({pd.Timestamp(holiday):%Y-%m-%d})",
                    pd.Timestamp(holiday).to_period("W-SUN").start_time),
    }


def plot_forecast_week(ev, model, start, title, save=None):
    """Actual demand, `model` and same hour yesterday over the 7 days from `start`;
    gaps where demand was imputed."""
    t = ev["datetime_local"]
    w = ev[(t >= start) & (t < start + pd.Timedelta(days=7))]
    w = w.drop_duplicates("datetime_local").set_index("datetime_local")
    w = w.reindex(pd.date_range(start, start + pd.Timedelta(days=7), freq="h", inclusive="left"))
    mae = (w[model] - w["demand_mwh"]).abs().mean()
    ax = _new_plot(f"{title}: MAE of {model} {mae:.0f} MWh", "Demand (MWh)")
    ax.plot(w.index, w["demand_mwh"], color="#191919", lw=2, label="Actual")
    for name, color in series_colors([model, "Same hour yesterday"]).items():
        ax.plot(w.index, w[name], color=color, lw=1.6, ls=_line_style(name), label=name)
    _legend(ax)
    _show(ax.figure, save)


def bias_over_time(ev, window=30):
    """Daily mean error (prediction - actual) of every series, and its centred `window`-day rolling mean."""
    day = ev["datetime_local"].dt.normalize()
    daily = pd.DataFrame({n: (ev[n] - ev["demand_mwh"]).groupby(day).mean() for n in _series(ev)})
    return daily, daily.rolling(window, center=True, min_periods=window // 2).mean()


def plot_bias_over_time(rolling, name, ylim=None, save=None):
    """Rolling mean error of one series over the test period; pass the same `ylim` to every
    series so their plots can be compared."""
    ax = _new_plot(f"{name}: mean error, rolling mean (positive = forecast too high)", "Mean error (MWh)")
    ax.axhline(0, color="#191919", lw=1)
    ax.plot(rolling.index, rolling[name], color=series_colors([name])[name], lw=2, ls=_line_style(name))
    if ylim is not None:
        ax.set_ylim(ylim)
    _show(ax.figure, save)


def plot_pred_vs_actual(ev, name, save=None):
    """Hexbin of predicted vs actual demand of one series; on the diagonal = perfect."""
    lo, hi = ev["demand_mwh"].min(), ev["demand_mwh"].max()
    fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    hb = ax.hexbin(ev["demand_mwh"], ev[name], gridsize=60, bins="log", cmap="Blues",
                   extent=(lo, hi, lo, hi), mincnt=1)
    ax.plot([lo, hi], [lo, hi], color="#191919", lw=1, ls="--")
    ax.set(title=f"{name}: predicted vs actual", xlabel="Actual demand (MWh)",
           ylabel="Predicted demand (MWh)", aspect="equal")
    fig.colorbar(hb, ax=ax, label="hours (log scale)", shrink=0.8)
    _show(fig, save)


def _hbar_style(ax):
    ax.grid(axis="x", color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_shap_importance(mean_abs_shap, groups, top=20, save=None):
    """The `top` features by mean |SHAP| (MWh), largest first, coloured by feature group."""
    top_feats = mean_abs_shap.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.32 * top + 1.5), constrained_layout=True)
    bars = ax.barh(top_feats.index, top_feats, color=[GROUP_COLORS[groups[f]] for f in top_feats.index])
    ax.bar_label(bars, fmt=" %.0f", fontsize=8)
    ax.set(title=f"Top {top} features by mean |SHAP|", xlabel="Average contribution to a forecast (MWh)")
    ax.set_xlim(0, top_feats.max() * 1.12)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=g) for g, c in GROUP_COLORS.items()],
              frameon=False, loc="lower right")
    _hbar_style(ax)
    _show(fig, save)


def plot_shap_groups(mean_abs_shap, groups, save=None):
    """Sum of mean |SHAP| per feature group (MWh) and its share of the total."""
    by_group = mean_abs_shap.groupby(mean_abs_shap.index.map(groups)).sum().sort_values()
    share = by_group / by_group.sum() * 100
    fig, ax = plt.subplots(figsize=(8, 2.8), constrained_layout=True)
    bars = ax.barh(by_group.index, by_group, color=[GROUP_COLORS[g] for g in by_group.index])
    ax.bar_label(bars, labels=[f" {v:.0f} MWh ({p:.0f}%)" for v, p in zip(by_group, share)], fontsize=9)
    ax.set(title="Importance per feature group (sum of mean |SHAP|)", xlabel="MWh")
    ax.set_xlim(0, by_group.max() * 1.35)
    _hbar_style(ax)
    _show(fig, save)
