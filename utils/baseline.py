"""Fit and forecast the Ridge demand benchmarks with a fixed 24-hour horizon."""

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import TARGET

HORIZON = pd.Timedelta(hours=24)
HOLIDAY_OFFSETS = (-7, -3, -2, -1, 1)
ANNUAL_HARMONICS = (1, 2, 3)
HOURLY_CALENDAR = [
    *(f"weekday_{day}" for day in range(7)),
    "is_holiday",
    *(f"holiday_{offset:+d}d" for offset in HOLIDAY_OFFSETS),
    *(f"annual_{function}_{k}" for k in ANNUAL_HARMONICS for function in ("sin", "cos")),
]


def observed_before_issue(history, forecast):
    """Rows whose targets can be used to fit before the first forecast is issued."""
    first_issue = forecast["datetime_utc"].min() - HORIZON
    # The target quality check can use the following hour to identify spikes and repeats.
    keep = history["datetime_utc"].lt(first_issue) & ~history["demand_is_imputed"].astype(bool)
    return history.loc[keep]


def _design(frame, features, by_hour):
    """Build numeric features from the processed predictors and a known holiday calendar."""
    if not by_hour:
        return frame[features]

    local_day = frame["datetime_local"].dt.normalize()
    holidays = USFederalHolidayCalendar().holidays(
        start=local_day.min() - pd.Timedelta(days=8),
        end=local_day.max() + pd.Timedelta(days=1),
    )
    calendar = {f"weekday_{day}": frame["day_of_week"].eq(day) for day in range(7)}
    for offset in HOLIDAY_OFFSETS:
        if offset < 0:
            # Match the date of the elapsed-hour lag even across a DST change.
            lag_utc = frame["datetime_utc"] + pd.Timedelta(hours=24 * offset)
            day = lag_utc.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
        else:
            day = local_day + pd.Timedelta(days=offset)
        calendar[f"holiday_{offset:+d}d"] = day.isin(holidays)
    for k in ANNUAL_HARMONICS:
        angle = 2 * np.pi * k * (frame["day_of_year"] - 1) / 365.25
        calendar[f"annual_sin_{k}"] = np.sin(angle)
        calendar[f"annual_cos_{k}"] = np.cos(angle)
    return frame.assign(**calendar)[features]


def forecast_ridge(history, forecast, config):
    """Fit Ridge at the period's first issue time and predict in input row order."""
    by_hour = config.get("by_hour", False)
    train = observed_before_issue(history, forecast)
    features = config["features"]
    alpha = config["params"]["alpha"]
    X_train = _design(train, features, by_hour).to_numpy(dtype=float)
    X_forecast = _design(forecast, features, by_hour).to_numpy(dtype=float)
    y_train = train[TARGET].to_numpy(dtype=float)
    prediction = np.empty(len(forecast))
    train_groups = train["hour"].to_numpy() if by_hour else np.zeros(len(train), dtype=int)
    forecast_groups = forecast["hour"].to_numpy() if by_hour else np.zeros(len(forecast), dtype=int)

    for group in np.unique(forecast_groups):
        fit_rows = train_groups == group
        predict_rows = forecast_groups == group
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="cholesky"))
        model.fit(X_train[fit_rows], y_train[fit_rows])
        prediction[predict_rows] = model.predict(X_forecast[predict_rows])

    return prediction
