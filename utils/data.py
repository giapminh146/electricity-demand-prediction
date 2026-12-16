"""Load the splits and the feature lists. Every model uses the same 38 features."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
TARGET = "demand_mwh"

DEMAND = ["demand_lag_24h", "demand_lag_25h", "demand_lag_26h", "demand_lag_48h",
          "demand_lag_72h", "demand_lag_168h", "demand_lag_336h", "demand_roll_mean_24h",
          "demand_roll_max_24h", "demand_roll_min_24h", "demand_roll_std_24h",
          "demand_roll_mean_168h"]
CALENDAR = ["hour", "day_of_week", "month", "day_of_year", "is_weekend", "is_holiday",
            "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
            "day_of_year_sin", "day_of_year_cos"]
WEATHER = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "dew_point_2m",
           "precipitation", "cloud_cover", "wind_speed_10m", "shortwave_radiation", "CDH",
           "HDH", "temp_lag_1h", "temp_lag_2h", "CDH_roll_mean_24h", "HDH_roll_mean_24h"]
FEATURES = DEMAND + CALENDAR + WEATHER


def load_splits():
    """Return the splits with separate observed-weather columns for diagnostics.

    Observed weather is joined from the merged raw table for retrospective error
    analysis. Model predictors remain the issue-time-safe columns in FEATURES.
    """
    observed_weather = pd.read_csv(
        DATA_DIR / "nyc_merged_raw.csv",
        usecols=["datetime_utc", "temperature_2m"],
        parse_dates=["datetime_utc"],
    )
    observed_weather["datetime_utc"] = pd.to_datetime(observed_weather["datetime_utc"], utc=True)
    observed_weather = observed_weather.rename(columns={"temperature_2m": "temperature_2m_observed"})
    observed_weather["CDH_observed"] = (observed_weather["temperature_2m_observed"] - 18).clip(lower=0)

    splits = []
    for name in ("train", "val", "test"):
        frame = pd.read_csv(DATA_DIR / f"{name}.csv", parse_dates=["datetime_local"])
        frame["datetime_utc"] = pd.to_datetime(frame["datetime_utc"], utc=True)
        frame = frame.merge(observed_weather, on="datetime_utc", how="left", validate="one_to_one")
        splits.append(frame)
    return tuple(splits)
