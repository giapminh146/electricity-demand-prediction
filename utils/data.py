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
    """Return (train, val, test) DataFrames."""
    return tuple(pd.read_csv(DATA_DIR / f"{name}.csv", parse_dates=["datetime_local"])
                 for name in ("train", "val", "test"))
