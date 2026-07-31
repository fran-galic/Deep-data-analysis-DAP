from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / ".cache" / "ts_hourly.pkl"
KBTU_TO_KWH = 0.29307107


def main() -> None:
    buildings = pd.read_csv(RAW / "buildings.csv", usecols=["building_id", "site_id"])
    consumption = pd.read_csv(
        RAW / "consumption.csv",
        usecols=["building_id", "meter", "timestamp", "meter_reading"],
        parse_dates=["timestamp"],
    )
    weather = pd.read_csv(RAW / "weather_data.csv", parse_dates=["timestamp"])

    electricity = consumption[consumption["meter"] == 0].dropna(subset=["meter_reading"]).copy()
    electricity = electricity.merge(buildings, on="building_id", how="left", validate="many_to_one")
    electricity.loc[electricity["site_id"] == 0, "meter_reading"] *= KBTU_TO_KWH

    total = (
        electricity.groupby("timestamp", as_index=False)["meter_reading"]
        .sum()
        .rename(columns={"meter_reading": "Total_Consumption"})
    )

    weather["precip_depth_1_hr"] = weather["precip_depth_1_hr"].mask(weather["precip_depth_1_hr"] < 0)
    weather["cloud_coverage"] = weather["cloud_coverage"].clip(lower=0, upper=9)

    weather_hourly = (
        weather.groupby("timestamp")
        .agg(
            air_temperature_mean=("air_temperature", "mean"),
            air_temperature_std=("air_temperature", "std"),
            dew_temperature_mean=("dew_temperature", "mean"),
            sea_level_pressure_mean=("sea_level_pressure", "mean"),
            wind_speed_mean=("wind_speed", "mean"),
            cloud_coverage_mean=("cloud_coverage", "mean"),
            precip_depth_sum=("precip_depth_1_hr", "sum"),
        )
        .reset_index()
        .ffill()
        .bfill()
    )

    ts_df = total.merge(weather_hourly, on="timestamp", how="left").sort_values("timestamp").reset_index(drop=True)
    ts_df.to_pickle(OUT)
    print(ts_df.shape)
    print(ts_df.head())


if __name__ == "__main__":
    main()
