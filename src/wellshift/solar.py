"""Daily sunlight on a tilted panel, and a battery balance over many years."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

SOLAR_CONSTANT = 1.367  # kW/m2
ALBEDO = 0.2
MAX_DISCHARGE = 0.8  # usable share of battery capacity at 25 degC
CAPACITY_LOSS_PER_K = 0.008  # lead-acid capacity lost per degree below 25 degC


@dataclass(frozen=True)
class Weather:
    name: str
    months: np.ndarray
    tilted: np.ndarray  # kWh/m2 per day on the panel
    temperature: np.ndarray  # degC, daily mean

    @property
    def years(self) -> float:
        return len(self.tilted) / 365.25


def tilted_irradiation(ghi, day_of_year, latitude: float, tilt: float):
    """South-facing daily irradiation from daily horizontal irradiation.

    Isotropic-sky method of Liu and Jordan, with the daily diffuse correlation of
    Erbs et al. (Duffie and Beckman, Solar Engineering of Thermal Processes, ch. 2).
    """
    n = np.asarray(day_of_year, float)
    lat, beta = np.radians(latitude), np.radians(tilt)
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + n) / 365)
    sunset = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1, 1))
    top = (24 / np.pi * SOLAR_CONSTANT * (1 + 0.033 * np.cos(2 * np.pi * n / 365))
           * (np.cos(lat) * np.cos(decl) * np.sin(sunset)
              + sunset * np.sin(lat) * np.sin(decl)))
    kt = np.clip(ghi / top, 0, 1)
    winter = sunset < np.radians(81.4)
    diffuse = np.where(
        winter,
        np.where(kt < 0.715, 1 - 0.2727 * kt + 2.4495 * kt**2 - 11.9514 * kt**3
                 + 9.3879 * kt**4, 0.143),
        np.where(kt < 0.722, 1 + 0.2832 * kt - 2.5557 * kt**2 + 0.8448 * kt**3, 0.175),
    )
    tilted_sunset = np.minimum(sunset, np.arccos(np.clip(
        -np.tan(lat - beta) * np.tan(decl), -1, 1)))
    beam_ratio = ((np.cos(lat - beta) * np.cos(decl) * np.sin(tilted_sunset)
                   + tilted_sunset * np.sin(lat - beta) * np.sin(decl))
                  / (np.cos(lat) * np.cos(decl) * np.sin(sunset)
                     + sunset * np.sin(lat) * np.sin(decl)))
    return ghi * ((1 - diffuse) * beam_ratio + diffuse * (1 + np.cos(beta)) / 2
                  + ALBEDO * (1 - np.cos(beta)) / 2)


def load_weather(path: str | Path, tilt: float = 65.0) -> Weather:
    with open(path, encoding="utf-8") as fh:
        header = fh.readline()
        rows = list(csv.DictReader(fh))
    latitude = float(header.split("latitude ")[1].split(",")[0])
    days = [date.fromisoformat(r["date"]) for r in rows]
    ghi = np.array([float(r["ghi_kwh_m2"]) for r in rows])
    return Weather(
        Path(path).stem.replace("_", " ").title(),
        np.array([d.month for d in days]),
        tilted_irradiation(ghi, [d.timetuple().tm_yday for d in days], latitude, tilt),
        np.array([float(r["temp_c"]) for r in rows]),
    )


def battery_balance(weather: Weather, load_w, pv_w, battery_kwh, pv_derate):
    """Stored energy (kWh) and shortfall flags, both shaped (days, samples).

    Battery capacity falls with the day's mean temperature. A day counts as a
    shortfall if the battery runs out before the load has been served.
    """
    load, pv, capacity, derate = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(v, float)) for v in (load_w, pv_w, battery_kwh, pv_derate)))
    cold = np.clip(1 - CAPACITY_LOSS_PER_K * (25 - weather.temperature), 0, 1)
    balance = pv / 1000 * derate * weather.tilted[:, None] - load * 24 / 1000
    limit = capacity * MAX_DISCHARGE * cold[:, None]
    stored = np.empty_like(balance)
    short = np.zeros(balance.shape, bool)
    level = limit[0]
    for day in range(len(balance)):
        level = np.minimum(level, limit[day]) + balance[day]
        short[day] = level < 0
        level = np.clip(level, 0, limit[day])
        stored[day] = level
    return stored, short


def shortfall_days(weather: Weather, load_w, pv_w, battery_kwh, pv_derate):
    """Average number of shortfall days per year."""
    _, short = battery_balance(weather, load_w, pv_w, battery_kwh, pv_derate)
    return short.sum(axis=0) / weather.years
