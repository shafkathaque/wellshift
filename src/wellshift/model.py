"""Study case and the sustainability indicators of the three options."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .solar import Weather, load_weather, shortfall_days

HOURS = 8760
METHANE_KG_M3 = 0.678  # 15 degC, 101.325 kPa
GAS_GJ_M3 = 0.0375

OPTIONS = ("High-bleed gas", "Low-bleed gas", "Solar-electric")
HIGH, LOW, SOLAR = range(3)


@dataclass(frozen=True)
class Indicator:
    key: str
    label: str
    pillar: str
    higher_is_better: bool = False


INDICATORS = (
    Indicator("ghg", "Greenhouse gas (t CO2e)", "environmental"),
    Indicator("material", "Equipment mass (kg)", "environmental"),
    Indicator("upfront", "Upfront cost ($)", "economic"),
    Indicator("lifetime", "Lifetime cost ($, present value)", "economic"),
    Indicator("shortfall", "Power shortfall (days/year)", "technical"),
    Indicator("visits", "Site visits (per year)", "technical"),
    Indicator("vented", "Gas vented on site (m3/year)", "social"),
    Indicator("rules", "Directive 060 status (0-2)", "social", True),
)
KEYS = [i.key for i in INDICATORS]
PILLARS = ("environmental", "economic", "technical", "social")
# 0: venting instruments above the 2023 limits. 1: allowed only if installed before
# 2022. 2: does not vent, so allowed at any site.
RULES = (0.0, 1.0, 2.0)


@dataclass(frozen=True)
class Parameter:
    low: float
    mode: float
    high: float
    source: str


@dataclass(frozen=True)
class Case:
    weather: Weather
    years: int
    samples: int
    seed: int
    weights: dict[str, float]
    scales: dict[str, float]  # indicator value that scores 0
    parameters: dict[str, Parameter]
    scenarios: dict[str, dict]
    folder: Path

    def base(self) -> dict[str, float]:
        return {k: p.mode for k, p in self.parameters.items()}


PARAMETERS = frozenset("""
    high_level high_pressure high_positioner low_level low_pressure low_positioner
    methane_fraction methane_gwp gas_price_gj carbon_price load_w pv_w battery_kwh pv_derate
    battery_life_years solar_equipment solar_install low_bleed_retrofit battery_cost
    visit_cost discount_rate gas_visits solar_visits visit_kg_co2e solar_embodied_t
    battery_embodied_t solar_mass_kg battery_mass_kg low_bleed_mass_kg
""".split())


def present_value(amount, rate, years: int):
    """Present value of a payment at the end of each year."""
    return sum(amount / (1 + rate) ** t for t in range(1, years + 1))


def battery_replacements(life, rate, years: int):
    """Number of replacements within the study, and their discount factors summed."""
    life, rate = np.asarray(life, float), np.asarray(rate, float)
    count, factor = np.zeros_like(life), np.zeros(np.broadcast(life, rate).shape)
    k = 1
    while np.any(k * life < years):
        due = k * life < years
        count = count + due
        factor = factor + np.where(due, (1 + rate) ** (-k * life), 0)
        k += 1
    return count, factor


def evaluate(p: dict, weather: Weather, years: int) -> np.ndarray:
    """Indicator values shaped (options, indicators, samples).

    `p` maps every parameter to a number or an array with one value per sample.
    """
    p = {k: np.atleast_1d(np.asarray(v, float)) for k, v in p.items()}
    size = max(len(v) for v in p.values())
    rate = p["discount_rate"]

    vented = [
        HOURS * (p["high_level"] + p["high_pressure"] + p["high_positioner"]),
        HOURS * (p["low_level"] + p["low_pressure"] + p["low_positioner"]),
        np.zeros(1),
    ]
    replacements, battery_factor = battery_replacements(p["battery_life_years"], rate, years)
    upfront = [np.zeros(1), p["low_bleed_retrofit"], p["solar_equipment"] + p["solar_install"]]
    visits = [p["gas_visits"], p["gas_visits"], p["solar_visits"]]
    mass = [np.zeros(1), p["low_bleed_mass_kg"],
            p["solar_mass_kg"] + replacements * p["battery_mass_kg"]]
    embodied = [0, 0, p["solar_embodied_t"] + replacements * p["battery_embodied_t"]]
    battery_cost = [0, 0, battery_factor * p["battery_cost"]]
    shortfall = [np.zeros(1), np.zeros(1),
                 shortfall_days(weather, *(p[k] for k in
                                           ("load_w", "pv_w", "battery_kwh", "pv_derate")))]

    out = np.empty((len(OPTIONS), len(INDICATORS), size))
    for i in range(len(OPTIONS)):
        vent_t = (vented[i] * p["methane_fraction"] * METHANE_KG_M3 / 1000
                  * p["methane_gwp"])
        yearly = (visits[i] * p["visit_cost"] + vented[i] * GAS_GJ_M3 * p["gas_price_gj"]
                  + vent_t * p["carbon_price"])
        values = {
            "ghg": years * (vent_t + visits[i] * p["visit_kg_co2e"] / 1000) + embodied[i],
            "material": mass[i],
            "upfront": upfront[i],
            "lifetime": upfront[i] + present_value(yearly, rate, years) + battery_cost[i],
            "shortfall": shortfall[i],
            "visits": visits[i],
            "vented": vented[i],
            "rules": RULES[i],
        }
        for j, key in enumerate(KEYS):
            out[i, j] = values[key]
    return out


def abatement_cost(values: np.ndarray, option: int, reference: int) -> np.ndarray:
    """Extra lifetime cost per tonne of CO2e avoided against the reference option."""
    cost, ghg = KEYS.index("lifetime"), KEYS.index("ghg")
    return ((values[option, cost] - values[reference, cost])
            / (values[reference, ghg] - values[option, ghg]))


def load_case(path: str | Path) -> Case:
    path = Path(path)
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    needed = ("weather", "years", "samples", "seed", "weights", "scales", "parameters")
    if missing := [k for k in needed if k not in raw]:
        raise ValueError(f"case file is missing: {', '.join(missing)}")
    parameters = {}
    for name, item in raw["parameters"].items():
        if set(item) != {"range", "source"} or len(item["range"]) != 3:
            raise ValueError(f"{name} needs a range [low, most likely, high] and a source")
        low, mode, high = item["range"]
        if not (0 <= low <= mode <= high and math.isfinite(high)):
            raise ValueError(f"{name}: range must be non-negative and in increasing order")
        parameters[name] = Parameter(low, mode, high, item["source"])
    if wrong := sorted(PARAMETERS ^ parameters.keys()):
        raise ValueError(f"missing or unknown parameters: {', '.join(wrong)}")
    if parameters["battery_life_years"].low < 1:
        raise ValueError("battery_life_years must be at least 1")
    scenarios = raw.get("scenarios", {})
    for name, changes in scenarios.items():
        if wrong := sorted(changes.keys() - PARAMETERS - {"weather"}):
            raise ValueError(f"scenario {name!r} has unknown parameters: {', '.join(wrong)}")
    weights = raw["weights"]
    if set(weights) != set(PILLARS) or min(weights.values()) < 0 or not sum(weights.values()):
        raise ValueError(f"weights must be non-negative and cover: {', '.join(PILLARS)}")
    scales = raw["scales"]
    if set(scales) != set(KEYS) - {"rules"} or min(scales.values()) <= 0:
        raise ValueError("scales must be positive and cover every indicator except rules")
    for key in ("years", "samples"):
        if not isinstance(raw[key], int) or raw[key] < 1:
            raise ValueError(f"{key} must be a whole number of at least 1")
    return Case(load_weather(path.parent / raw["weather"]), raw["years"], raw["samples"],
                raw["seed"], weights, scales, parameters, scenarios, path.parent)
