"""Uncertainty and sensitivity analysis."""

from __future__ import annotations

import numpy as np

from .mcda import fixed_scale, indicator_weights, weighted_sum
from .model import INDICATORS, KEYS, LOW, OPTIONS, PILLARS, SOLAR, Case, evaluate
from .solar import load_weather


def sample(case: Case) -> dict[str, np.ndarray]:
    """Independent triangular draws for every parameter."""
    rng = np.random.default_rng(case.seed)
    return {k: (np.full(case.samples, p.mode, float) if p.low == p.high
                else rng.triangular(p.low, p.mode, p.high, case.samples))
            for k, p in case.parameters.items()}


def monte_carlo(case: Case) -> np.ndarray:
    return evaluate(sample(case), case.weather, case.years)


def win_share(scores: np.ndarray) -> np.ndarray:
    """Share of samples in which each option scores highest."""
    return np.bincount(scores.argmax(axis=0), minlength=len(OPTIONS)) / scores.shape[1]


def score(case: Case, values: np.ndarray) -> np.ndarray:
    """Main score: fixed scales with the case's pillar weights."""
    return weighted_sum(fixed_scale(values, case.scales), indicator_weights(case.weights))


def solar_lead(case: Case, changes: dict) -> float:
    changes = dict(changes)
    weather = case.weather
    if "weather" in changes:
        weather = load_weather(case.folder / changes.pop("weather"))
    scores = score(case, evaluate(case.base() | changes, weather, case.years))
    return float(scores[SOLAR, 0] - scores[LOW, 0])


def break_even_carbon_price(case: Case, reference: int) -> float:
    """Carbon price ($/t) at which solar-electric and the reference cost the same.

    Higher than the cost per tonne avoided, because future payments are discounted.
    """
    gap = []
    for price in (0, 1):  # lifetime cost is linear in the carbon price
        v = evaluate(case.base() | {"carbon_price": price}, case.weather, case.years)
        cost = v[:, KEYS.index("lifetime"), 0]
        gap.append(cost[SOLAR] - cost[reference])
    return float(gap[0] / (gap[0] - gap[1]))


def one_at_a_time(case: Case) -> list[tuple[str, float, float]]:
    """Solar-electric lead over low-bleed gas with each parameter at its low and high."""
    rows = [(k, solar_lead(case, {k: p.low}), solar_lead(case, {k: p.high}))
            for k, p in case.parameters.items() if p.low < p.high]
    return sorted(rows, key=lambda r: abs(r[2] - r[1]), reverse=True)


def scenario_leads(case: Case) -> dict[str, float]:
    return {"Base case": solar_lead(case, {})} | {
        name: solar_lead(case, changes) for name, changes in case.scenarios.items()}


def pillar_sweep(case: Case, points: int = 101) -> dict[str, np.ndarray]:
    """Scores as one pillar's weight goes from 0 to 1 and the others share the rest."""
    scaled = fixed_scale(evaluate(case.base(), case.weather, case.years), case.scales)
    out = {}
    for pillar in PILLARS:
        scores = []
        for w in np.linspace(0, 1, points):
            rest = (1 - w) / (len(PILLARS) - 1)
            weights = {p: w if p == pillar else rest for p in PILLARS}
            scores.append(weighted_sum(scaled, indicator_weights(weights))[:, 0])
        out[pillar] = np.array(scores)
    return out


def random_weight_wins(case: Case, count: int = 20000) -> np.ndarray:
    """Base-case win share when every mix of the indicator weights is equally likely."""
    rng = np.random.default_rng(case.seed)
    scaled = fixed_scale(evaluate(case.base(), case.weather, case.years), case.scales)
    mixes = rng.dirichlet(np.ones(len(INDICATORS)), count)
    return win_share(scaled[:, :, 0] @ mixes.T)
