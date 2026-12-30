"""Multi-criteria scoring.

The main method is a weighted sum on fixed scales. Range scaling and TOPSIS are
cross-checks: both depend on which options are compared, so they can disagree.
"""

from __future__ import annotations

import numpy as np

from .model import INDICATORS, PILLARS, RULES

BENEFIT = np.array([i.higher_is_better for i in INDICATORS])


def indicator_weights(pillars: dict[str, float]) -> np.ndarray:
    """Split each pillar weight equally over its indicators; the result sums to 1."""
    counts = {p: sum(i.pillar == p for i in INDICATORS) for p in PILLARS}
    total = sum(pillars.values())
    return np.array([pillars[i.pillar] / counts[i.pillar] / total for i in INDICATORS])


def fixed_scale(values: np.ndarray, scales: dict[str, float]) -> np.ndarray:
    """Score 1 at zero, falling linearly to 0 at the indicator's scale value.

    Directive 060 status is scored the other way round, up to its highest level.
    """
    limit = np.array([max(RULES) if i.higher_is_better else scales[i.key]
                      for i in INDICATORS])[:, None]
    return np.clip(np.where(BENEFIT[:, None], values / limit, 1 - values / limit), 0, 1)


def range_scale(values: np.ndarray) -> np.ndarray:
    """Scale each indicator to 0 (worst option) - 1 (best option).

    An indicator on which all options are equal gives every option 1.
    """
    best = np.where(BENEFIT[:, None], values.max(axis=0), values.min(axis=0))
    worst = np.where(BENEFIT[:, None], values.min(axis=0), values.max(axis=0))
    span = best - worst
    safe = np.where(span == 0, 1, span)
    return np.where(span == 0, 1.0, (values - worst) / safe)


def weighted_sum(scaled: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Scores shaped (options, samples), from 0 to 1."""
    return np.einsum("ijs,j->is", scaled, weights)


def topsis(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Closeness to the ideal option, shaped (options, samples), from 0 to 1."""
    norm = np.sqrt((values**2).sum(axis=0))
    scaled = values / np.where(norm == 0, 1, norm) * weights[:, None]
    signed = np.where(BENEFIT[:, None], scaled, -scaled)
    to_best = np.sqrt(((signed - signed.max(axis=0)) ** 2).sum(axis=1))
    to_worst = np.sqrt(((signed - signed.min(axis=0)) ** 2).sum(axis=1))
    return to_worst / (to_best + to_worst)
