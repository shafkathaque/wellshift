"""Figures for a study case."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import monte_carlo, one_at_a_time, pillar_sweep, score, solar_lead
from .mcda import fixed_scale, indicator_weights
from .model import INDICATORS, KEYS, OPTIONS, PILLARS, Case, evaluate
from .solar import battery_balance

COLORS = ("#8a8f98", "#d9822b", "#1f77c4")
PILLAR_COLORS = {"environmental": "#2a9d63", "economic": "#d9a514",
                 "technical": "#4a6fc3", "social": "#a2559c"}


def scores(case: Case) -> plt.Figure:
    """Base-case score of each option, split by pillar."""
    weights = indicator_weights(case.weights)
    values = evaluate(case.base(), case.weather, case.years)
    parts = fixed_scale(values, case.scales)[:, :, 0] * weights
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    left = np.zeros(len(OPTIONS))
    for pillar in PILLARS:
        width = parts[:, [i.pillar == pillar for i in INDICATORS]].sum(axis=1)
        ax.barh(OPTIONS, width, 0.55, left=left, color=PILLAR_COLORS[pillar],
                edgecolor="white", label=pillar.capitalize())
        left += width
    for y, total in enumerate(left):
        ax.text(total + 0.01, y, f"{total:.2f}", va="center")
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Weighted score (1 = best on every indicator)")
    ax.set_title("Base-case score by pillar", loc="left")
    fig.legend(loc="outside lower center", ncols=4, frameon=False)
    return fig


def uncertainty(case: Case) -> plt.Figure:
    """Spread of scores, emissions and lifetime cost over the Monte Carlo samples."""
    values = monte_carlo(case)
    panels = (("Weighted score", score(case, values)),
              ("Greenhouse gas (t CO2e)", values[:, KEYS.index("ghg")]),
              ("Lifetime cost (thousand $)", values[:, KEYS.index("lifetime")] / 1000))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for ax, (title, data) in zip(axes, panels, strict=True):
        box = ax.boxplot(list(data), whis=(5, 95), showfliers=False, patch_artist=True,
                         widths=0.55, medianprops={"color": "black"})
        for patch, color in zip(box["boxes"], COLORS, strict=True):
            patch.set_facecolor(color)
        ax.set_xticks(range(1, len(OPTIONS) + 1), [o.replace(" ", "\n") for o in OPTIONS])
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylim(bottom=0)
    fig.supxlabel("Box: middle half of samples. Whiskers: 5th to 95th percentile.", fontsize=9)
    return fig


def tornado(case: Case, top: int = 10) -> plt.Figure:
    """The parameters that move the solar-electric lead the most."""
    rows = one_at_a_time(case)[:top]
    base = solar_lead(case, {})
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for y, (_, low, high) in enumerate(rows):
        ax.barh(y, low - base, 0.6, left=base, color="#7fb2de")
        ax.barh(y, high - base, 0.6, left=base, color="#1f5f99")
    ax.barh(0, 0, color="#7fb2de", label="Parameter at its low value")
    ax.barh(0, 0, color="#1f5f99", label="Parameter at its high value")
    ax.set_yticks(range(len(rows)), [r[0].replace("_", " ") for r in rows])
    ax.invert_yaxis()
    ax.axvline(base, color="black", lw=1)
    ax.axvline(0, color="#c0392b", lw=1.2, ls="--", label="Tie with low-bleed gas")
    ax.set(xlabel="Solar-electric score minus low-bleed gas score")
    ax.set_title("One-at-a-time sensitivity", loc="left")
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    return fig


def weight_sweep(case: Case) -> plt.Figure:
    """Score against the weight given to each pillar."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True, layout="constrained")
    for ax, (pillar, data) in zip(axes, pillar_sweep(case).items(), strict=True):
        x = np.linspace(0, 1, len(data))
        for i, option in enumerate(OPTIONS):
            ax.plot(x, data[:, i], color=COLORS[i], lw=2,
                    label=option if pillar == PILLARS[0] else None)
        ax.set_title(f"{pillar.capitalize()} weight", loc="left", fontsize=11)
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
    axes[0].set_ylabel("Weighted score")
    fig.legend(loc="outside lower center", ncols=3, frameon=False)
    return fig


def battery(case: Case) -> plt.Figure:
    """Lowest battery charge on each calendar day over all weather years."""
    b = case.base()
    stored, _ = battery_balance(case.weather, b["load_w"], b["pv_w"], b["battery_kwh"],
                                b["pv_derate"])
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    months = range(1, 13)
    data = [stored[case.weather.months == m, 0] for m in months]
    ax.fill_between(months, [d.min() for d in data], [d.max() for d in data],
                    color="#1f77c4", alpha=0.25, label="Lowest to highest day")
    ax.plot(months, [np.median(d) for d in data], color="#1f77c4", lw=2, label="Median day")
    ax.set_xticks(list(months), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    ax.set(ylim=(0, None), ylabel="Usable charge (kWh)")
    ax.set_title(f"Battery charge at the end of each day, {case.weather.name}", loc="left")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    return fig


FIGURES = {"scores": scores, "uncertainty": uncertainty, "tornado": tornado,
           "weights": weight_sweep, "battery": battery}


def save_all(case: Case, out_dir: str | Path) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False}):
        for name, draw in FIGURES.items():
            fig = draw(case)
            paths.append(out / f"{name}.png")
            fig.savefig(paths[-1], dpi=160)
            plt.close(fig)
    return paths
