"""Command-line interface: `wellshift report`, `wellshift inputs`, `wellshift figures`."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from . import analysis as an
from .mcda import fixed_scale, indicator_weights, range_scale, topsis, weighted_sum
from .model import (
    HIGH,
    INDICATORS,
    LOW,
    OPTIONS,
    SOLAR,
    Case,
    abatement_cost,
    evaluate,
    load_case,
)


def _row(label: str, cells) -> str:
    return f"{label:<36}" + "".join(f"{c:>16}" for c in cells)


def report(case: Case) -> str:
    weights = indicator_weights(case.weights)
    base = evaluate(case.base(), case.weather, case.years)
    rows = [f"One well site, {case.years} years, {case.weather.name} weather", "",
            _row("Indicator", OPTIONS)]
    for j, ind in enumerate(INDICATORS):
        rows.append(_row(ind.label, (f"{v:,.1f}" for v in base[:, j, 0])))
    methods = {
        "Weighted sum, fixed scales": lambda v: weighted_sum(fixed_scale(v, case.scales),
                                                             weights),
        "Weighted sum, range scales": lambda v: weighted_sum(range_scale(v), weights),
        "TOPSIS": lambda v: topsis(v, weights),
    }
    rows += ["", "Base-case score"]
    rows += [_row(f"  {name}", (f"{v:.3f}" for v in method(base)[:, 0]))
             for name, method in methods.items()]

    values = an.monte_carlo(case)
    rows += ["", f"Uncertainty ({case.samples:,} samples): share of samples ranked first"]
    rows += [_row(f"  {name}", (f"{v:.1%}" for v in an.win_share(method(values))))
             for name, method in methods.items()]
    rows.append(_row("  Base inputs, random weights",
                     (f"{v:.1%}" for v in an.random_weight_wins(case))))

    rows += ["", "Cost of solar-electric per tonne of CO2e avoided",
             f"{'':<28}{'Base':>8}{'5th pct':>9}{'Median':>9}{'95th pct':>9}"]
    for ref in (HIGH, LOW):
        cost = [abatement_cost(base, SOLAR, ref)[0],
                *np.percentile(abatement_cost(values, SOLAR, ref), [5, 50, 95])]
        rows.append(f"  {'against ' + OPTIONS[ref].lower():<26}"
                    + "".join(f"{c:>{w},.0f}" for c, w in zip(cost, (8, 9, 9, 9),
                                                              strict=True)))

    rows += ["", "Constant carbon price at which solar-electric costs the same over its life"]
    rows += [f"  {'against ' + OPTIONS[ref].lower():<26}"
             f"{an.break_even_carbon_price(case, ref):>8,.0f}" for ref in (HIGH, LOW)]

    rows += ["", "Solar-electric score minus low-bleed gas score"]
    rows += [f"  {k:<28}{v:+.3f}" for k, v in an.scenario_leads(case).items()]
    return "\n".join(rows)


def inputs(case: Case) -> str:
    rows = [f"{'Parameter':<20}{'Low':>9}{'Likely':>9}{'High':>9}  Source"]
    rows += [f"{k:<20}{p.low:>9g}{p.mode:>9g}{p.high:>9g}  {p.source}"
             for k, p in case.parameters.items()]
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wellshift", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("report", "print indicators, scores and uncertainty"),
                       ("inputs", "list every input with its range and source"),
                       ("figures", "write all figures")):
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument("case", help="TOML case file")
        if name == "figures":
            cmd.add_argument("--out", default="output", help="folder (default: output)")
    args = parser.parse_args(argv)
    try:
        case = load_case(args.case)
        if args.command == "figures":
            from .plots import save_all

            print(*save_all(case, args.out), sep="\n")
        else:
            print(report(case) if args.command == "report" else inputs(case))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
