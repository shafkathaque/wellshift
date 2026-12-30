from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wellshift import analysis as an
from wellshift.cli import main
from wellshift.mcda import fixed_scale, indicator_weights, range_scale, topsis, weighted_sum
from wellshift.model import (
    HIGH,
    INDICATORS,
    KEYS,
    LOW,
    PILLARS,
    SOLAR,
    abatement_cost,
    battery_replacements,
    evaluate,
    load_case,
    present_value,
)
from wellshift.plots import FIGURES, save_all
from wellshift.solar import Weather, battery_balance, shortfall_days, tilted_irradiation

CASE_FILE = Path(__file__).parents[1] / "cases" / "default.toml"
CASE = load_case(CASE_FILE)
SMALL = replace(CASE, samples=300)
BASE = evaluate(CASE.base(), CASE.weather, CASE.years)
WEIGHTS = indicator_weights(CASE.weights)


def value(option, key):
    return BASE[option, KEYS.index(key), 0]


def steady(kwh, days=400, temperature=25.0):
    return Weather("Steady", np.ones(days, int), np.full(days, kwh),
                   np.full(days, temperature))


# --- sunlight and battery ---------------------------------------------------------

def test_flat_panel_receives_horizontal_irradiation():
    ghi = np.array([0.4, 3.0, 6.0])
    assert tilted_irradiation(ghi, [355, 80, 172], 55, 0) == pytest.approx(ghi)


def test_tilt_helps_in_winter_and_hurts_in_summer():
    winter, summer = tilted_irradiation(np.array([1.0, 7.0]), [355, 172], 55, 65)
    assert winter > 1.5
    assert summer < 7


def test_overcast_day_is_isotropic():
    # Almost no clearness: all light is diffuse, so only the view factors matter.
    got = tilted_irradiation(np.array([1e-6]), [80], 55, 60)[0]
    assert got == pytest.approx(1e-6 * ((1 + 0.5) / 2 + 0.2 * (1 - 0.5) / 2), rel=1e-3)


def test_weather_file_is_complete_and_seasonal():
    w = CASE.weather
    assert len(w.tilted) == 3653 and np.isfinite(w.tilted).all() and (w.tilted >= 0).all()
    assert w.tilted[w.months == 12].mean() < w.tilted[w.months == 5].mean() / 2


def test_battery_runs_out_on_the_day_calculated_by_hand():
    # No sun, 10 W = 0.24 kWh/day, usable 4.8 * 0.8 = 3.84 kWh: exactly 16 days.
    stored, short = battery_balance(steady(0), 10, 400, 4.8, 0.7)
    assert stored[0, 0] == pytest.approx(3.6)
    assert not short[:15].any() and short[17:].all()


def test_cold_reduces_storage():
    warm, _ = battery_balance(steady(5), 10, 400, 4.8, 0.7)
    cold, _ = battery_balance(steady(5, temperature=-25), 10, 400, 4.8, 0.7)
    assert cold[-1, 0] == pytest.approx(0.6 * warm[-1, 0])


def test_shortfall_worsens_with_load_and_improves_with_panels():
    assert shortfall_days(steady(5), 10, 400, 4.8, 0.7)[0] == 0
    days = shortfall_days(CASE.weather, np.array([10, 20, 40]), 400, 4.8, 0.7)
    assert days[0] <= days[1] < days[2]
    assert shortfall_days(CASE.weather, 40, 1200, 4.8, 0.7)[0] < days[2]


# --- indicators -------------------------------------------------------------------

def test_vented_gas_and_emissions_by_hand():
    # (0.3508 + 0.3217 + 0.2627) m3/h * 8760 h
    assert value(HIGH, "vented") == pytest.approx(8192.35, abs=0.1)
    # 8192.35 m3 * 0.9 * 0.678 kg/m3 = 4.999 t CH4; * 28 * 20 years, plus 2 t of travel
    assert value(HIGH, "ghg") == pytest.approx(4.99897 * 28 * 20 + 2, rel=1e-4)
    assert value(SOLAR, "vented") == 0


def test_present_value_matches_annuity_formula():
    assert present_value(100, 0.08, 20) == pytest.approx(100 * (1 - 1.08**-20) / 0.08)


def test_battery_is_not_replaced_when_the_study_ends():
    count, factor = battery_replacements(np.array([5.0, 7.0, 25.0]), 0.0, 20)
    assert list(count) == [3, 2, 0]
    assert list(factor) == [3, 2, 0]


def test_abatement_cost_is_the_break_even_carbon_price_without_discounting():
    p = CASE.base() | {"discount_rate": 0, "solar_embodied_t": 0, "battery_embodied_t": 0,
                       "visit_kg_co2e": 0}
    price = abatement_cost(evaluate(p, CASE.weather, 20), SOLAR, LOW)[0]
    v = evaluate(p | {"carbon_price": price}, CASE.weather, 20)
    cost = v[:, KEYS.index("lifetime"), 0]
    assert cost[SOLAR] == pytest.approx(cost[LOW])


# --- decision analysis ------------------------------------------------------------

def test_weights_follow_the_pillars():
    assert WEIGHTS.sum() == pytest.approx(1)
    assert {i.pillar for i in INDICATORS} == set(PILLARS)
    only = indicator_weights({"environmental": 2, "economic": 0, "technical": 0, "social": 0})
    assert only[KEYS.index("ghg")] == 0.5


def test_ideal_option_scores_one_and_worst_scores_zero():
    v = np.zeros((2, len(KEYS), 1))
    v[0, KEYS.index("rules")] = 2
    v[1, :-1, 0] = [CASE.scales[k] for k in KEYS[:-1]]
    for scores in (weighted_sum(fixed_scale(v, CASE.scales), WEIGHTS),
                   weighted_sum(range_scale(v), WEIGHTS), topsis(v, WEIGHTS)):
        assert scores[:, 0] == pytest.approx([1, 0])


def test_fixed_scale_score_ignores_other_options():
    both = fixed_scale(BASE, CASE.scales)
    assert fixed_scale(BASE[1:], CASE.scales) == pytest.approx(both[1:])


def test_equal_values_do_not_divide_by_zero():
    same = np.repeat(BASE[:1], 3, axis=0)
    assert (range_scale(same) == 1).all()


# --- uncertainty and sensitivity --------------------------------------------------

def test_samples_stay_in_range_and_are_repeatable():
    a, b = an.sample(SMALL), an.sample(SMALL)
    for name, p in CASE.parameters.items():
        assert (a[name] >= p.low).all() and (a[name] <= p.high).all()
        assert (a[name] == b[name]).all()


def test_vectorised_samples_match_single_evaluations():
    draws = an.sample(SMALL)
    together = evaluate(draws, CASE.weather, CASE.years)
    for s in (0, 123):
        alone = evaluate({k: v[s] for k, v in draws.items()}, CASE.weather, CASE.years)
        assert together[:, :, s] == pytest.approx(alone[:, :, 0])


def test_win_shares_sum_to_one():
    assert an.win_share(an.score(SMALL, an.monte_carlo(SMALL))).sum() == pytest.approx(1)
    assert an.random_weight_wins(SMALL, 200).sum() == pytest.approx(1)


@pytest.mark.parametrize("reference", [HIGH, LOW])
def test_break_even_carbon_price_equalises_lifetime_cost(reference):
    price = an.break_even_carbon_price(CASE, reference)
    v = evaluate(CASE.base() | {"carbon_price": price}, CASE.weather, CASE.years)
    cost = v[:, KEYS.index("lifetime"), 0]
    assert cost[SOLAR] == pytest.approx(cost[reference])
    assert price > abatement_cost(BASE, SOLAR, reference)[0]


def test_one_at_a_time_is_sorted_and_carbon_price_favours_solar():
    spans = [abs(high - low) for _, low, high in an.one_at_a_time(CASE)]
    assert spans == sorted(spans, reverse=True)
    leads = an.scenario_leads(CASE)
    assert leads["Carbon price $95/t"] > leads["Base case"]


# --- files and interface ----------------------------------------------------------

@pytest.mark.parametrize(("old", "new", "message"), [
    ("years = 20\n", "", "missing: years"),
    ("range = [6, 10, 16]", "range = [16, 10, 6]", "load_w"),
    ("load_w = {", "lod_w = {", "missing or unknown parameters: load_w, lod_w"),
    ("{ pv_w = 200 }", "{ panels = 200 }", "unknown parameters: panels"),
    ("social = 0.25", "social = -1", "weights"),
    ("visits = 12 ", "visits = 0 ", "scales"),
])
def test_bad_case_files_are_explained(tmp_path, old, new, message):
    text = CASE_FILE.read_text().replace("../data", str(CASE_FILE.parents[1] / "data"))
    assert old in text
    path = tmp_path / "case.toml"
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(ValueError, match=message):
        load_case(path)


def test_figures_are_written(tmp_path):
    paths = save_all(SMALL, tmp_path)
    assert len(paths) == len(FIGURES) and all(p.stat().st_size > 0 for p in paths)


def test_cli(capsys, tmp_path):
    assert main(["report", str(CASE_FILE)]) == 0
    assert "TOPSIS" in capsys.readouterr().out
    assert main(["inputs", str(CASE_FILE)]) == 0
    assert "Assumption" in capsys.readouterr().out
    assert main(["report", str(tmp_path / "none.toml")]) == 1
