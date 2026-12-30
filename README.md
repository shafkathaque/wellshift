# Gas-Driven vs Solar-Electric Controllers at Alberta Well Sites

Many well sites use the pressure of their own natural gas to move control valves, and vent that gas to the air. This project compares that practice with solar-electric controllers, using sustainability indicators, multi-criteria decision analysis (MCDA), uncertainty analysis and sensitivity analysis.

It is a **screening study**. Vent rates, rules and weather come from published sources. Several costs, the electrical load and the equipment data are assumptions, labelled as such in [`cases/default.toml`](cases/default.toml).

![Scores](docs/figures/scores.png)

## Main findings

- **Existing sites:** low-bleed gas controllers score highest at equal weights (0.83, against 0.66 for solar-electric and 0.60 for high-bleed gas). They remove 79 % of the emissions of high-bleed controllers for about $3,000.
- **New sites:** Alberta has required vent gas from pneumatic instruments to be prevented or controlled since 2022. Of the three options, only solar-electric meets that without capturing the gas.
- **Emissions:** solar-electric cuts greenhouse gas by more than 99 % against either gas option.
- **Cost:** solar-electric avoids emissions at about $12/t CO2e against high-bleed gas and $61/t against low-bleed gas. It matches low-bleed gas on lifetime cost only at a constant carbon price of about $123/t, above Alberta's 2026 headline price of $95/t.
- **Winter power:** with 400 W of panels and 4.8 kWh of batteries, a 10 W load had no shortfall in ten years of Grande Prairie weather. At 20 W it fell short on about 11 days a year.

## System boundary

**Functional unit:** control of one well site for 20 years, with one level controller, one pressure controller and one positioner.

| Included | Excluded |
|---|---|
| Vented gas and its lost value | Chemical injection pumps, often the largest vent source |
| Solar panels, batteries and electric actuators | Leaks, flaring and compressor emissions |
| Manufacture of the solar equipment and spare batteries | Manufacture of gas controllers |
| Site visits and their travel | Disposal and recycling |

| Option | Description |
|---|---|
| High-bleed gas | Older controllers at Alberta's generic emission rates; the reference |
| Low-bleed gas | The same site retrofitted with low-vent devices |
| Solar-electric | Electric controllers with panels and batteries; nothing vented |

## Indicators and base-case results

| Pillar | Indicator | High-bleed | Low-bleed | Solar-electric |
|---|---|---|---|---|
| Environmental | Greenhouse gas, t CO2e over 20 years | 2,801 | 601 | 5.5 |
| Environmental | Equipment mass, kg | 0 | 15 | 490 |
| Economic | Upfront cost | $0 | $3,000 | $35,000 |
| Economic | Lifetime cost, present value | $13,432 | $10,504 | $46,608 |
| Technical | Power shortfall, days/year | 0 | 0 | 0 |
| Technical | Site visits per year | 2 | 2 | 3 |
| Social | Gas vented on site, m³/year | 8,192 | 1,752 | 0 |
| Social | Directive 060 status, 0–2 | 0 | 1 | 2 |

Status 0 means above the 2023 limits, 1 means allowed only if installed before 2022, and 2 means allowed at any site.

## Method

**MCDA.** Each pillar has a weight of 25 %, split equally between its two indicators. Indicators are scored on fixed scales, set in the case file, and added up. Two other methods, range scaling and TOPSIS, serve as cross-checks. All three rank low-bleed gas first.

**Solar supply.** Ten years of daily NASA sunlight data are converted to a panel tilted at 65°. A day-by-day battery balance then counts the days on which power runs out. Cold reduces battery capacity.

**Uncertainty.** 5,000 Monte Carlo samples draw every uncertain input from a triangular distribution.

![Uncertainty](docs/figures/uncertainty.png)

**Sensitivity.** Inputs are varied one at a time, pillar weights are swept from 0 to 1, and named scenarios test the carbon price, 20-year methane warming, weather and solar sizing.

![Tornado](docs/figures/tornado.png)

![Weights](docs/figures/weights.png)

## How firm is the ranking?

- Low-bleed gas ranked first in every Monte Carlo sample. That covers the input ranges only, not the choice of indicators, scales or weights.
- Weights matter more. With random indicator weights, low-bleed gas came first in 86 % of cases and solar-electric in 14 %. Solar-electric leads once the social pillar carries about half of the total weight.
- Equipment mass counts as much as greenhouse gas within the environmental pillar. This holds back the solar-electric score, and a study focused on climate would weight it differently.
- The score does not enforce the law: at a new site the rules decide, not the ranking.

![Battery](docs/figures/battery.png)

## Quick start

Requires Python 3.11 or newer.

```bash
pip install -e ".[dev]"
wellshift report cases/default.toml
wellshift inputs cases/default.toml
wellshift figures cases/default.toml --out output
pytest
```

`wellshift inputs` lists every input with its range and source.

## Limitations

- Assumed values need replacing with quotes and site data before any real decision.
- Inputs are sampled independently, although some would move together in practice.
- The battery balance is daily. Snow cover is part of a constant loss factor, not modelled day by day.
- Instrument air, vent gas capture and fuel cells are also possible, but are not compared.
- The carbon price scenario shows the value of avoided emissions. Whether a site actually pays or earns that price depends on its status under Alberta's TIER system.

## Sources

1. Alberta Energy Regulator, [Directive 060](https://static.aer.ca/prd/documents/directives/Directive060.pdf), March 2026, section 8.6.1: vent gas limits for pneumatic devices.
2. Alberta Energy Regulator, [Manual 015](https://static.aer.ca/prd/documents/manuals/Manual015.pdf), August 2026, Tables 21 and 22: emission rates of pneumatic instruments.
3. Calscan Solutions for Emissions Reduction Alberta, [Near Zero Emissions Well Control System, final outcomes report](https://www.eralberta.ca/wp-content/uploads/2025/05/ERA-Final-Outcomes-Report-Calscan-NZEWCS_Final-Final-Version_Aug-19-2022.pdf), 2022: equipment cost and low-bleed rates.
4. NASA POWER, [daily solar and temperature data](https://power.larc.nasa.gov/), 2015–2024.
5. Government of Alberta, [methane emissions](https://www.alberta.ca/albertas-methane-emissions): 100-year warming potential of 28.
6. Prime Minister of Canada, [Canada–Alberta implementation agreement](https://pm.gc.ca/en/news/backgrounders/2026/05/15/implementation-agreement-canada-alberta-memorandum-understanding), May 2026: carbon price.
7. J. A. Duffie and W. A. Beckman, *Solar Engineering of Thermal Processes*: tilted-surface method.
8. IPCC, *Sixth Assessment Report*, Working Group I: 20-year methane warming potential.

## Author

Shafkat Haque. Released under the [MIT License](LICENSE).
