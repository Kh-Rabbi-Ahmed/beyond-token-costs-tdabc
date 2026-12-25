# When does an AI agent pay in a loan-application process?

Code, derived data and result tables for the paper *Beyond Token Costs: When Does an AI Agent Pay in a Loan-Application Process?* The analysis prices human work in the BPI Challenge 2017 loan-application log with time-driven activity-based costing and estimates, activity by activity, whether a confidence-gated AI agent pays, using a Monte Carlo analysis over assumed parameters.

## Repository layout

```
src/track3/
    config.py           constants, parameter ranges, activity classes, palette
    model.py            gated execution model, policy search, break-even values
    simulation.py       all Monte Carlo analyses and result tables
    logdata.py          event-log processing, activity profile, credit anchor
    inputs.py           reading and writing the model inputs
    sensitivity.py      minute-cap and minute-scaling sensitivity
    validation.py       stochastic check of the closed-form gate expressions
    figures_results.py  figures drawn from the result tables
    figures_log.py      figures drawn from the event log
    style.py            figure style and saving
scripts/
    profile_log.py      activity profile and model inputs from the event log
    run_simulation.py   Monte Carlo analysis, writes results/
    sensitivity.py      minute-cap and minute-scaling sensitivity
    make_figures.py     writes figures/
    validate_gate.py    closed-form check against a stochastic simulation
tests/                  unit tests
data/
    Activity_Classification_Table_v2.xlsx
    derived/            activity profile, lifecycle counts, model inputs
    raw/                event log (not distributed)
results/                result tables of the Monte Carlo analysis
figures/                figures of the paper
```

## Installation

```
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

Python 3.10 or newer.

## Data

The event log is the BPI Challenge 2017 log (van Dongen, 2017, doi:10.4121/uuid:5f3067df-f10b-45da-b98b-86ae4c7a310b), converted to a CSV file with these columns:

`case:concept:name`, `concept:name`, `org:resource`, `time:timestamp`, `lifecycle:transition`, `CreditScore`, `case:RequestedAmount`

Place it at `data/raw/bpi_2017_cleaned.csv`. The resource `User_1` is treated as the automated system. An application is successful if it reaches `A_Pending` (an accepted offer); cost per successful task divides by the 17,228 such applications.

`data/derived/` holds the output of the profiling step, so the simulation and the figures that do not use the log run without the raw file.

## Reproduction

```
python scripts/profile_log.py
python scripts/run_simulation.py
python scripts/make_figures.py
python scripts/validate_gate.py
python scripts/sensitivity.py
```

`profile_log.py` needs the event log and writes `data/derived/`. `run_simulation.py` reads `data/derived/inputs.json`, uses 4,000 draws with seed 2026 and takes about two minutes. `sensitivity.py` needs the event log for the minute-cap analysis (caps of 15, 30 and 60 minutes; add `--skip-caps` to run only the minute-scaling analysis). `make_figures.py` needs the event log for the topology, effort, credit-score and replay figures; add `--skip-log` to draw only the figures that come from the result tables.

Tests:

```
pytest
```

## Outputs

| File in `results/` | Content |
| --- | --- |
| `results_by_activity.csv` | Results for W_Validate application and W_Complete application at share 0.5 and 1.0 |
| `process_total.csv` | Process total and cash at capacity-release shares 0, 0.5 and 1 |
| `drivers.csv` | Rank correlation of each assumed parameter with the process saving |
| `credit_extras.json` | Break-even accuracy, optimistic prior, zero-governance and equal-rate results, sensitivities |
| `share_curve.csv`, `share_break_even.json` | Saving and net hours against the addressable share |
| `frontier.csv` | Share of draws in which the credit decision pays, by catch rate and approval agreement |
| `waterfall.json`, `expected_allocation.json` | Cost bridge and expected allocation of human hours |
| `cash_release_share05.csv`, `cash_release_share10.csv` | Cash against the capacity-release share |
| `release_share_breakeven.json` | Release share needed to break even |
| `radar.json` | Strategy comparison |
| `gate_tradeoff.csv` | Gate trade-off at median parameters |
| `gate_validation.csv` | Closed-form expectations and simulated values of the gate |
| `release_rule.csv` | Share of draws in which deployment pays when the decision is taken at release 0, 0.5 or 1 |
| `minute_scaling_sensitivity.csv` | Key results with all minutes scaled by 0.8, 1.0 and 1.2 |
| `minute_cap_sensitivity.csv` | Interval counts at the floor and the cap, and key results for caps of 15, 30 and 60 minutes |

| Figure | File in `figures/` |
| --- | --- |
| Closed-form check | `fig10_closed_form_validation` |
| Process topology | `fig_topology` |
| Effort concentration | `fig_lorenz` |
| Credit-score leak | `fig_leak` |
| Gate trade-off | `fig_pareto` |
| Break-even against assumed cost | `fig_breakeven_cost` |
| Strategy comparison | `fig_radar` |
| Deployment frontier | `fig_frontier` |
| Share dependence | `fig_share` |
| Cost bridge | `fig_waterfall` |
| Replay of the log | `fig_replay` |
| Allocation of human hours | `fig_alluvial` |
| Drivers | `fig_tornado` |
