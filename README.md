# Data-Driven Incentive Mechanisms for UAV Crowdsensing

Code and results for the paper

> L. G. Jaimes, A. Dina, and J. M. Calderon, "Data-Driven Incentive Mechanisms for UAV Crowdsensing in Networked
> Urban Environments," manuscript under review.

A platform pays delivery UAVs to make a short detour and take a sample at a point of sensing interest (PsI). The
payment grows with the time since the last sample at the same PsI, so the value of a detour depends on what the
other UAVs do. The code builds this game for each decision epoch, solves it with Smart PsI Allocation (SPA: best
responses, with a reward cut when choices cycle), and enforces each UAV's delivery slack and battery reserve. It
compares SPA with Greedy, stable matching, Random, an exact central planner, and SPA without limits, and it flies
the planned routes in the MuJoCo physics engine.

## Install

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt

Python 3.10 or later. MuJoCo and `gcc` are needed only for the simulated flights. Quick check:

    python -m pytest -q tests

## Reproducing the paper

Run every script from the top folder. Seeds are fixed, and all policies face the same missions. The raw results used
in the paper are included in `results/`, so the tables and figures can be rebuilt without repeating the experiments:

    python make_paper_assets.py paper_assets   # Tables 4 and 6 to 12, Figures 3 to 5
    python tables.py                           # prints the main results as text

| Paper item | Script | Output in `results/` |
|---|---|---|
| Table 4 (game with no equilibrium) | `experiments.py`, then `cycle_demo.py` | `cycle_certificate.json` |
| Table 6 (small games), stress test of reward cuts | `experiments.py` | `exp1_exact.csv`, `exp2_stress.csv` |
| Fig. 3, Table 7 (main comparison) | `revision_experiments.py sweep` | `rev_sweep.csv` |
| Table 8 (equal spending) | `revision_experiments.py budget` | `rev_budget.csv` |
| Table 9 (fairness) | `fairness_convergence.py` | `rev_fairness.csv` |
| Table 10 (delivery and battery limits) | `revision_experiments.py slack` | `rev_slack.csv` |
| Fig. 4, Table 11 (number of flights) | `revision_experiments.py crowd` | `rev_crowd.csv` |
| Table 12 (larger fleets) | `revision_experiments.py fleet` | `rev_fleet.csv` |
| Fig. 5 (lost messages) | `revision_experiments.py loss` | `rev_loss.csv` |
| Payment timing, late messages, budgets set on other missions | `extra_checks.py` | `rev_extra.json` |
| Number of messages for larger fleets | `message_count.py` | `messages.json` |
| Table 13 (simulated flights) | `mujoco_test/flight_test.py` | `mujoco.json` |
| Extra battery margin in wind | `mujoco_test/wind_margin.py` | `wind_margin.json` |
| Table 14 (stop time) | `stop_time.py` | `rev_stop.csv` |

On 2 cores, `experiments.py` takes about 2 minutes, `revision_experiments.py` about 15, and the MuJoCo flights about
10. Computing times in Table 12 depend on the machine.

## Layout

| Path | Content |
|---|---|
| `spa_uav/model.py` | Game, payment, and flight model (time and energy of a detour, stops included) |
| `spa_uav/policies.py` | SPA with reward cuts, Greedy, exact enumeration, and the final participation check |
| `spa_uav/mission.py` | Mission generator and the default scenario |
| `spa_uav/revision.py` | Random, stable matching, central planner, lost messages, delay and battery metrics |
| `mujoco_test/` | Quadrotor model, controller (C), and comparison with the numerical model |
| `results/` | Raw results: one row per mission, policy, and setting |
| `tests/` | Equilibrium, cycle breaking, limits, and reproducibility checks |

In the result files, the policy called `legacy` is SPA without the delivery and battery limits.

## Limits

Battery, slack, deadline, and power values are assumptions, not measurements from a fleet. The simulated flights use
one UAV at a time, with no obstacles or conflicts. The power constants were chosen to give 360 W in cruise and 400 W
in hover.

## License

MIT; see `LICENSE`.
