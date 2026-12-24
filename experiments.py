"""Regenerates every result from fixed seeds.

    python experiments.py            # full run (about two minutes)
    python experiments.py --quick    # small run for a smoke test

Outputs go to results/: one CSV per experiment, one cycle certificate (JSON),
and summary.md with the tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from dataclasses import replace

import numpy as np
from scipy import stats

from spa_uav import OPT_OUT, Epoch, Game, Params, Scenario, exact, generate, greedy, run_mission, spa

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
PARAMS = Params()


def write_csv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def free_game(seed, N, M, R, tau, side=500.0):
    """Single-epoch game in which battery and slack never bind."""
    rng = np.random.default_rng(seed)
    ep = Epoch(t0=0.0, orig=rng.uniform(0, side, (N, 2)), dest=rng.uniform(0, side, (N, 2)),
               energy=np.full(N, 1e6), slack=np.full(N, 1e9), psi=rng.uniform(0, side, (M, 2)),
               tau=np.full(M, tau), history=[[] for _ in range(M)])
    return Game(ep, R, PARAMS, enforce=True), ep


def participation(assign):
    return sum(k != OPT_OUT for k in assign) / len(assign)


# ---- Experiment 1: small games solved exactly --------------------------------
def exp1_exact(regimes):
    rows, certificate = [], None
    for reg in regimes:
        mk = lambda seed: free_game(seed, reg["N"], reg["M"], reg["R"], reg["tau"])
        for seed in range(reg["games"]):
            g, ep = mk(seed)
            ex = exact(g)
            w_nash = [w for _, w in ex["nash"]]
            g_ad, _ = mk(seed)
            r_ad = spa(g_ad, random.Random(seed), adapt="global")
            a_gr = greedy(mk(seed)[0], random.Random(seed))
            w_opt = ex["w_opt"]
            eff = (lambda a: g.welfare(a) / w_opt if w_opt > 1e-9 else float("nan"))
            rows.append(dict(
                regime=reg["name"], seed=seed, profiles=ex["size"], n_nash=len(ex["nash"]),
                br_cycle=int(ex["br_cycle"]), spa_breaks=r_ad.breaks,
                final_reward=float(g_ad.R[0]), spa_is_nash_final=int(g_ad.is_nash(r_ad.assign)),
                part_opt=participation(ex["opt"]), part_spa=participation(r_ad.assign),
                eff_spa=eff(r_ad.assign), eff_greedy=eff(a_gr),
                eff_best_nash=(max(w_nash) / w_opt if w_nash and w_opt > 1e-9 else float("nan")),
                eff_worst_nash=(min(w_nash) / w_opt if w_nash and w_opt > 1e-9 else float("nan"))))
            if certificate is None and ex["br_cycle"]:
                for order in range(500):                  # find a run that walks the cycle
                    r = spa(mk(seed)[0], random.Random(order), adapt=None)
                    if r.cycled:
                        break
                else:
                    continue
                steps = []
                for s, (i, x, y) in r.cycle:
                    a = list(s)
                    steps.append(dict(state=list(s), uav=i, move_from=x, move_to=y,
                                      utility_before=g.utility(i, x, a), utility_after=g.utility(i, y, a),
                                      utility_of_every_option={str(k): g.utility(i, k, a) for k in g.options[i]}))
                certificate = dict(
                    regime=reg, seed=seed, order_seed=order, params=PARAMS.__dict__,
                    orig=ep.orig.tolist(), dest=ep.dest.tolist(), psi=ep.psi.tolist(),
                    arrival=g.arr.tolist(), cost=g.cost.tolist(), cycle=steps,
                    profiles_enumerated=ex["size"],
                    pure_nash_equilibria=[a for a, _ in ex["nash"]],
                    note="Option -1 is opting out. Each move is the mover's strict best response over "
                         "every option listed. pure_nash_equilibria is the complete list obtained by "
                         "enumerating all profiles of this game.")
    if certificate:
        json.dump(certificate, open(os.path.join(OUT, "cycle_certificate.json"), "w"), indent=1)
    write_csv("exp1_exact.csv", rows)
    return rows, certificate


# ---- Experiment 2: cycle stress sweep ----------------------------------------
def exp2_stress(n_seeds):
    rows = []
    for N in (6, 8, 10):
        for M in (2, 3, 4):
            for tau in (10.0, 20.0, 40.0):
                cyc, brk, red, p_ad, p_free, allout, unstable = 0, [], [], [], [], [], 0
                for seed in range(n_seeds):
                    r0 = spa(free_game(seed, N, M, 800.0, tau)[0], random.Random(seed), adapt=None)
                    if not r0.cycled:
                        continue
                    cyc += 1
                    g1, _ = free_game(seed, N, M, 800.0, tau)
                    r1 = spa(g1, random.Random(seed), adapt="global")
                    unstable += int(not (r1.converged and g1.is_nash(r1.assign)))
                    brk.append(r1.breaks)
                    red.append(1.0 - g1.R[0] / 800.0)
                    p_ad.append(participation(r1.assign))
                    p_free.append(participation(r0.assign))
                    allout.append(participation(r1.assign) == 0.0)
                rows.append(dict(
                    N=N, M=M, tau=tau, runs=n_seeds, cycled_runs=cyc, cycle_rate=cyc / n_seeds,
                    mean_breaks=float(np.mean(brk)) if brk else 0.0,
                    max_breaks=int(np.max(brk)) if brk else 0,
                    mean_reward_cut=float(np.mean(red)) if red else 0.0,
                    max_reward_cut=float(np.max(red)) if red else 0.0,
                    participation_at_cycle=float(np.mean(p_free)) if p_free else float("nan"),
                    participation_after=float(np.mean(p_ad)) if p_ad else float("nan"),
                    all_opt_out=int(np.sum(allout)) if allout else 0,
                    not_stable=unstable))
    write_csv("exp2_stress.csv", rows)
    return rows


# ---- Experiment 3: policy comparison on full missions --------------------------
def exp3_missions(n_missions, rewards, scn):
    pols = ("spa", "legacy", "greedy", "nearest", "none")
    rows = []
    for m in range(n_missions):
        data = generate(scn, 10_000 + m)
        for R in rewards:
            for pol in pols:
                if pol == "none" and R != rewards[0]:
                    continue
                out = run_mission(scn, data, pol, R, PARAMS, seed=10_000 + m)
                out["mission"] = m
                rows.append(out)
    write_csv("exp3_missions.csv", rows)
    return rows


def exp3b_constraints(n_missions, scn, R=500):
    """How much the delivery slack matters: same missions, tighter slack."""
    rows = []
    for label, slack in (("20 to 90 s", (20.0, 90.0)), ("10 to 45 s", (10.0, 45.0)), ("5 to 25 s", (5.0, 25.0))):
        s = replace(scn, slack_range=slack)
        for m in range(n_missions):
            data = generate(s, 20_000 + m)
            for pol in ("spa", "legacy", "greedy"):
                out = run_mission(s, data, pol, R, PARAMS, seed=20_000 + m)
                out.update(mission=m, slack=label)
                rows.append(out)
    write_csv("exp3b_constraints.csv", rows)
    return rows


# ---- Experiment 4: scaling in N and M -----------------------------------------
def exp4_scaling(n_seeds, sizes):
    rows = []
    for N in sizes:
        for M in sizes:
            scn = Scenario(N=N, M=M, epochs=1)
            ms, ev, sw = [], [], []
            for seed in range(n_seeds):
                data = generate(scn, 50_000 + seed)
                leg = data["legs"][0]
                ep = Epoch(0.0, leg["orig"], leg["dest"], leg["energy"], leg["slack"], data["psi"],
                           data["tau"], [[-float(a)] for a in data["init_age"]])
                g = Game(ep, 400.0, PARAMS)
                t = time.perf_counter()
                r = spa(g, random.Random(seed))
                ms.append(1000 * (time.perf_counter() - t))
                ev.append(g.evals)
                sw.append(r.switches)
            rows.append(dict(N=N, M=M, runtime_ms=float(np.mean(ms)), utility_evals=float(np.mean(ev)),
                             switches=float(np.mean(sw))))
    write_csv("exp4_scaling.csv", rows)
    return rows


# ---- summary -------------------------------------------------------------------
def fmt(v):
    m, h = ci95(v)
    return "%.3g ± %.2g" % (m, h)


def summarize(e1, cert, e2, e3, e3b, e4, regimes, rewards, n_missions):
    L = ["# Results summary", "",
         "All numbers are regenerated by `python experiments.py` from fixed seeds.",
         "Parameters are working assumptions (see `spa_uav/model.py` and `spa_uav/mission.py`).", ""]
    L += ["## 1. Small games solved exactly", "",
          "Every assignment of each game is enumerated, so equilibria, cycles and the optimum are exact.", "",
          "| Regime | Games | Best-response graph has a cycle | Of those, a pure equilibrium also exists | Games with no pure equilibrium | SPA efficiency | Greedy efficiency | Worst equilibrium efficiency |",
          "|---|---|---|---|---|---|---|---|"]
    for reg in regimes:
        r = [x for x in e1 if x["regime"] == reg["name"]]
        cyc = [x for x in r if x["br_cycle"]]
        L.append("| %s (N=%d, M=%d, tau=%g s, R=%g) | %d | %d | %d of %d | %d | %.3f | %.3f | %.3f |" % (
            reg["name"], reg["N"], reg["M"], reg["tau"], reg["R"], len(r), len(cyc),
            sum(x["n_nash"] > 0 for x in cyc), len(cyc), sum(x["n_nash"] == 0 for x in r),
            np.nanmean([x["eff_spa"] for x in r]), np.nanmean([x["eff_greedy"] for x in r]),
            np.nanmean([x["eff_worst_nash"] for x in r])))
    L += ["", "Efficiency is the welfare of the returned assignment at the nominal reward, divided by the exact optimum.",
          "SPA returned a verified equilibrium of the final game in %d of %d games." % (
              sum(x["spa_is_nash_final"] for x in e1), len(e1)), ""]
    if cert:
        L += ["Cycle certificate: regime `%s`, seed %d, a cycle of %d best-response moves; the same game has %d "
              "pure-strategy equilibria among its %d assignments (`cycle_certificate.json`)." % (
                  cert["regime"]["name"], cert["seed"], len(cert["cycle"]),
                  len(cert["pure_nash_equilibria"]), cert["profiles_enumerated"]), ""]
    L += ["## 2. Cycle stress sweep (R = 800, random best-response order)", "",
          "| N | M | tau (s) | Runs | Runs that cycled | Mean breaks | Max breaks | Mean reward cut | Max reward cut | Participation at cycle | Participation after | Ended with all opting out | Not stable |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in e2:
        na = lambda v: "n/a" if np.isnan(v) else "%.2f" % v
        L.append("| %d | %d | %.0f | %d | %d | %.2f | %d | %.1f%% | %.1f%% | %s | %s | %d | %d |" % (
            x["N"], x["M"], x["tau"], x["runs"], x["cycled_runs"], x["mean_breaks"], x["max_breaks"],
            100 * x["mean_reward_cut"], 100 * x["max_reward_cut"], na(x["participation_at_cycle"]),
            na(x["participation_after"]), x["all_opt_out"], x["not_stable"]))
    tot = sum(x["cycled_runs"] for x in e2)
    L += ["", "Total: %d cycling runs out of %d." % (tot, sum(x["runs"] for x in e2)), ""]
    L += ["## 3. Policy comparison (%d matched missions; mean ± 95%% CI half-width over missions)" % n_missions, ""]
    for metric, label in (("deadline_violation", "Share of time past the revisit deadline (lower is better)"),
                          ("worst_gap_mean", "Longest gap per intersection, mean (s)"),
                          ("payout", "Total payout (credits)"),
                          ("uav_utility", "Net utility per delivery leg (credits)"),
                          ("participation", "Share of legs that detour"),
                          ("infeasible_share", "Share of detours that break the delivery slack or battery reserve")):
        L += ["**%s**" % label, "", "| R | SPA | Original SPA (no constraints) | Greedy | Nearest |", "|---|---|---|---|---|"]
        for R in rewards:
            L.append("| %d | %s |" % (R, " | ".join(
                fmt([x[metric] for x in e3 if x["policy"] == pol and x["R"] == R])
                for pol in ("spa", "legacy", "greedy", "nearest"))))
        L.append("")
    L += ["With no sensing at all, the deadline violation share is %.3f." % np.mean(
        [x["deadline_violation"] for x in e3 if x["policy"] == "none"]), ""]
    Rm = rewards[len(rewards) // 2]
    key = lambda pol: [x["deadline_violation"] for x in sorted(
        (x for x in e3 if x["policy"] == pol and x["R"] == Rm), key=lambda x: x["mission"])]
    a, b = key("spa"), key("greedy")
    if len(a) >= 6 and any(u != v for u, v in zip(a, b)):
        L += ["Wilcoxon signed-rank test, SPA vs Greedy, deadline violation at R = %d, paired over %d missions: "
              "two-sided p = %.3g." % (Rm, len(a), stats.wilcoxon(a, b).pvalue), ""]
    spa_rows = [x for x in e3 if x["policy"] == "spa"]
    L += ["SPA met a cycle in %d of %d epoch games across the sweep; all were resolved by the reward adjustment." % (
        sum(x["cycle_epochs"] for x in spa_rows), len(spa_rows) * SCN_EPOCHS), ""]
    assert all(x["unstable_epochs"] == 0 for x in spa_rows)
    L += ["**Effect of the delivery slack (R = 500)**", "",
          "| Slack | Policy | Deadline violation | Detours breaking a constraint | Share of legs that detour |", "|---|---|---|---|---|"]
    for slack in dict.fromkeys(x["slack"] for x in e3b):
        for pol, name in (("spa", "SPA"), ("legacy", "Original SPA (no constraints)"), ("greedy", "Greedy")):
            r = [x for x in e3b if x["slack"] == slack and x["policy"] == pol]
            L.append("| %s | %s | %s | %s | %s |" % (slack, name, fmt([x["deadline_violation"] for x in r]),
                                                    fmt([x["infeasible_share"] for x in r]),
                                                    fmt([x["participation"] for x in r])))
    L += ["", "## 4. Scaling (one epoch game, mean over seeds)", "",
          "| N | M | Runtime (ms) | Utility evaluations | Switches |", "|---|---|---|---|---|"]
    for x in e4:
        L.append("| %d | %d | %.2f | %.0f | %.1f |" % (x["N"], x["M"], x["runtime_ms"], x["utility_evals"], x["switches"]))
    lx = np.log([[x["N"], x["M"]] for x in e4])
    A = np.c_[np.ones(len(lx)), lx]
    coef = np.linalg.lstsq(A, np.log([x["utility_evals"] for x in e4]), rcond=None)[0]
    L += ["", "Log-log fit: utility evaluations grow as N^%.2f x M^%.2f." % (coef[1], coef[2]), ""]
    text = "\n".join(L) + "\n"
    open(os.path.join(OUT, "summary.md"), "w").write(text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    q = ap.parse_args().quick
    os.makedirs(OUT, exist_ok=True)
    rewards = [200, 600] if q else [100, 200, 300, 400, 500, 600, 700, 800]
    n_missions = 6 if q else 30
    SCN_EPOCHS = 10 if q else 30
    scn = Scenario(epochs=SCN_EPOCHS)
    regimes = [dict(name="tight-5", N=5, M=2, R=800.0, tau=15.0, games=60 if q else 1000),
               dict(name="tight-6", N=6, M=2, R=800.0, tau=15.0, games=60 if q else 1000),
               dict(name="tight-6x3", N=6, M=3, R=800.0, tau=15.0, games=10 if q else 300),
               dict(name="moderate", N=5, M=3, R=400.0, tau=60.0, games=60 if q else 500)]
    t0 = time.time()
    e1, cert = exp1_exact(regimes)
    e2 = exp2_stress(100 if q else 3000)
    e3 = exp3_missions(n_missions, rewards, scn)
    e3b = exp3b_constraints(n_missions, scn)
    e4 = exp4_scaling(3 if q else 20, (10, 20) if q else (10, 20, 40, 80))
    print(summarize(e1, cert, e2, e3, e3b, e4, regimes, rewards, n_missions))
    print("elapsed: %.1f s" % (time.time() - t0))
