"""Experiments of the revision. python revision_experiments.py [name ...]; CSV output in results/."""
import csv, os, sys, time
from multiprocessing import Pool
import math
from dataclasses import replace
import numpy as np
from spa_uav import Scenario, Params, generate
from spa_uav.revision import enough_battery, run, scaled_scenario
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
POL = ("spa", "greedy", "matching", "random", "legacy", "central")
REW = tuple(range(200, 1000, 100)); NM = 100; S = Scenario()

def j_sweep(m):
    d = enough_battery(generate(S, 10_000 + m))
    return [dict(run(S, d, p, R, seed=10_000 + m), mission=m) for R in REW for p in POL]

def j_budget(m):
    """Every policy gets the payout SPA generates at R0: its own R is found by bisection."""
    d = enough_battery(generate(S, 10_000 + m)); rows = []
    for R0 in (200, 400, 600):
        ref = run(S, d, "spa", R0, seed=10_000 + m); B = ref["payout"]; rows.append(dict(ref, mission=m, R0=R0, budget=B))
        for p in ("greedy", "matching", "random"):
            lo, hi, best = R0 * .5, R0 * 4., None
            for _ in range(14):
                R = (lo + hi) / 2; o = run(S, d, p, R, seed=10_000 + m)
                if best is None or abs(o["payout"] - B) < abs(best["payout"] - B): best = o
                if abs(best["payout"] / B - 1) < .002: break
                if o["payout"] < B: lo = R
                else: hi = R
            rows.append(dict(best, mission=m, R0=R0, budget=B))
    return rows

def j_crowd(m):
    rows = []
    for N in (5, 10, 20, 40, 80):
        s = replace(S, N=N); d = enough_battery(generate(s, 30_000 + m))
        rows += [dict(run(s, d, p, 400, seed=30_000 + m), mission=m) for p in ("spa", "greedy", "matching", "random", "legacy")]
    return rows

def j_fleet(m):
    rows = []
    for N in (10, 25, 50, 100, 200):
        s = replace(S, N=N, M=2 * N, map_m=2000. * math.sqrt(N / 10)); d = enough_battery(scaled_scenario(s, 40_000 + m))
        for p in ("spa", "greedy", "matching", "random"):
            t = time.perf_counter(); o = run(s, d, p, 400, seed=40_000 + m)
            rows.append(dict(o, mission=m, ms_per_epoch=1000 * (time.perf_counter() - t) / s.epochs))
    return rows

def j_loss(m):
    d = enough_battery(generate(S, 10_000 + m))
    return [dict(run(S, d, "lossy", 400, seed=10_000 + m, loss=q), mission=m) for q in (0., .05, .1, .2, .4, 1.)]

def j_slack(m):
    rows = []
    for lab, sl in (("20-90", (20., 90.)), ("10-45", (10., 45.)), ("5-25", (5., 25.))):
        s = replace(S, slack_range=sl); d = enough_battery(generate(s, 20_000 + m))
        rows += [dict(run(s, d, p, 400, seed=20_000 + m), mission=m, slack=lab) for p in ("spa", "greedy", "matching", "legacy")]
    return rows

J = dict(sweep=j_sweep, budget=j_budget, crowd=j_crowd, loss=j_loss, slack=j_slack, fleet=j_fleet)
if __name__ == "__main__":
    for name in (sys.argv[1:] or J):
        t = time.time()
        with Pool(2) as p: rows = sum(p.map(J[name], range(NM), chunksize=1), [])
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(f"{OUT}/rev_{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
        print(name, len(rows), "rows, %.0f s" % (time.time() - t), flush=True)
