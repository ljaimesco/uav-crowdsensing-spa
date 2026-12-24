"""Does the advantage of SPA survive slower braking? Stop time v/alpha from 2.5 to 15 s, R = 800, equal spending per mission.
python stop_time.py -> results/rev_stop.csv"""
import csv
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from tables import ci
from spa_uav import Params, Scenario, generate
from spa_uav.revision import enough_battery, run
S = Scenario(); TS = (2.5, 5., 10., 15.); R0 = 800
def job(m):
    rows = []
    for ts in TS:
        pr = replace(Params(), accel=Params().speed / ts); d = enough_battery(generate(S, 10_000 + m), pr)
        ref = run(S, d, "spa", R0, pr, seed=10_000 + m); rows.append(dict(ref, mission=m, ts=ts))
        for p in ("greedy", "matching"):
            lo, hi, best = 400., 2400., None
            for _ in range(14):
                R = (lo + hi) / 2; o = run(S, d, p, R, pr, seed=10_000 + m)
                if best is None or abs(o["payout"] - ref["payout"]) < abs(best["payout"] - ref["payout"]): best = o
                if abs(best["payout"] / ref["payout"] - 1) < .002: break
                lo, hi = (R, hi) if o["payout"] < ref["payout"] else (lo, R)
            rows.append(dict(best, mission=m, ts=ts))
    return rows
if __name__ == "__main__":
    with Pool(2) as q: X = sum(q.map(job, range(100), chunksize=1), [])
    with open("results/rev_stop.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(X[0])); w.writeheader(); w.writerows(X)
    c = lambda ts, p, k: np.array([x[k] for x in X if x["ts"] == ts and x["policy"] == p])
    for ts in TS:
        s = c(ts, "spa", "overdue"); print(ts, "detours %.1f%%" % (100 * c(ts, "spa", "participation").mean()), "utility %.1f" % c(ts, "spa", "utility").mean(), "delay %.1f" % c(ts, "spa", "delay").mean(),
            *("%s %.1f ±%.1f" % (p, *ci(100 * c(ts, p, "overdue"))) for p in ("spa", "greedy", "matching")), *("rel %s %.1f%% wins %d payout err %.4f" % (p, 100 * (s.mean() / c(ts, p, "overdue").mean() - 1), (s < c(ts, p, "overdue")).sum(), abs(c(ts, p, "payout") / c(ts, "spa", "payout") - 1).max()) for p in ("greedy", "matching")))
