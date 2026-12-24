"""Jain fairness of per-flight earnings (every policy ends with the final participation check), and best-response effort per epoch, on the 100 missions of the sweep."""
import bisect, random, sys
from multiprocessing import Pool
import numpy as np
from scipy import stats
from spa_uav import Epoch, Game, Params, Scenario, OPT_OUT, generate
from spa_uav import policies as P
from spa_uav.revision import enough_battery, matching
S = Scenario(); PR = Params(); REW = tuple(range(200, 1000, 100))
def jain(u): u = np.maximum(u, 0.); return u.sum() ** 2 / (len(u) * (u ** 2).sum()) if (u ** 2).sum() > 0 else np.nan
def one(m):
    d = enough_battery(generate(S, 10_000 + m)); out = []
    for R in REW:
        for p in ("spa", "greedy", "matching"):
            rng = random.Random(10_000 + m); h = [[-float(a)] for a in d["init_age"]]; U = []; sw = []; ck = []; neg = 0
            for e, l in enumerate(d["legs"]):
                g = Game(Epoch(e * S.epoch_len, l["orig"], l["dest"], l["energy"], l["slack"], d["psi"], d["tau"], h), R, PR)
                if p == "spa": r = P.spa(g, rng); a = r.assign; sw.append(r.switches); ck.append(r.checks)
                else: a = P.greedy(g, rng) if p == "greedy" else matching(g, rng)
                u = [g.utility(i, k, a) for i, k in enumerate(a)]; U += u; neg += getattr(g, 'withdrawn', 0); assert min(u) >= 0
                for i, k in enumerate(a):
                    if k != OPT_OUT: bisect.insort(h[k], float(g.arr[i, k]))
            out.append((R, p, jain(U), neg / len(U), np.mean(sw) if sw else np.nan, np.max(sw) if sw else np.nan, np.mean(ck) if ck else np.nan))
    return out
if __name__ == "__main__":
    with Pool(2) as q: X = [x for r in q.map(one, range(100)) for x in r]
    import csv
    with open("results/rev_fairness.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["R", "policy", "jain", "withdrawn_share", "switches_mean", "switches_max", "checks_mean"]); w.writerows(X)
    for R in REW:
        v = {}
        for p in ("spa", "greedy", "matching"):
            r = np.array([x[2:] for x in X if x[0] == R and x[1] == p]); v[p] = r[:, 0]
            h = stats.t.ppf(.975, 99) * r[:, 0].std(ddof=1) / 10
            print(R, p, "Jain %.3f ±%.3f" % (r[:, 0].mean(), h), "withdrawn at the check %.2f%%" % (100 * r[:, 1].mean()), *(("switches mean %.1f max %d, checks %.1f" % (r[:, 2].mean(), r[:, 3].max(), r[:, 4].mean()),) if p == "spa" else ()))
        print("   SPA-greedy wins", (v["spa"] > v["greedy"]).sum(), "p=%.1g" % stats.wilcoxon(v["spa"], v["greedy"]).pvalue, "| SPA-matching wins", (v["spa"] > v["matching"]).sum(), "p=%.1g" % stats.wilcoxon(v["spa"], v["matching"]).pvalue)
