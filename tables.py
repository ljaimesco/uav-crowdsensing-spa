"""Prints every table of the paper from results/rev_*.csv (mean and 95% CI half-width over missions)."""
import csv, sys, numpy as np
from scipy import stats
def load(n): return [{k: (v if k in ("policy", "slack") else float(v) if v not in ("",) else np.nan) for k, v in r.items()} for r in csv.DictReader(open(f"results/rev_{n}.csv"))]
def col(rows, m, **w): return np.array([r[m] for r in sorted((r for r in rows if all(r[k] == v for k, v in w.items())), key=lambda r: r["mission"])])
def ci(x): return x.mean(), stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
def show(R, ms, by, vals, pols):
    for m in ms:
        print("\n##", m); print("%-8s" % by, *("%-18s" % p for p in pols))
        for v in vals: print("%-8s" % v, *("%8.4g ±%-8.2g" % ci(col(R, m, policy=p, **{by: v})) for p in pols))
if __name__ == "__main__":
    A = load("sweep"); P = ("spa", "greedy", "matching", "random", "legacy", "central")
    show(A, ("entropy", "overdue", "gap", "utility", "payout", "participation", "delay", "slack_used", "margin_mean", "margin_min", "energy", "violations", "visits_cv", "never"), "R", range(200, 1000, 100), P)
    print("\ncycles", sum(r["cycles"] for r in A if r["policy"] == "spa"), "breaks", sum(r["breaks"] for r in A if r["policy"] == "spa"), "of", 100 * 8 * 30, "min margin spa", min(r["margin_min"] for r in A if r["policy"] == "spa"), "max slack used", )
    for p in ("greedy", "matching", "random", "legacy", "central"):
        print(p, "SPA rel. diff % by R:", {m: [round(100 * (col(A, m, policy="spa", R=R).mean() / col(A, m, policy=p, R=R).mean() - 1), 1) for R in range(200, 1000, 100)] for m in ("entropy", "overdue", "utility", "payout")})
    B = load("budget"); print("\n# equal spending"); show(B, ("entropy", "overdue", "gap", "utility", "payout", "R", "participation"), "R0", (200, 400, 600), P[:4])
    for R0 in (200, 400, 600):
        for p in P[1:4]:
            for m in ("entropy", "overdue"):
                d = col(B, m, policy="spa", R0=R0) - col(B, m, policy=p, R0=R0); print(R0, p, m, "diff %.4f ±%.4f" % ci(d), "rel %.1f%%" % (100 * d.mean() / col(B, m, policy=p, R0=R0).mean()), "p=%.1g" % stats.wilcoxon(d).pvalue)
    print("max |payout/budget-1|", max(abs(r["payout"] / r["budget"] - 1) for r in B))
    C = load("crowd"); print("\n# crowding"); show(C, ("entropy", "overdue", "utility", "participation", "cycles"), "N", (5, 10, 20, 40, 80), P[:4])
    F = load("fleet"); print("\n# fleet"); show(F, ("entropy", "overdue", "utility", "participation", "delay", "ms_per_epoch"), "N", (10, 25, 50, 100, 200), P[:4]); print("cycles", {N: sum(col(F, "cycles", policy="spa", N=N)) for N in (10, 25, 50, 100, 200)})
    L = load("loss"); print("\n# loss"); show(L, ("entropy", "overdue", "utility", "regret", "gainers", "settled"), "loss", (0., .05, .1, .2, .4, 1.), ("lossy",))
    K = load("slack"); print("\n# slack"); show(K, ("entropy", "overdue", "violations", "participation", "delay", "slack_used"), "slack", ("20-90", "10-45", "5-25"), ("spa", "greedy", "matching", "legacy"))
