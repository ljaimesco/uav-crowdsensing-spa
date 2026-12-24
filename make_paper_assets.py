"""Writes the paper's tables (tables/*.tex) and figures (Figures/*.pdf) from results/. Usage: python make_paper_assets.py PAPER_DIR"""
import csv, json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tables import load, col, ci
D = sys.argv[1]; os.makedirs(D + "/tables", exist_ok=True); os.makedirs(D + "/Figures", exist_ok=True)
NAME = dict(spa="SPA", greedy="Greedy", matching="Stable matching", random="Random", central="Central optimum", legacy="SPA without limits")
A, B, C, F, L, K = (load(n) for n in ("sweep", "budget", "crowd", "fleet", "loss", "slack"))
def cell(x, d, s=1.): m, h = ci(x * s); return f"${m:.{d}f}\\pm{h:.{d}f}$"
def write(n, s): open(f"{D}/tables/{n}.tex", "w").write(s + "\n")
def tab(spec, head, rows): return "\\begin{tabular}{%s}\n\\toprule\n%s\\\\\n\\midrule\n%s\n\\bottomrule\n\\end{tabular}" % (spec, " & ".join(head), "\n".join(r if r.startswith("\\") else r + "\\\\" for r in rows))
# main comparison
rows = []
for R in (200, 400, 800):
    if rows: rows.append("\\midrule")
    for p in ("spa", "greedy", "matching", "random", "central"):
        g = lambda m, d, s=1.: cell(col(A, m, policy=p, R=R), d, s)
        rows.append(" & ".join([str(R) if p == "spa" else "", NAME[p], g("entropy", 3), g("overdue", 1, 100), g("gap", 0), g("utility", 1), g("participation", 1, 100), g("payout", 1, 1e-3)]))
write("main", tab("rlrrrrrr", ["$R$", "Policy", "$\\bar{\\mathcal U}$", "Overdue (\\%)", "Longest gap (s)", "UAV utility", "Detours (\\%)", "Payout ($10^3$)"], rows))
# equal spending
rows = []
for R0 in (200, 400, 600):
    if rows: rows.append("\\midrule")
    for p in ("spa", "greedy", "matching", "random"):
        g = lambda m, d, s=1.: cell(col(B, m, policy=p, R0=R0), d, s)
        rows.append(" & ".join([("%.1f" % (col(B, "budget", policy="spa", R0=R0).mean() / 1e3)) if p == "spa" else "", NAME[p], "%.0f" % col(B, "R", policy=p, R0=R0).mean(), g("entropy", 3), g("overdue", 1, 100), g("utility", 1)]))
write("budget", tab("rlrrrr", ["Payout ($10^3$)", "Policy", "Mean $R$ used", "$\\bar{\\mathcal U}$", "Overdue (\\%)", "UAV utility"], rows))
# delivery and battery
rows = []
for s, lab in (("20-90", "20 to 90"), ("10-45", "10 to 45"), ("5-25", "5 to 25")):
    if rows: rows.append("\\midrule")
    for p in ("spa", "greedy", "matching", "legacy"):
        g = lambda m, d, q=1.: cell(col(K, m, policy=p, slack=s), d, q)
        rows.append(" & ".join([lab if p == "spa" else "", NAME[p], g("delay", 1), g("slack_used", 1, 100), "0" if col(K, "violations", policy=p, slack=s).max() == 0 else g("violations", 1, 100), "%.1f" % min(col(K, "margin_min", policy=p, slack=s)), g("overdue", 1, 100)]))
write("limits", tab("llrrrrr", ["Slack (s)", "Policy", "Added delay (s)", "Slack used (\\%)", "Limits broken (\\%)", "Lowest margin (Wh)", "Overdue (\\%)"], rows))
# fleet
rows = []
for N in (10, 25, 50, 100, 200):
    g = lambda m, p, d, s=1.: cell(col(F, m, policy=p, N=N), d, s)
    rows.append(" & ".join([str(N), str(2 * N), "%.1f" % (2 * np.sqrt(N / 10)), g("entropy", "spa", 3), g("overdue", "spa", 1, 100), g("overdue", "greedy", 1, 100), g("overdue", "matching", 1, 100), "%.1f" % col(F, "ms_per_epoch", policy="spa", N=N).mean(), "%.1f" % col(F, "ms_per_epoch", policy="greedy", N=N).mean()]))
write("fleet", tab("rrrrrrrrr", ["$N$", "$M$", "Side (km)", "$\\bar{\\mathcal U}$, SPA", "Overdue, SPA", "Overdue, Greedy", "Overdue, Matching", "ms, SPA", "ms, Greedy"], rows))
# small games
E = [r for r in csv.DictReader(open("results/exp1_exact.csv"))]; rows = []
for reg, N, M, tau, R in (("tight-5", 5, 2, 15, 800), ("tight-6", 6, 2, 15, 800), ("tight-6x3", 6, 3, 15, 800), ("moderate", 5, 3, 60, 400)):
    r = [x for x in E if x["regime"] == reg]; av = lambda k: np.nanmean([float(x[k]) for x in r])
    rows.append(" & ".join(map(str, (N, M, tau, R, len(r), sum(int(x["br_cycle"]) for x in r), sum(int(x["n_nash"]) == 0 for x in r), "%.3f" % av("eff_spa"), "%.3f" % av("eff_greedy"), "%.3f" % av("eff_best_nash"), "%.3f" % av("eff_worst_nash")))))
write("small", tab("rrrrrrrrrrr", ["$N$", "$M$", "$\\tau$", "$R$", "Games", "Cycles", "No PNE", "SPA", "Greedy", "Best PNE", "Worst PNE"], rows))
c = json.load(open("results/cycle_certificate.json")); nm = lambda k: "$\\varnothing$" if k == -1 else f"$t_{k+1}$"
write("cycle", tab("clcrr", ["Step", "UAV", "Move", "Before", "After"], [f"{n+1} & $u_{s['uav']+1}$ & {nm(s['move_from'])} $\\rightarrow$ {nm(s['move_to'])} & {s['utility_before']:.1f} & {s['utility_after']:.1f}" for n, s in enumerate(c["cycle"])]))
# fairness
X = [r for r in csv.DictReader(open("results/rev_fairness.csv"))]; rows = []
def fc(R, p, k, d, q=1.):
    x = np.array([float(r[k]) * q for r in X if int(r["R"]) == R and r["policy"] == p]); return "0" if x.max() == 0 else cell(x, d)
for R in (200, 400, 600, 800):
    rows.append(" & ".join([str(R)] + [fc(R, p, "jain", 3) for p in ("spa", "greedy", "matching")] + [fc(R, p, "withdrawn_share", 1, 100) for p in ("spa", "greedy", "matching")]))
write("fairness", "\\begin{tabular}{rrrrrrr}\n\\toprule\n & \\multicolumn{3}{c}{Fairness index $J$} & \\multicolumn{3}{c}{Withdrawn at the check (\\%)}\\\\\n$R$ & SPA & Greedy & Matching & SPA & Greedy & Matching\\\\\n\\midrule\n" + "\n".join(r + "\\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular}")
# figures
plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": .6, "pdf.fonttype": 42})
ST = dict(spa=("#0072B2", "o", "-"), greedy=("#D55E00", "s", "-"), matching=("#009E73", "^", "-"), random=("#777777", "D", "-"), central=("#000000", "x", ":"))
def line(ax, rows, m, by, xs, pols, s=1.):
    for p in pols:
        v = np.array([ci(col(rows, m, policy=p, **{by: x}) * s) for x in xs]); co, mk, ls = ST[p]
        ax.errorbar(xs, v[:, 0], v[:, 1], color=co, marker=mk, ls=ls, ms=4, lw=1.3, capsize=2, label=NAME[p], zorder=3 if p != "central" else 4)
def save(f, n): f.savefig(f"{D}/Figures/{n}.pdf", bbox_inches="tight"); plt.close(f)
RW = list(range(200, 1000, 100)); P5 = ("spa", "greedy", "matching", "random", "central")
f, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), layout="constrained")
line(ax[0], A, "entropy", "R", RW, P5); ax[0].set(xlabel="Reward $R$ (credits)", ylabel="Normalized entropy", title="(a) Evenness of sampling")
line(ax[1], A, "overdue", "R", RW, P5, 100); ax[1].set(xlabel="Reward $R$ (credits)", ylabel="Time overdue (%)", title="(b) Missed revisit deadlines", ylim=(0, None))
line(ax[2], A, "utility", "R", RW, P5); ax[2].set(xlabel="Reward $R$ (credits)", ylabel="Credits per flight", title="(c) UAV utility", ylim=(0, None))
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False); save(f, "reward_sweep")
f, ax = plt.subplots(1, 2, figsize=(6, 2.5), layout="constrained"); NS = [5, 10, 20, 40, 80]
line(ax[0], C, "utility", "N", NS, P5[:4]); line(ax[1], C, "overdue", "N", NS, P5[:4], 100)
for a in ax: a.set_xscale("log"); a.set_xticks(NS, NS); a.minorticks_off(); a.set_xlabel("Flights released per minute, $N$"); a.set_ylim(0, None)
ax[0].set(ylabel="Credits per flight", title="(a) UAV utility"); ax[1].set(ylabel="Time overdue (%)", title="(b) Missed revisit deadlines")
f.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False); save(f, "crowding")
f, ax = plt.subplots(1, 2, figsize=(6, 2.3), layout="constrained"); Q = (0., .05, .1, .2, .4, 1.); x = np.array(Q) * 100
g = np.array([ci(col(L, "gainers", loss=q) * 100) for q in Q]); o = np.array([ci(col(L, "overdue", loss=q) * 100) for q in Q])
ax[0].errorbar(x, *g.T, color="#0072B2", marker="o", ms=4, lw=1.3, capsize=2); ax[0].set(xlabel="Messages lost (%)", ylabel="UAVs that would switch (%)", title="(a) Distance from equilibrium", ylim=(0, None))
ax[1].errorbar(x, *o.T, color="#0072B2", marker="o", ms=4, lw=1.3, capsize=2); m = ci(col(A, "overdue", policy="greedy", R=400) * 100)[0]
ax[1].axhline(m, color="#D55E00", lw=1.2, ls="--"); ax[1].text(100, m - .25, "Greedy, no loss", color="#D55E00", ha="right", va="top", fontsize=8)
ax[1].set(xlabel="Messages lost (%)", ylabel="Time overdue (%)", title="(b) Missed revisit deadlines"); save(f, "message_loss")
# delivery and battery against the number of flights
rows = []
for n in (5, 10, 20, 40, 80):
    for p, lab in (("spa", "SPA"), ("greedy", "Greedy"), ("matching", "Stable matching"), ("legacy", "SPA without limits")):
        c = lambda k: col(C, k, policy=p, N=n)
        rows.append(" & ".join([str(n) if p == "spa" else "", lab, cell(c("participation"), 1, 100), cell(c("delay"), 2), cell(c("slack_used"), 1, 100), cell(c("violations"), 1, 100) if p == "legacy" else "%g" % (100 * c("violations").mean()), cell(c("margin_mean"), 1), cell(c("overdue"), 1, 100)]))
    if n < 80: rows.append("\\addlinespace[2pt]")
write("density", tab("rlrrrrrr", ["", "", "Detours", "Added delay", "Slack used", "Limits broken", "Battery margin", "Overdue\\\\\n$N$ & Policy & (\\%) & (s) & (\\%) & (\\%) & (Wh) & (\\%)"], rows))
