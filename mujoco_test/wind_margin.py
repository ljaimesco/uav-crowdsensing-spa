"""Extra battery margin for detours in wind: SPA plans with a reserve of 20 Wh plus a margin, the flights are judged against 20 Wh.
    python mujoco_test/wind_margin.py      -> results/wind_margin.json   (needs gcc, a few minutes)"""
import json, math, random, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
from flight_test import *
ci = lambda v: (v.mean(), stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))
MARGINS = (0., .5, 1., 2., 3., 5.)
def plan_margin(d, m, x):
    rng = random.Random(10_000 + m); h = [[-float(a)] for a in d["init_age"]]; rec = []; Q = replace(PR, reserve=PR.reserve + x)
    for e, l in enumerate(d["legs"]):
        g = Game(Epoch(e * S.epoch_len, l["orig"], l["dest"], l["energy"], l["slack"], d["psi"], d["tau"], h), R, Q)
        new = [(e, i, k, float(g.arr[i, k])) for i, k in enumerate(P.spa(g, rng).assign) if k != OPT_OUT]; rec += new
        for _, _, k, t in new: bisect.insort(h[k], t)
    return rec
def mission_margin(m):
    d = enough_battery(generate(S, 10_000 + m)); w = np.random.default_rng(90_000 + m).uniform(0, 2 * math.pi)
    W = [5 * math.cos(w), 5 * math.sin(w), 1.5]; plans = {x: plan_margin(d, m, x) for x in MARGINS}
    todo = sorted({r[:3] for p in plans.values() for r in p}); F = []
    for e, i, k in todo:
        l = d["legs"][e]
        for det in (0, 1): F.append([*l["orig"][i], *d["psi"][k], *l["dest"][i], det, PR.dwell, *W, 1 + m * 1000 + e * S.N + i])
    r = fly(F); assert r[:, 5].all(); wh = {q: (r[2 * j, 2], r[2 * j + 1, 2]) for j, q in enumerate(todo)}; out = []
    for x, p in plans.items():
        left = np.array([[d["legs"][e]["energy"][i] - v - PR.reserve for v in wh[e, i, k]] for e, i, k, _ in p])
        out.append(dict(margin=x, detours=len(p), below=int((left[:, 1] < 0).sum()), because=int(((left[:, 1] < 0) & (left[:, 0] >= 0)).sum()),
                        worst=float(left[:, 1].min()), overdue=100 * overdue(d, [(k, t) for _, _, k, t in p])))
    return out
if __name__ == "__main__":
    build()
    with Pool(2) as pool: A = pool.map(mission_margin, range(NM), chunksize=1)
    res = [dict(margin=x, detours=sum(a[j]["detours"] for a in A), below=sum(a[j]["below"] for a in A), because_of_detour=sum(a[j]["because"] for a in A),
                worst_wh=min(a[j]["worst"] for a in A), overdue=float(np.mean([a[j]["overdue"] for a in A])),
                overdue_change=[float(v) for v in ci(np.array([a[j]["overdue"] - a[0]["overdue"] for a in A]))]) for j, x in enumerate(MARGINS)]
    json.dump(res, open(f"{ROOT}/results/wind_margin.json", "w"), indent=1); print(json.dumps(res, indent=1))
