"""Checks added after internal review: payment timing, announcement delay, cuts on/off, out-of-sample budgets.
python extra_checks.py -> results/rev_extra.json"""
import bisect, collections, json, math, random
from multiprocessing import Pool
import numpy as np
from scipy import stats
from spa_uav import Epoch, Game, Params, Scenario, OPT_OUT, generate
from spa_uav import policies as P
from spa_uav.revision import enough_battery, matching, run
S = Scenario(); PR = Params(); H = S.horizon
data = lambda m: enough_battery(generate(S, 10_000 + m))
ci = lambda x: (float(np.mean(x)), float(stats.t.ppf(.975, len(x) - 1) * np.std(x, ddof=1) / math.sqrt(len(x))))

def delayed_spa(g, rng, d, cap=50):
    """An announcement reaches the other UAVs only after d further decisions. No loss, no cuts.
    Undelivered announcements arrive when nobody has anything left to decide only if d is finite;
    here the round closes at that point, so the last d announcements may never be used."""
    N = g.N; true = [OPT_OUT] * N; view = [[OPT_OUT] * N for _ in range(N)]
    pend = set(range(N)); q = collections.deque(); step = 0
    while pend and step < cap * N:
        while q and q[0][0] <= step:
            _, i, y = q.popleft()
            for j in range(N):
                if j != i: view[j][i] = y; pend.add(j)
        i = rng.choice(sorted(pend)); pend.discard(i); step += 1
        y = g.best_response(i, view[i])[0]
        if y != true[i]: true[i] = view[i][i] = y; q.append((step + d, i, y))
    return P.final_check(g, true)

def mission(m, alloc, R=400):
    d = data(m); rng = random.Random(10_000 + m); h = [[-float(a)] for a in d["init_age"]]
    rec = []; gain = 0; legs = 0; wd = 0
    for e, l in enumerate(d["legs"]):
        g = Game(Epoch(e * S.epoch_len, l["orig"], l["dest"], l["energy"], l["slack"], d["psi"], d["tau"], h), R, PR)
        a = alloc(g, rng); legs += g.N; wd += getattr(g, 'withdrawn', 0)
        gain += sum(g.best_response(i, a)[0] != a[i] for i in range(g.N))
        new = [(k, float(g.arr[i, k]), g.delta(i, k, a), e, float(g.R[k])) for i, k in enumerate(a) if k != OPT_OUT]
        rec += new
        for k, t, *_ in new: bisect.insort(h[k], t)
    v = 0.
    for k in range(S.M):
        p = [t for t in h[k] if t <= H] + [H]
        v += sum(max(0., y - max(x + float(d["deadline"][k]), 0.)) for x, y in zip(p[:-1], p[1:]))
    late = sum(t > (e + 1) * S.epoch_len for _, t, _, e, _ in rec); after = sum(t > H for _, t, *_ in rec)
    quoted = realized = 0.; changed = 0
    for k, t, dq, e, r in rec:
        j = bisect.bisect_left(h[k], t); dr = 1 - math.exp(-(t - h[k][j - 1]) / d["tau"][k]) if j else 1.
        quoted += r * dq; realized += r * dr; changed += dr < dq - 1e-9
    n = len(rec)
    return dict(overdue=v / (S.M * H), gain=gain / legs, withdrawn=wd / legs, n=n, late=late, after=after, changed=changed, over=quoted / realized - 1)

def job(m):
    o = {"cuts": mission(m, lambda g, r: P.spa(g, r).assign), "nocuts": mission(m, lambda g, r: delayed_spa(g, r, 0))}
    for q in (2, 5, 10, 20, 50): o[f"delay{q}"] = mission(m, lambda g, r, q=q: delayed_spa(g, r, q))
    return o
def pay(a): m, p, R = a; x = run(S, data(m), p, R, seed=10_000 + m); return x["payout"], x["overdue"], x["entropy"], x["utility"]

if __name__ == "__main__":
    out = {}
    with Pool(2) as pool:
        J = pool.map(job, range(100))
        out["timing"] = {k: int(sum(x["cuts"][k] for x in J)) for k in ("n", "late", "after", "changed")}
        out["timing"]["quoted_over_realized"] = ci([x["cuts"]["over"] for x in J])
        out["delay"] = {k: dict(overdue=ci([100 * x[k]["overdue"] for x in J]), gain=ci([100 * x[k]["gain"] for x in J]), withdrawn=ci([100 * x[k]["withdrawn"] for x in J])) for k in J[0]}
        tr, te = range(50), range(50, 100); out["oos"] = {}
        for R0 in (200, 400, 600):
            B = np.mean([x[0] for x in pool.map(pay, [(m, "spa", R0) for m in tr])]); ref = np.array(pool.map(pay, [(m, "spa", R0) for m in te]))
            for p in ("greedy", "matching"):
                lo, hi = .8 * R0, 1.5 * R0
                for _ in range(14):
                    R = (lo + hi) / 2; b = np.mean([x[0] for x in pool.map(pay, [(m, p, R) for m in tr])])
                    lo, hi = (R, hi) if b < B else (lo, R)
                x = np.array(pool.map(pay, [(m, p, R) for m in te])); d = ref[:, 1] - x[:, 1]
                out["oos"][f"{p}{R0}"] = dict(R=R, payout_ratio=float(x[:, 0].mean() / ref[:, 0].mean()), overdue_rel=float(100 * d.mean() / x[:, 1].mean()), diff_pp=ci(100 * d), entropy_rel=float(100 * (ref[:, 2].mean() / x[:, 2].mean() - 1)), p=float(stats.wilcoxon(d).pvalue))
    json.dump(out, open("results/rev_extra.json", "w"), indent=1); print(json.dumps(out, indent=1))
