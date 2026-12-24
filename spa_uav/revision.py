"""Extra baselines, metrics and settings used in the journal revision.

The game (model.py) and SPA (policies.py) are those of the November code; every
policy now ends with policies.final_check. This module adds
  random      a uniformly random feasible choice, dropped if it loses money
  matching    UAV-proposing deferred acceptance (stable matching)
  central     exact per-epoch welfare optimum of a planner that ignores UAV incentives
  lossy SPA   best responses computed from views updated by unreliable messages,
              followed by a reliable final participation check
and a mission runner that also reports delivery delay and battery margin.
"""
from __future__ import annotations
import bisect, math, random
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from .model import OPT_OUT, Epoch, Game, Params
from .mission import Scenario
from . import policies as P


def random_policy(game, rng):
    return P.final_check(game, [rng.choice(o) for o in game.options])


def matching(game, rng=None):
    """UAVs rank PsIs by the utility they would earn alone (committed history
    only). A PsI ranks UAVs by freshness gain and holds at most q proposals,
    q = max(1, ceil(N / M))."""
    empty = [OPT_OUT] * game.N
    q = max(1, math.ceil(game.N / game.M))
    prefs = []
    for i in range(game.N):
        u = [(game.utility(i, k, empty), -k) for k in game.options[i] if k != OPT_OUT]
        prefs.append([-k for v, k in sorted(u, reverse=True) if v > 0])
    held = [[] for _ in range(game.M)]
    nxt, free = [0] * game.N, list(range(game.N))
    while free:
        i = free.pop()
        if nxt[i] >= len(prefs[i]):
            continue
        k = prefs[i][nxt[i]]; nxt[i] += 1
        bisect.insort(held[k], (game.delta(i, k, empty), -i))
        if len(held[k]) > q:
            free.append(-held[k].pop(0)[1])
    assign = list(empty)
    for k, h in enumerate(held):
        for _, mi in h:
            assign[-mi] = k
    return P.final_check(game, assign)


def central(game, rng=None):
    """Exact welfare optimum of one epoch, ignoring UAV incentives.

    The samples a PsI receives form a chain ordered by arrival, and the payment
    for a sample depends only on its predecessor. So the optimum is a maximum
    weight set of chains, one per PsI, in which each UAV appears at most once,
    solved here as a mixed-integer program (HiGHS)."""
    N, M = game.N, game.M
    col, val = [], []                       # variables (k, i, j): j follows i at k; i = -1 is the chain start
    for k in range(M):
        order = sorted((j for j in range(N) if game.feas[j, k]), key=lambda j: (game.arr[j, k], j))
        for n, j in enumerate(order):
            solo = [OPT_OUT] * N
            col.append((k, -1, j)); val.append(game.utility(j, k, solo))
            for i in order[:n]:
                solo[i] = k
                col.append((k, i, j)); val.append(game.utility(j, k, solo))
                solo[i] = OPT_OUT
    if not col:
        return [OPT_OUT] * N
    r, c, v, ub = [], [], [], []
    row = 0
    for j in range(N):                      # each UAV serves at most one PsI
        for n, (k, i, jj) in enumerate(col):
            if jj == j: r.append(row); c.append(n); v.append(1.)
        ub.append(1.); row += 1
    ids = {}
    for n, (k, i, j) in enumerate(col):     # leave a UAV only if it was reached; one start per PsI
        a = ids.setdefault((k, i), len(ids)); r.append(row + a); c.append(n); v.append(1.)
    for n, (k, i, j) in enumerate(col):
        if (k, j) in ids: r.append(row + ids[k, j]); c.append(n); v.append(-1.)
    ub += [1. if key[1] == -1 else 0. for key in ids]
    A = coo_matrix((v, (r, c)), shape=(row + len(ids), len(col))).tocsr()
    sol = milp(-np.array(val), constraints=LinearConstraint(A, -np.inf, ub), integrality=np.ones(len(col)), bounds=Bounds(0, 1),
               options=dict(mip_rel_gap=0.))
    assert sol.status == 0, sol.message
    assign = [OPT_OUT] * N
    for n in np.flatnonzero(sol.x > .5):
        assign[col[n][2]] = col[n][0]
    return assign


def lossy_spa(game, rng, loss, max_sweeps=50):
    """Each switch is announced to every other UAV; each announcement is lost
    independently with probability `loss`. A UAV reacts only to its own view.
    Returns (assignment, converged)."""
    N = game.N
    true = [OPT_OUT] * N
    view = [[OPT_OUT] * N for _ in range(N)]
    pending = set(range(N)); steps = 0
    while pending and steps < max_sweeps * N:
        steps += 1
        i = rng.choice(sorted(pending)); pending.discard(i)
        y = game.best_response(i, view[i])[0]
        if y == true[i]:
            continue
        true[i] = y; view[i][i] = y
        for j in range(N):
            if j != i and rng.random() >= loss:
                view[j][i] = y; pending.add(j)
    return P.final_check(game, true), not pending


def scaled_scenario(scn, seed):
    """Like mission.generate, but leg lengths keep the distribution of a 2 km
    map when the service area grows, so batteries stay meaningful."""
    rng = np.random.default_rng(seed); L = scn.map_m
    psi = rng.uniform(0, L, (scn.M, 2)); deadline = rng.choice(scn.deadlines, scn.M)
    init_age = rng.uniform(0, 1, scn.M) * deadline; legs = []
    for _ in range(scn.epochs):
        o = rng.uniform(0, L, (scn.N, 2)); d = np.empty_like(o)
        for i in range(scn.N):
            while True:
                x = o[i] + rng.uniform(0, 2000., 2) - rng.uniform(0, 2000., 2)
                if (x >= 0).all() and (x <= L).all():
                    d[i] = x; break
        legs.append(dict(orig=o, dest=d, energy=rng.uniform(*scn.energy_range, scn.N),
                         slack=rng.uniform(*scn.slack_range, scn.N)))
    return dict(psi=psi, deadline=deadline, tau=scn.tau_ratio * deadline, init_age=init_age, legs=legs)


def enough_battery(data, params=Params()):
    """A delivery UAV never departs unless its normal route leaves the reserve.
    Raises the few batteries (0.55% of flights) that were drawn too low."""
    for leg in data["legs"]:
        need = params.p_cruise * (np.linalg.norm(leg["orig"] - leg["dest"], axis=1) / params.speed + params.stop) / 3600. + params.reserve
        leg["energy"] = np.maximum(leg["energy"], need + 1e-9)
    return data


def run(scn, data, policy, R, params=Params(), seed=0, loss=0.0):
    rng = random.Random(seed)
    hist = [[-float(a)] for a in data["init_age"]]; H = scn.horizon
    pay = cost = 0.0; ns = viol = legs = breaks = cyc = wd = 0
    delay, used, margin, regret, gainers, conv = [], [], [], [], 0, 0
    for e, leg in enumerate(data["legs"]):
        g = Game(Epoch(t0=e * scn.epoch_len, orig=leg["orig"], dest=leg["dest"], energy=leg["energy"],
                       slack=leg["slack"], psi=data["psi"], tau=data["tau"], history=hist),
                 R, params, enforce=(policy != "legacy"))
        if policy in ("spa", "legacy"):
            r = P.spa(g, rng); a = r.assign; breaks += r.breaks; cyc += r.cycled; assert r.converged
        elif policy == "lossy":
            a, ok = lossy_spa(g, rng, loss); conv += ok
            for i in range(g.N):
                _, ub, uc = g.best_response(i, a); regret.append(ub - uc); gainers += ub > uc + 1e-9
        else:
            a = {"greedy": P.greedy, "nearest": P.nearest, "random": random_policy,
                 "matching": matching, "central": central}[policy](g, rng)
        wd += getattr(g, 'withdrawn', 0); assert all(g.utility(i, k, a) >= 0 for i, k in enumerate(a))
        legs += g.N; com = []
        lw = params.p_cruise * (np.linalg.norm(leg["orig"] - leg["dest"], axis=1) / params.speed + params.stop) / 3600.
        for i, k in enumerate(a):
            if k == OPT_OUT: continue
            pay += g.R[k] * g.delta(i, k, a); cost += g.cost[i, k]; ns += 1
            viol += not g.truly_feasible[i, k]
            delay.append(g.delay[i, k]); used.append(g.delay[i, k] / leg["slack"][i])
            margin.append(leg["energy"][i] - lw[i] - g.cost[i, k] / params.kappa - params.reserve)
            com.append((k, float(g.arr[i, k])))
        for k, t in com: bisect.insort(hist[k], t)
    vt, gap, ent, never, cnt = 0., [], [], 0, []
    for k in range(scn.M):
        T = float(data["deadline"][k]); s = [t for t in hist[k] if t <= H]; ins = [t for t in s if t >= 0]
        never += not ins; cnt.append(len(ins)); p = s + [H]; gs = []
        for x, y in zip(p[:-1], p[1:]):
            gs.append(y - x); vt += max(0., y - max(x + T, 0.))
        gap.append(max(gs)); iv = np.diff([0.] + ins + [H]); iv = iv[iv > 0] / H
        ent.append(float(-(iv * np.log(iv)).sum() / math.log(len(ins) + 1)) if ins else 0.)
    out = dict(policy=policy, R=R, N=scn.N, M=scn.M, loss=loss, entropy=float(np.mean(ent)), overdue=vt / (scn.M * H),
               gap=float(np.mean(gap)), never=never / scn.M, payout=pay, utility=(pay - cost) / legs,
               participation=ns / legs, withdrawn=wd / legs, violations=viol / max(ns, 1), delay=float(np.mean(delay)) if delay else 0.,
               slack_used=float(np.mean(used)) if used else 0., margin_min=float(np.min(margin)) if margin else float("nan"),
               margin_mean=float(np.mean(margin)) if margin else float("nan"), energy=cost / params.kappa / max(ns, 1),
               breaks=breaks, cycles=cyc, samples=ns, visits_cv=float(np.std(cnt) / np.mean(cnt)) if ns else 0.)
    if policy == "lossy":
        out.update(regret=float(np.mean(regret)), gainers=gainers / legs, settled=conv / scn.epochs)
    return out
