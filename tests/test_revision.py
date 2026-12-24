import os, random, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from spa_uav import Epoch, Game, OPT_OUT, Params, Scenario, exact, generate, run_mission, spa
from spa_uav import policies as P
from spa_uav.revision import central, lossy_spa, matching, random_policy, run
from dataclasses import replace
S = Scenario(epochs=6)
def games(n, N=5, M=3, kappa=180.):
    for s in range(n):
        r = np.random.default_rng(s)
        yield Game(Epoch(0., r.uniform(0, 500, (N, 2)), r.uniform(0, 500, (N, 2)), np.full(N, 1e3), np.full(N, 1e3),
                         r.uniform(0, 500, (M, 2)), np.full(M, 60.), [[] for _ in range(M)]), 400., replace(Params(), kappa=kappa))
def test_runner_matches_original():
    for s in range(3):
        d = generate(S, s)
        for p in ("spa", "greedy", "nearest", "legacy"):
            a, b = run(S, d, p, 400, seed=s), run_mission(S, d, p, 400, seed=s)
            for x, y in (("entropy", "entropy"), ("payout", "payout"), ("overdue", "deadline_violation"), ("utility", "uav_utility")):
                assert abs(a[x] - b[y]) < 1e-9
def test_only_ratio_R_over_kappa_matters():
    d = generate(S, 1)
    a = run(S, d, "spa", 400, seed=1); b = run(S, d, "spa", 200, replace(Params(), kappa=90.), seed=1)
    assert abs(a["entropy"] - b["entropy"]) < 1e-12 and abs(a["payout"] - 2 * b["payout"]) < 1e-6
def test_baselines_are_voluntary():
    for s, g in enumerate(games(60)):
        r = random.Random(s)
        for f in (random_policy, matching, P.greedy):
            a = f(g, r); assert all(g.utility(i, k, a) >= 0 for i, k in enumerate(a))
def test_final_check_needs_one_round():
    """Proposition: after one simultaneous withdrawal nobody loses, and nobody who stays earns less."""
    for s, g in enumerate(games(300, 8, 2)):
        r = random.Random(s); a = [r.choice(o) for o in g.options]; u = [g.utility(i, k, a) for i, k in enumerate(a)]
        b = P.final_check(g, list(a))
        for i, k in enumerate(b):
            if k != OPT_OUT: assert g.utility(i, k, b) >= max(u[i], 0) - 1e-12
def test_spa_never_needs_the_check():
    for s, g in enumerate(games(200)):
        a = spa(g, random.Random(s)).assign; P.final_check(g, a); assert g.withdrawn == 0
def test_central_is_the_exact_optimum():
    for N, M in ((5, 3), (6, 2)):
        for g in games(80, N, M):
            assert abs(g.welfare(central(g)) - exact(g)["w_opt"]) < 1e-5
def test_matching_quota():
    for g in games(30):
        a = matching(g); assert max([a.count(k) for k in range(g.M)]) <= 2
def test_lossless_messages_give_equilibrium():
    for s, g in enumerate(games(40)):
        a, ok = lossy_spa(g, random.Random(s), 0.)
        if ok: assert g.is_nash(a)
if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok ", n)
