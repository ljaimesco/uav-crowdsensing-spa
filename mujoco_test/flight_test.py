"""Flies the planned routes of 20 missions in MuJoCo and compares them with the numerical model.
    pip install mujoco;  python mujoco_test/flight_test.py      -> results/mujoco.json
Every flight is flown twice in the same wind: normal route, and route with its detour."""
import bisect, glob, json, math, os, random, subprocess, sys
from multiprocessing import Pool
import mujoco, numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
from spa_uav import OPT_OUT, Epoch, Game, Params, Scenario, generate
from spa_uav import policies as P
from spa_uav.revision import enough_battery, matching
S = Scenario(); PR = Params(); H = S.horizon; CDA = .0547; DT = .005; NM = 20; R = 400
MJ = os.path.dirname(mujoco.__file__); BIN = os.path.join(os.environ.get("TMPDIR", "/tmp"), "spa_fly")
def build():
    subprocess.check_call(["gcc", "-O3", f"-I{MJ}/include", f"{HERE}/fly.c", "-o", BIN, glob.glob(f"{MJ}/libmujoco.so*")[0], "-lm", f"-Wl,-rpath,{MJ}"])
def fly(F, dt=DT):
    r = subprocess.run([BIN, f"{HERE}/quad.xml", str(dt), str(CDA)], input=np.asarray(F, float).tobytes(), stdout=subprocess.PIPE, check=True)
    return np.frombuffer(r.stdout).reshape(-1, 6)
def plan(m, policy):
    d = enough_battery(generate(S, 10_000 + m)); rng = random.Random(10_000 + m); h = [[-float(a)] for a in d["init_age"]]; rec = []
    for e, l in enumerate(d["legs"]):
        g = Game(Epoch(e * S.epoch_len, l["orig"], l["dest"], l["energy"], l["slack"], d["psi"], d["tau"], h), R, PR)
        a = dict(spa=lambda: P.spa(g, rng).assign, greedy=lambda: P.greedy(g, rng), matching=lambda: matching(g, rng))[policy]()
        new = [dict(e=e, i=i, k=k, arr=float(g.arr[i, k]), delay=float(g.delay[i, k]), wh=float(g.cost[i, k] / PR.kappa), pay=float(g.R[k] * g.delta(i, k, a))) for i, k in enumerate(a) if k != OPT_OUT]
        rec += new
        for x in new: bisect.insort(h[x["k"]], x["arr"])
    return d, rec
def overdue(d, samples):
    v = 0.
    for k in range(S.M):
        p = sorted([-float(d["init_age"][k])] + [t for q, t in samples if q == k and t <= H]) + [H]
        v += sum(max(0., y - max(x + float(d["deadline"][k]), 0.)) for x, y in zip(p[:-1], p[1:]))
    return v / (S.M * H)
def mission(a):
    m, wind = a; out = {}; w = np.random.default_rng(90_000 + m).uniform(0, 2 * math.pi); W = [5 * math.cos(w), 5 * math.sin(w), 1.5] if wind else [0, 0, 0]
    for p in ("spa", "greedy", "matching"):
        d, rec = plan(m, p); F = []
        for x in rec:
            l = d["legs"][x["e"]]; o, q, t = l["orig"][x["i"]], d["psi"][x["k"]], l["dest"][x["i"]]
            for det in (0, 1): F.append([*o, *q, *t, det, PR.dwell, *W, 1 + m * 1000 + x["e"] * S.N + x["i"]])
        r = fly(F); n, f = r[0::2], r[1::2]; assert r[:, 5].all()
        t0 = np.array([x["e"] * S.epoch_len for x in rec]); g = lambda k: np.array([x[k] for x in rec])
        slack = np.array([d["legs"][x["e"]]["slack"][x["i"]] for x in rec]); bat = np.array([d["legs"][x["e"]]["energy"][x["i"]] for x in rec])
        delay, wh = f[:, 1] - n[:, 1], f[:, 2] - n[:, 2]; arr = t0 + f[:, 0]
        # order of samples at each PsI, planned against flown
        flips = pairs = 0
        for k in range(S.M):
            j = [i for i, x in enumerate(rec) if x["k"] == k]; s1 = sorted(j, key=lambda i: rec[i]["arr"]); pos = {i: c for c, i in enumerate(sorted(j, key=lambda i: arr[i]))}
            flips += sum(pos[a] > pos[b] for a, b in zip(s1, s1[1:])); pairs += max(len(j) - 1, 0)
        out[p] = dict(n=len(rec), arr_err=(arr - g("arr")).tolist(), delay_err=(delay - g("delay")).tolist(), delay=delay.tolist(), wh=wh.tolist(), wh_err=(wh - g("wh")).tolist(),
                      late=(delay - slack).tolist(), reserve=(bat - f[:, 2] - PR.reserve).tolist(), reserve_normal=(bat - n[:, 2] - PR.reserve).tolist(), util=(g("pay") - PR.kappa * wh).tolist(), dev=f[:, 3].tolist(), cruise=float(f[f[:, 4] > 0, 4].mean()),
                      flips=flips, pairs=pairs, planned=overdue(d, [(x["k"], x["arr"]) for x in rec]), flown=overdue(d, list(zip(g("k"), arr))))
    return out
if __name__ == "__main__":
    build(); res = {}
    a = np.random.default_rng(0).uniform(0, 2000, (60, 6)); F = [[*x, 1, 2, 0, 0, 0, i + 1] for i, x in enumerate(a)]; y, z = fly(F), fly(F, DT / 2)
    res["step_halving_max_rel"] = float(np.abs(y[:, 1:3] / z[:, 1:3] - 1).max()); print(res)
    for wind in (0, 1):
        with Pool(2) as q: X = q.map(mission, [(m, wind) for m in range(NM)], chunksize=1)
        o = res["wind" if wind else "calm"] = {}
        for p in ("spa", "greedy", "matching"):
            c = lambda k: np.concatenate([x[p][k] for x in X]); s = lambda k: sum(x[p][k] for x in X)
            pc = lambda v: [float(v.mean()), float(np.percentile(np.abs(v), 95)), float(np.abs(v).max())]
            late, rs, u = c("late"), c("reserve"), c("util")
            o[p] = dict(detours=s("n"), arrival_error=pc(c("arr_err")), delay_flown=float(c("delay").mean()), delay_error=pc(c("delay_err")), energy_flown=float(c("wh").mean()), energy_error=pc(c("wh_err")),
                        slack_broken=int((late > 0).sum()), slack_worst=float(late.max()), reserve_broken=int((rs < 0).sum()), reserve_worst=float(rs.min()), reserve_broken_without_detour=int((c("reserve_normal") < 0).sum()), losing=int((u < 0).sum()), loss_worst=float(u.min()),
                        utility=float(u.mean()), cross_track=float(c("dev").max()), cruise_W=float(np.mean([x[p]["cruise"] for x in X])), order_flips=s("flips"), pairs=s("pairs"),
                        overdue_planned=100 * float(np.mean([x[p]["planned"] for x in X])), overdue_flown=100 * float(np.mean([x[p]["flown"] for x in X])))
        for p in ("greedy", "matching"):
            v = 100 * np.array([x["spa"]["flown"] - x[p]["flown"] for x in X]); b = 100 * np.mean([x[p]["flown"] for x in X])
            o["spa_vs_" + p] = dict(diff_pp=float(v.mean()), ci=float(stats.t.ppf(.975, NM - 1) * v.std(ddof=1) / math.sqrt(NM)), rel=float(100 * v.mean() / b), p=float(stats.wilcoxon(v).pvalue), wins=int((v < 0).sum()))
    json.dump(res, open(f"{ROOT}/results/mujoco.json", "w"), indent=1); print(json.dumps(res, indent=1))
