"""Decision turns and announced switches of SPA per epoch for the fleets of Table 12 (M = 2N, R = 400).
python message_count.py -> results/messages.json"""
import bisect, json, random
from revision_experiments import *
from spa_uav import OPT_OUT, Epoch, Game, Params, policies as P
def j(a):
    N, m = a; s = replace(S, N=N, M=2 * N, map_m=2000. * math.sqrt(N / 10)); d = enough_battery(scaled_scenario(s, 40_000 + m))
    rng = random.Random(40_000 + m); h = [[-float(x)] for x in d["init_age"]]; o = []
    for e, l in enumerate(d["legs"]):
        g = Game(Epoch(e * s.epoch_len, l["orig"], l["dest"], l["energy"], l["slack"], d["psi"], d["tau"], h), 400., Params())
        r = P.spa(g, rng); o.append((r.switches, r.checks))
        for i, k in enumerate(r.assign):
            if k != OPT_OUT: bisect.insort(h[k], float(g.arr[i, k]))
    return N, o
if __name__ == "__main__":
    with Pool(2) as p: A = p.map(j, [(N, m) for N in (10, 25, 50, 100, 200) for m in range(NM)], chunksize=1)
    out = []
    for N in (10, 25, 50, 100, 200):
        x = np.array([v for n, o in A if n == N for v in o]); out.append(dict(N=N, epochs=len(x), switches=float(x[:, 0].mean()), turns=float(x[:, 1].mean()), turns_per_flight=float(x[:, 1].mean() / N), turns_max=int(x[:, 1].max())))
    json.dump(out, open("results/messages.json", "w"), indent=1); print(json.dumps(out, indent=1))
