"""The game with no PNE (results/cycle_certificate.json), before and after the reward cut, over 1000 random update orders."""
import collections, json, random
import numpy as np
from experiments import free_game, participation
from spa_uav import exact, spa
c = json.load(open("results/cycle_certificate.json")); r = c["regime"]; mk = lambda: free_game(c["seed"], r["N"], r["M"], r["R"], r["tau"])[0]
R, sw, part, br, same = collections.Counter(), [], collections.Counter(), collections.Counter(), collections.Counter()
for q in range(1000):
    g = mk(); x = spa(g, random.Random(q)); assert g.is_nash(x.assign)
    R[round(float(g.R[0]), 2)] += 1; sw.append(x.switches); part[participation(x.assign)] += 1; br[x.breaks] += 1; same[tuple(x.assign)] += 1
print("PNE at", r["R"], ":", len(exact(mk())["nash"]), "| final reward", dict(R), "| PNE there:", len(exact(g)["nash"]))
print("cuts", dict(br), "switches mean %.1f max %d" % (np.mean(sw), max(sw)), "participation", dict(part), "assignments", dict(same))
