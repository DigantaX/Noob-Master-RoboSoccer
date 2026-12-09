"""training/round_robin.py - our variants against each other (20 games per pair, sides alternate) -> data/eval/round_robin.json"""
import common  # noqa: F401
import json, os
from multiprocessing import Pool
from grid2v2.match import series

TEAMS = {"noob_master (league)": "teams.noob_master", "bc+ppo s0": "pool.ppo_full_bc_s0_final", "bc+ppo s1": "pool.ppo_full_bc_s1_final",
         "bc+ppo s2": "pool.ppo_full_bc_s2_final", "bc only": "pool.bc_full", "ppo scratch": "pool.ppo_full_scratch_s0_final"}


def _one(pair):
    a, b = pair; r = series(TEAMS[a], TEAMS[b], games=20, seed=4242)
    return {"team": a, "opponent": b, "W": int(r["W"]), "D": int(r["D"]), "L": int(r["L"]), "GF": int(r["GF"]), "GA": int(r["GA"])}


if __name__ == "__main__":
    names = list(TEAMS); pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    with Pool(2) as p: res = p.map(_one, pairs)
    pts = {n: 0.0 for n in names}
    for r in res:
        pts[r["team"]] += r["W"] + 0.5 * r["D"]; pts[r["opponent"]] += r["L"] + 0.5 * r["D"]
        print(f"{r['team']:22s} vs {r['opponent']:14s} W{r['W']} D{r['D']} L{r['L']} ({r['GF']}-{r['GA']})")
    print({k: v for k, v in sorted(pts.items(), key=lambda kv: -kv[1])})
    json.dump({"pairs": res, "points": pts}, open(os.path.join(common.REPO, "data", "eval", "round_robin.json"), "w"), indent=1)
