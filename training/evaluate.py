"""training/evaluate.py - evaluation series under the tournament's time budget (sides alternate every game).

    python training/evaluate.py teams.noob_master --games 20 --series 5 --out data/eval/noob_master.json
    python training/evaluate.py pool.ppo_full_bc_s0_3 --opponents baselines.scripted,baselines.learned

Each (opponent, series) is `--games` matches with its own seed; reporting several series gives a spread, not one number.
"""
import common  # noqa: F401
import argparse, json, os
from multiprocessing import Pool
from grid2v2.match import series

BASELINES = "baselines.random,baselines.scripted,baselines.scripted_box,baselines.learned"


def _one(job):
    team, opp, games, seed = job
    r = series(team, opp, games=games, seed=seed)
    return {"team": team, "opponent": opp, "seed": seed, "games": games, "W": int(r["W"]), "D": int(r["D"]), "L": int(r["L"]),
            "GF": int(r["GF"]), "GA": int(r["GA"]), "strikes": r["strikes"]["red"], "forfeits": len(r["forfeits"])}


def evaluate(team, opponents, games=20, n_series=1, seed=1000, procs=2):
    jobs = [(team, o, games, seed + 1000 * s) for o in opponents for s in range(n_series)]
    with Pool(procs) as pool:
        return pool.map(_one, jobs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("team"); p.add_argument("--opponents", default=BASELINES); p.add_argument("--games", type=int, default=20)
    p.add_argument("--series", type=int, default=1); p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--procs", type=int, default=2); p.add_argument("--out", default=None)
    a = p.parse_args()
    res = evaluate(a.team, a.opponents.split(","), a.games, a.series, a.seed, a.procs)
    for o in a.opponents.split(","):
        rs = [r for r in res if r["opponent"] == o]
        print(f"{a.team} vs {o}: " + "  ".join(f"W{r['W']} D{r['D']} L{r['L']} ({r['GF']}-{r['GA']})" for r in rs)
              + (f"  strikes {sum(r['strikes'] for r in rs)}" if any(r["strikes"] for r in rs) else ""), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
