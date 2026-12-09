"""training/summarize.py - training curve from data/<run>/episodes.csv: goals for/against per opponent, per window of steps.

    python training/summarize.py ppo_full_bc_s0 --window 500000
"""
import common  # noqa: F401
import argparse, csv, os
from collections import defaultdict

p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--window", type=int, default=500_000)
a = p.parse_args()
rows = list(csv.DictReader(open(os.path.join(common.REPO, "data", a.run, "episodes.csv"))))
agg = defaultdict(lambda: [0, 0, 0, 0, 0])
for r in rows:
    opp = "self-play" if r["opponent"].startswith("pool.") else r["opponent"].split(".")[-1]
    k = (int(r["timesteps"]) // a.window, opp); gf, ga = int(r["goals_for"]), int(r["goals_against"])
    v = agg[k]; v[0] += 1; v[1] += gf; v[2] += ga; v[3] += gf > ga; v[4] += gf < ga
opps = sorted({k[1] for k in agg})
print("steps(M)  " + "  ".join(f"{o:>24s}" for o in opps)); print("          " + "  ".join(f"{'n  GF/g  GA/g  win  loss':>24s}" for _ in opps))
for w in sorted({k[0] for k in agg}):
    cells = []
    for o in opps:
        v = agg.get((w, o))
        cells.append(f"{'-':>24s}" if not v else f"{v[0]:3d} {v[1]/v[0]:5.2f} {v[2]/v[0]:5.2f} {v[3]/v[0]:4.0%} {v[4]/v[0]:4.0%}".rjust(24))
    print(f"{(w + 1) * a.window / 1e6:7.1f}   " + "  ".join(cells))
