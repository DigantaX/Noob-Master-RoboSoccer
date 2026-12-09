"""training/tables.py - data/eval/*.json -> data/eval/summary.md (the tables quoted in the README)."""
import common  # noqa: F401
import json, os
import numpy as np

E = os.path.join(common.REPO, "data", "eval")
ROWS = [("noob_master (final: BC -> PPO -> league)", "noob_master"), ("BC -> PPO, seed 0", "ppo_full_bc_s0"), ("BC -> PPO, seed 1", "ppo_full_bc_s1"),
        ("BC -> PPO, seed 2", "ppo_full_bc_s2"), ("BC only (cloned scripted)", "bc_only"), ("PPO from scratch", "ppo_full_scratch_s0")]
OPPS = ["random", "scripted", "scripted_box", "learned"]
out = ["| team | series x games | " + " | ".join(f"vs {o}: W-D-L, goal diff/game (mean ± sd over series)" for o in OPPS) + " |", "|---|---|" + "---|" * len(OPPS)]
for label, f in ROWS:
    p = os.path.join(E, f + ".json")
    if not os.path.exists(p): continue
    res = json.load(open(p)); cells = []; n = 0
    for o in OPPS:
        rs = [r for r in res if r["opponent"].endswith("." + o)]; n = len(rs)
        gd = [(r["GF"] - r["GA"]) / r["games"] for r in rs]
        cells.append(f"{sum(r['W'] for r in rs)}-{sum(r['D'] for r in rs)}-{sum(r['L'] for r in rs)}, {np.mean(gd):+.2f} ± {np.std(gd):.2f}")
    out.append(f"| {label} | {n} x {rs[0]['games']} | " + " | ".join(cells) + " |")
rr = os.path.join(E, "round_robin.json")
if os.path.exists(rr):
    d = json.load(open(rr)); out += ["", "Round robin among our variants (20 games per pair; points = wins + draws/2, out of 100):", "", "| team | points |", "|---|---|"]
    out += [f"| {k} | {v:g} |" for k, v in sorted(d["points"].items(), key=lambda kv: -kv[1])]
    out += ["", "| pair | W-D-L | goals |", "|---|---|---|"] + [f"| {r['team']} vs {r['opponent']} | {r['W']}-{r['D']}-{r['L']} | {r['GF']}-{r['GA']} |" for r in d["pairs"]]
open(os.path.join(E, "summary.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
