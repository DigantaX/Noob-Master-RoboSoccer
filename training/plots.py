"""training/plots.py - the figures and the tables behind them (data/figures/).

    python training/plots.py --runs ppo_full_bc_s0,ppo_full_bc_s1,ppo_full_bc_s2 --scratch ppo_full_scratch_s0
"""
import common  # noqa: F401
import argparse, csv, json, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OPPS = ["random", "scripted", "scripted_box", "learned", "self-play"]
COL = {"random": "#7f7f7f", "scripted": "#1f77b4", "scripted_box": "#ff7f0e", "learned": "#2ca02c", "self-play": "#9467bd"}


def curve(run, window):
    """{opponent: {window index: mean goal difference per game}} from the training episodes (sampled actions)."""
    agg = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(common.REPO, "data", run, "episodes.csv"))):
        opp = "self-play" if r["opponent"].startswith("pool.") else r["opponent"].split(".")[-1]
        agg[(opp, int(r["timesteps"]) // window)].append(int(r["goals_for"]) - int(r["goals_against"]))
    out = defaultdict(dict); last = max(w for _, w in agg)          # the last window is only partly filled: drop it
    for (o, w), v in agg.items():
        if w < last: out[o][w] = float(np.mean(v))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--runs", required=True); p.add_argument("--scratch", default=None)
    p.add_argument("--window", type=int, default=250_000)
    a = p.parse_args(); runs = a.runs.split(","); fig_dir = os.path.join(common.REPO, "data", "figures"); os.makedirs(fig_dir, exist_ok=True)

    # Figure 1: training curves, mean and min-max band over seeds; the from-scratch run dashed
    curves = [curve(r, a.window) for r in runs]
    fig, ax = plt.subplots(figsize=(7, 4)); table = [["opponent", "timesteps", "mean_goal_diff", "min", "max", "n_seeds"]]
    for o in OPPS:
        ws = sorted(set.intersection(*[set(c[o]) for c in curves]))
        if not ws: continue
        y = np.array([[c[o][w] for w in ws] for c in curves]); x = (np.array(ws) + 1) * a.window / 1e6
        ax.plot(x, y.mean(0), color=COL[o], label=o); ax.fill_between(x, y.min(0), y.max(0), color=COL[o], alpha=0.2)
        table += [[o, int((w + 1) * a.window), round(float(m), 3), round(float(lo), 3), round(float(hi), 3), len(runs)] for w, m, lo, hi in zip(ws, y.mean(0), y.min(0), y.max(0))]
    if a.scratch:
        c = curve(a.scratch, a.window)
        for o in OPPS:
            if o in c and o != "self-play":
                ws = sorted(c[o]); ax.plot((np.array(ws) + 1) * a.window / 1e6, [c[o][w] for w in ws], color=COL[o], ls="--", lw=1)
                table += [[o + " (no warm start)", int((w + 1) * a.window), round(c[o][w], 3), "", "", 1] for w in ws]
    ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("agent time steps (millions)"); ax.set_ylabel("goal difference per game\n(training episodes, sampled actions)", fontsize=8)
    ax.set_title(f"Solid: BC then PPO, {len(runs)} seeds (band: min-max). Dashed: PPO from scratch", fontsize=9); ax.legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16)); fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "training_curves.png"), dpi=200); csv.writer(open(os.path.join(fig_dir, "training_curves.csv"), "w", newline="")).writerows(table)

    # Figure 2: greedy exported checkpoints vs the four baselines (points per game: win 1, draw 0.5)
    fig, ax = plt.subplots(figsize=(7, 4)); table = [["run", "timesteps", "opponent", "W", "D", "L", "GF", "GA"]]; have = False
    per = defaultdict(lambda: defaultdict(list))
    for r in runs:
        f = os.path.join(common.REPO, "data", r, "checkpoint_eval.json")
        if not os.path.exists(f): continue
        have = True
        for e in json.load(open(f)):
            o = e["opponent"].split(".")[-1]; per[o][round(e["timesteps"] / 5e5) * 0.5].append((e["GF"] - e["GA"]) / e["games"])
            table.append([r, e["timesteps"], o, e["W"], e["D"], e["L"], e["GF"], e["GA"]])
    if have:
        for o in OPPS[:4]:
            xs = sorted(per[o]); y = [np.mean(per[o][x]) for x in xs]; lo = [np.min(per[o][x]) for x in xs]; hi = [np.max(per[o][x]) for x in xs]
            ax.plot(xs, y, "o-", color=COL[o], label=o, ms=3); ax.fill_between(xs, lo, hi, color=COL[o], alpha=0.2)
        ax.axhline(0, color="k", lw=0.5); ax.set_xlabel("agent time steps (millions)"); ax.set_ylabel("goal difference per game\n(greedy, exported team, 10 games)", fontsize=8)
        ax.set_title("Checkpoints under match conditions (band: min-max over seeds)", fontsize=9); ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16)); fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "checkpoint_eval.png"), dpi=200); csv.writer(open(os.path.join(fig_dir, "checkpoint_eval.csv"), "w", newline="")).writerows(table)
    print("wrote", sorted(os.listdir(fig_dir)))
