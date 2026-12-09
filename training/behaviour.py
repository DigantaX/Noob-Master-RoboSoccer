"""training/behaviour.py - what the team actually does: positions, kicks, passes, tackles (from replay frames).

    python training/behaviour.py teams.noob_master --games 10        ->  data/eval/behaviour_<team>.json
Numbers are for the team as red (attacking +x): mean x of each robot, share of steps in possession, and what
happened to each of our kicks (goal / reached the teammate / taken by an opponent / came to rest).
"""
import common  # noqa: F401
import argparse, json, os, tempfile
import numpy as np
from grid2v2.match import play

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("team"); p.add_argument("--games", type=int, default=10)
    p.add_argument("--opponents", default="baselines.scripted,baselines.scripted_box,baselines.learned")
    a = p.parse_args(); out = {}
    for opp in a.opponents.split(","):
        xs = {"red_0": [], "red_1": []}; poss = 0; steps = 0; kicks = {"goal": 0, "to_mate": 0, "to_opponent": 0, "rest": 0}; tack = [0, 0]; gf = ga = 0
        for g in range(a.games):
            f = os.path.join(tempfile.gettempdir(), "beh.json"); r = play(a.team, opp, seed=900 + g, log=f)
            gf += r["score"]["red"]; ga += r["score"]["blue"]; pending = False
            for fr in json.load(open(f))["frames"]:
                steps += 1; poss += bool(fr["holder"] and fr["holder"].startswith("red"))
                for k in xs: xs[k].append(fr["pos"][k][0])
                for e in fr["events"]:
                    if e[0] == "kick" and e[1].startswith("red"):
                        if pending: kicks["rest"] += 1
                        pending = True
                    elif e[0] == "kick": pending and kicks.__setitem__("rest", kicks["rest"] + 1); pending = False
                    elif pending and e[0] == "goal": kicks["goal" if e[1] == "red" else "rest"] += 1; pending = False
                    elif pending and e[0] in ("intercept", "pickup"): kicks["to_mate" if e[1].startswith("red") else "to_opponent"] += 1; pending = False
                    elif e[0] in ("tackle", "tackle_failed") and e[1].startswith("red"): tack[e[0] == "tackle_failed"] += 1
        out[opp] = {"games": a.games, "goals_for": gf, "goals_against": ga, "mean_x_robot0": round(float(np.mean(xs["red_0"])), 2),
                    "mean_x_robot1": round(float(np.mean(xs["red_1"])), 2), "possession": round(poss / steps, 3), "kicks": kicks,
                    "tackles_won": tack[0], "tackles_failed": tack[1]}
        print(opp, out[opp], flush=True)
    os.makedirs(os.path.join(common.REPO, "data", "eval"), exist_ok=True)
    json.dump(out, open(os.path.join(common.REPO, "data", "eval", f"behaviour_{a.team.split('.')[-1]}.json"), "w"), indent=1)
