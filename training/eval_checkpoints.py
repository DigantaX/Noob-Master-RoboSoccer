"""training/eval_checkpoints.py - learning curve of the *greedy, exported* team: every checkpoint of a run against the baselines.

    python training/eval_checkpoints.py ppo_full_bc_s0 --games 10        ->  data/<run>/checkpoint_eval.json
"""
import common  # noqa: F401
import argparse, glob, json, os, re, shutil
from stable_baselines3 import PPO
from export import export_policy
from evaluate import evaluate, BASELINES

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("run"); p.add_argument("--games", type=int, default=10); p.add_argument("--procs", type=int, default=2)
    a = p.parse_args()
    ckpts = sorted(glob.glob(os.path.join(common.REPO, "models", a.run, "ckpt_*.zip")), key=lambda f: int(re.findall(r"ckpt_(\d+)", f)[0]))
    out = []
    for f in ckpts:
        steps = int(re.findall(r"ckpt_(\d+)", f)[0])
        m = PPO.load(f, device="cpu"); fs = "full" if m.observation_space.shape[0] > 25 else "flat"
        name = f"_ckpt_eval_{a.run}"; d = os.path.join(common.REPO, "training", "pool", name)
        shutil.rmtree(d, ignore_errors=True); export_policy(m.policy, d, fs, check=False)
        for r in evaluate("pool." + name, BASELINES.split(","), a.games, 1, 5000, a.procs):
            r["timesteps"] = steps; r["team"] = a.run; out.append(r)
        print(steps, [(r["opponent"].split(".")[-1], r["W"], r["D"], r["L"], r["GF"], r["GA"]) for r in out[-4:]], flush=True)
        shutil.rmtree(d, ignore_errors=True)
    json.dump(out, open(os.path.join(common.REPO, "data", a.run, "checkpoint_eval.json"), "w"), indent=1)
