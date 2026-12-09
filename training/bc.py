"""training/bc.py - stage 0: behaviour cloning of the Tier-1 scripted baseline (DAgger-style), to warm-start PPO.

The teacher is grid2v2.agents.ScriptedAgent (field player = robot 0, keeper = robot 1).  Round 0 rolls out the teacher
with epsilon-random actions; later rounds roll out the *student* and ask the teacher what it would have done in the
states the student actually reaches (DAgger, Ross et al. 2011).  The student is the actor of an SB3 MlpPolicy, so the
result loads straight into PPO.

    python training/bc.py --out models/bc --rounds 3 --steps 60000
"""
import common  # noqa: F401
import argparse, json, os, time
import numpy as np, torch
from stable_baselines3 import PPO
from grid2v2 import Grid2v2
from grid2v2.agents import ScriptedAgent
from grid2v2.match import load_team, tier_of
from teams.noob_master.feats import features
from envs import SoccerVecEnv
from export import export_policy

POOL = [("baselines.random", 0.15), ("baselines.scripted", 0.35), ("baselines.scripted_box", 0.25), ("baselines.learned", 0.25)]


def collect(n_steps, student, eps, seed, feature_set="full"):
    """Play `n_steps` game steps; return features X and teacher actions A for both of our robots at every step."""
    rng = np.random.default_rng(seed)
    mods = [load_team(s) for s, _ in POOL]; p = np.array([w for _, w in POOL]); p /= p.sum()
    X, A, t, done = [], [], 0, True
    while t < n_steps:
        if done:
            mod = mods[int(rng.choice(len(mods), p=p))]
            env = Grid2v2(tiers={"red": "discrete", "blue": tier_of(mod)})
            obs, _ = env.reset(seed=int(rng.integers(2**31)))
            opp = mod.make_team("blue", env.members["blue"], env)
            teacher = {f"red_{i}": ScriptedAgent(env.adapters[f"red_{i}"], env.rink, index=i) for i in range(2)}
        f = [features(obs[f"red_{i}"], env.rink, i, feature_set) for i in range(2)]
        lab = [int(teacher[f"red_{i}"].act(obs[f"red_{i}"])) for i in range(2)]
        X += f; A += lab
        if student is None:
            beh = [a if rng.random() >= eps else int(rng.integers(9)) for a in lab]
        else:
            beh = student(np.stack(f))
        acts = {"red_0": int(beh[0]), "red_1": int(beh[1])}
        for a, ag in opp.items(): acts[a] = ag.act(obs[a])
        obs, *_ = env.step(acts); t += 1; done = not env.agents
    return np.stack(X).astype(np.float32), np.asarray(A, np.int64)


def actor_logits(policy, x):
    return policy.action_net(policy.mlp_extractor.forward_actor(x))


def fit(policy, X, A, epochs, lr, batch, smoothing, seed):
    params = list(policy.mlp_extractor.policy_net.parameters()) + list(policy.action_net.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    Xt, At = torch.as_tensor(X), torch.as_tensor(A)
    n = len(Xt); hold = n // 10
    perm = torch.randperm(n, generator=g); va, tr = perm[:hold], perm[hold:]
    for _ in range(epochs):
        for i in torch.randperm(len(tr), generator=g).split(batch):
            idx = tr[i]
            loss = torch.nn.functional.cross_entropy(actor_logits(policy, Xt[idx]), At[idx], label_smoothing=smoothing)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return float((actor_logits(policy, Xt[va]).argmax(1) == At[va]).float().mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(common.REPO, "models", "bc")); p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--steps", type=int, default=60000); p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=128); p.add_argument("--feature-set", default="full")
    a = p.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(1); os.makedirs(a.out, exist_ok=True)
    env = SoccerVecEnv(n_games=1, feature_set=a.feature_set)
    model = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=[a.hidden] * 2, vf=[a.hidden] * 2), activation_fn=torch.nn.Tanh), device="cpu", seed=a.seed)
    pol = model.policy

    def student(x):
        with torch.no_grad():
            return torch.distributions.Categorical(logits=actor_logits(pol, torch.as_tensor(x))).sample().numpy()

    X = np.zeros((0, env.observation_space.shape[0]), np.float32); A = np.zeros(0, np.int64); log = []
    for r in range(a.rounds):
        t0 = time.time()
        Xr, Ar = collect(a.steps, None if r == 0 else student, 0.2, a.seed + r, a.feature_set)
        X, A = np.concatenate([X, Xr]), np.concatenate([A, Ar])
        acc = fit(pol, X, A, a.epochs, a.lr, 512, 0.05, a.seed + r)
        log.append({"round": r, "samples": int(len(X)), "holdout_accuracy": acc, "seconds": round(time.time() - t0, 1)})
        print(log[-1], flush=True)
    torch.save(pol.state_dict(), os.path.join(a.out, "bc_policy.pt"))
    export_policy(pol, os.path.join(common.REPO, "training", "pool", "bc_" + a.feature_set), a.feature_set)
    json.dump({"args": vars(a), "rounds": log}, open(os.path.join(a.out, "bc_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
