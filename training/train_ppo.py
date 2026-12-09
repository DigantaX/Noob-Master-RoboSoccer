"""training/train_ppo.py - PPO (Stable-Baselines3) for the pair, against a weighted opponent pool with optional self-play.

    python training/train_ppo.py --run ppo_full_bc_s0 --seed 0 --steps 3000000 --bc models/bc/bc_policy.pt --selfplay 0.3
    python training/train_ppo.py --run ppo_flat_s0   --seed 0 --steps 3000000 --feature-set flat

One actor-critic is shared by both robots (parameter sharing; the one-hot robot index in the features separates the
roles).  Every --snapshot-every steps the current policy is saved (models/<run>/ckpt_<steps>.zip), exported as a
playable team (training/pool/<run>_<k>/) and, with --selfplay > 0, added to the opponent pool: the newest three
snapshots share that fraction of the episodes (a small league in the spirit of fictitious self-play).
"""
import common  # noqa: F401
import argparse, json, os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from envs import SoccerVecEnv
from export import export_policy

BASE_POOL = "baselines.random:0.1,baselines.scripted:0.35,baselines.scripted_box:0.25,baselines.learned:0.3"


def parse_pool(s):
    return [(x.split(":")[0], float(x.split(":")[1])) for x in s.split(",")]


class League(BaseCallback):
    def __init__(self, run, env, base_pool, selfplay, every, feature_set, warmup, model_dir):
        super().__init__()
        self.run, self.env, self.base_pool, self.selfplay, self.every = run, env, base_pool, selfplay, every
        self.feature_set, self.warmup, self.model_dir = feature_set, warmup, model_dir
        self.next_at, self.snaps, self.frozen = every, [], warmup > 0

    def _actor_params(self):
        pol = self.model.policy
        return list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())

    def _on_training_start(self):
        if self.frozen:                                   # critic warm-up: the cloned actor is held fixed while the value net catches up
            for q in self._actor_params(): q.requires_grad_(False)

    def _on_rollout_end(self):
        if self.frozen and self.num_timesteps >= self.warmup:
            for q in self._actor_params(): q.requires_grad_(True)
            self.frozen = False; print(f"[{self.num_timesteps}] actor unfrozen", flush=True)
        if self.num_timesteps >= self.next_at:
            k = len(self.snaps); self.next_at += self.every
            self.model.save(os.path.join(self.model_dir, f"ckpt_{self.num_timesteps}.zip"))
            name = f"{self.run}_{k}"
            export_policy(self.model.policy, os.path.join(common.REPO, "training", "pool", name), self.feature_set, check=False)
            self.snaps.append("pool." + name)
            if self.selfplay > 0:
                recent = self.snaps[-3:]
                pool = [(s, w * (1 - self.selfplay)) for s, w in self.base_pool] + [(s, self.selfplay / len(recent)) for s in recent]
                self.env.set_opponents(pool)

    def _on_step(self): return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3_000_000); p.add_argument("--feature-set", default="full", choices=["full", "flat"])
    p.add_argument("--pool", default=BASE_POOL); p.add_argument("--selfplay", type=float, default=0.0)
    p.add_argument("--snapshot-every", type=int, default=500_000)
    p.add_argument("--bc", default=None, help="state_dict from bc.py to warm-start the actor")
    p.add_argument("--init", default=None, help="an SB3 model.zip to continue from")
    p.add_argument("--critic-warmup", type=int, default=0)
    p.add_argument("--n-games", type=int, default=16); p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--batch", type=int, default=2048); p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95); p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01); p.add_argument("--shaping", type=float, default=0.25)
    p.add_argument("--hidden", type=int, default=128)
    a = p.parse_args()
    torch.set_num_threads(1)
    model_dir = os.path.join(common.REPO, "models", a.run); data_dir = os.path.join(common.REPO, "data", a.run)
    os.makedirs(model_dir, exist_ok=True); os.makedirs(data_dir, exist_ok=True)
    json.dump(vars(a), open(os.path.join(data_dir, "config.json"), "w"), indent=1)
    pool = parse_pool(a.pool)
    env = SoccerVecEnv(a.n_games, pool, a.feature_set, a.shaping, a.gamma, a.seed, os.path.join(data_dir, "episodes.csv"))
    lr = lambda frac: a.lr * max(frac, 0.1)             # linear decay to 10 %
    if a.init:
        model = PPO.load(a.init, env=env, device="cpu", custom_objects={"learning_rate": lr, "lr_schedule": lr})
        model.set_random_seed(a.seed)
    else:
        model = PPO("MlpPolicy", env, n_steps=a.n_steps, batch_size=a.batch, n_epochs=a.epochs, learning_rate=lr, gamma=a.gamma,
                    gae_lambda=a.lam, clip_range=a.clip, ent_coef=a.ent, vf_coef=0.5, max_grad_norm=0.5, seed=a.seed, device="cpu",
                    policy_kwargs=dict(net_arch=dict(pi=[a.hidden] * 2, vf=[a.hidden] * 2), activation_fn=torch.nn.Tanh))
    if a.bc:
        model.policy.load_state_dict(torch.load(a.bc, map_location="cpu"))
    model.set_logger(configure(data_dir, ["csv", "log"]))
    cb = League(a.run, env, pool, a.selfplay, a.snapshot_every, a.feature_set, a.critic_warmup, model_dir)
    model.learn(a.steps, callback=cb, log_interval=5)
    model.save(os.path.join(model_dir, "model.zip"))
    export_policy(model.policy, os.path.join(common.REPO, "training", "pool", a.run + "_final"), a.feature_set)
    env.close()


if __name__ == "__main__":
    main()
