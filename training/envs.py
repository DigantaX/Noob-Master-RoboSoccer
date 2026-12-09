"""training/envs.py - the 2v2 game as a Stable-Baselines3 VecEnv of the two robots we train.

Each of the `n_games` rinks contributes two environment slots (our robot 0 and robot 1, which share one policy);
the other team is driven by an opponent drawn from a weighted pool at every kick-off of a new episode.  This plays
the role of arena/tools/vs_env.py + SuperSuit (same idea, adapted: weighted pool, our feature function, team-level
potential-based shaping, per-episode logging, time-limit bootstrapping information for SB3).

Reward per robot (team reward):  goal difference of the step (+1 / -1)  +  c * (gamma * phi(s') - phi(s)),
    phi(s) = ball_x / (W - 1)  +  0.3 * possession (+1 ours, -1 theirs, 0 loose)  -  0.3 * d / (W + H) when we do not hold it,
where d is the distance of our nearest robot to the ball.  Potential-based shaping (Ng, Harada, Russell 1999) does not
change which policies are optimal; it only makes the 600-step, +-1-per-goal problem less sparse.
"""
import common  # noqa: F401  (sets sys.path)
import csv, os, time
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv
from grid2v2 import Grid2v2
from grid2v2.match import load_team, tier_of
from teams.noob_master.feats import features, n_features


def potential(env) -> float:
    W, H = env.rink.width, env.rink.height
    phi = env.ball.x / (W - 1)
    h = env.holder
    if h is not None and env.team[h] == "red":
        return phi + 0.3
    if h is not None:
        phi -= 0.3
    d = min(abs(env.pos[a][0] - env.ball.cx) + abs(env.pos[a][1] - env.ball.cy) for a in env.members["red"])
    return phi - 0.3 * d / (W + H)


class SoccerVecEnv(VecEnv):
    def __init__(self, n_games=16, opponents=(("baselines.scripted", 1.0),), feature_set="full", shaping=0.25, gamma=0.995,
                 seed=0, log_path=None, max_steps=600):
        self.n_games, self.feature_set, self.shaping, self.gamma, self.max_steps = n_games, feature_set, shaping, gamma, max_steps
        self.rng = np.random.default_rng(seed)
        self.set_opponents(opponents)
        self.games = [None] * n_games; self.opp = [None] * n_games; self.raw = [None] * n_games
        self.phi = np.zeros(n_games); self.ret = np.zeros(n_games); self.opp_name = [""] * n_games
        self._env_cache = {}
        self.total_steps = 0; self.episodes = 0; self.t0 = time.time()
        self.log_path = log_path; self._log = None
        if log_path:
            new = not os.path.exists(log_path)
            self._log = open(log_path, "a", newline=""); self._csv = csv.writer(self._log)
            if new: self._csv.writerow(["timesteps", "episode", "opponent", "goals_for", "goals_against", "shaped_return"])
        nf = n_features(feature_set)
        super().__init__(2 * n_games, spaces.Box(-np.inf, np.inf, shape=(nf,), dtype=np.float32), spaces.Discrete(9))

    # ------------------------------------------------------------------ opponents
    def set_opponents(self, opponents):
        self.pool = [(load_team(s), s) for s, _ in opponents]
        w = np.array([w for _, w in opponents], float); self.pool_p = w / w.sum()

    def _new_game(self, g):
        mod, name = self.pool[int(self.rng.choice(len(self.pool), p=self.pool_p))]
        tier = tier_of(mod); key = tier if isinstance(tier, str) else tier.name
        if (g, key) not in self._env_cache:
            self._env_cache[(g, key)] = Grid2v2(tiers={"red": "discrete", "blue": tier}, max_steps=self.max_steps)
        env = self._env_cache[(g, key)]
        obs, _ = env.reset(seed=int(self.rng.integers(2**31)))
        opp = mod.make_team("blue", env.members["blue"], env)
        for a in opp.values(): a.reset()
        self.games[g], self.opp[g], self.raw[g], self.opp_name[g] = env, opp, obs, name
        self.phi[g] = potential(env); self.ret[g] = 0.0

    def _feat(self, g):
        env, obs = self.games[g], self.raw[g]
        return [features(obs[f"red_{i}"], env.rink, i, self.feature_set) for i in range(2)]

    # ------------------------------------------------------------------ VecEnv API
    def reset(self):
        out = []
        for g in range(self.n_games):
            self._new_game(g); out += self._feat(g)
        return np.stack(out)

    def step_async(self, actions): self._actions = actions

    def step_wait(self):
        obs_out, rew, done, infos = [], np.zeros(self.num_envs, np.float32), np.zeros(self.num_envs, bool), []
        for g in range(self.n_games):
            env, raw = self.games[g], self.raw[g]
            acts = {"red_0": int(self._actions[2 * g]), "red_1": int(self._actions[2 * g + 1])}
            for a, ag in self.opp[g].items(): acts[a] = ag.act(raw[a])
            obs, rewards, _, _, _ = env.step(acts)
            self.raw[g] = obs
            phi = potential(env)
            r = float(rewards["red_0"]) + self.shaping * (self.gamma * phi - self.phi[g])
            self.phi[g] = phi; self.ret[g] += r
            rew[2 * g] = rew[2 * g + 1] = r
            self.total_steps += 2
            if not env.agents:                                    # the 600-step clock ran out: a truncation, not a terminal state
                term = self._feat(g)
                ep = {"r": float(self.ret[g]), "l": env.t, "t": time.time() - self.t0}
                gf, ga = env.score["red"], env.score["blue"]
                self.episodes += 1
                if self._log:
                    self._csv.writerow([self.total_steps, self.episodes, self.opp_name[g], gf, ga, round(float(self.ret[g]), 4)]); self._log.flush()
                for i in range(2):
                    infos.append({"terminal_observation": term[i], "TimeLimit.truncated": True, "episode": ep,
                                  "goals_for": gf, "goals_against": ga, "opponent": self.opp_name[g]})
                done[2 * g] = done[2 * g + 1] = True
                self._new_game(g)
            else:
                infos += [{}, {}]
            obs_out += self._feat(g)
        return np.stack(obs_out), rew, done, infos

    def close(self):
        if self._log: self._log.close()

    def get_attr(self, attr_name, indices=None): return [getattr(self, attr_name, None)] * self.num_envs
    def set_attr(self, attr_name, value, indices=None): setattr(self, attr_name, value)
    def env_method(self, method_name, *a, indices=None, **kw): return [getattr(self, method_name)(*a, **kw)] * self.num_envs
    def env_is_wrapped(self, wrapper_class, indices=None): return [False] * self.num_envs
