"""teams/noob_master/agent.py - the match-time agent: a numpy forward pass of the PPO actor, nothing else.

Both robots share one set of weights; the one-hot robot index in the features lets the network give them
different roles.  Each robot decides from its own observation only and keeps no shared state.
"""
import os
import numpy as np
from grid2v2.agents import Agent
from .feats import features

HERE = os.path.dirname(os.path.abspath(__file__))


class PolicyAgent(Agent):
    @staticmethod
    def load_shared(path=None):
        z = np.load(path or os.path.join(HERE, "weights.npz"))
        n = int(z["n_layers"])
        return {"layers": [(z[f"W{k}"].astype(np.float32), z[f"b{k}"].astype(np.float32)) for k in range(n)],
                "out": (z["Wout"].astype(np.float32), z["bout"].astype(np.float32)),
                "feature_set": str(z["feature_set"]), "sample": bool(z["sample"]) if "sample" in z else False}

    def __init__(self, adapter, rink, index=0, shared=None, **kw):
        super().__init__(adapter, rink, index, **kw)
        self.w = shared if shared is not None else self.load_shared()
        self.fs = self.w["feature_set"]

    def reset(self):
        self.rng = np.random.default_rng()

    def logits(self, obs):
        h = features(obs, self.rink, self.index, self.fs, self.min_pass)
        for Wk, bk in self.w["layers"]:
            h = np.tanh(Wk @ h + bk)
        Wo, bo = self.w["out"]
        return Wo @ h + bo

    def act(self, obs):
        z = self.logits(obs)
        if obs["self"][2] < 0.5:
            z[5:] = -1e9                      # a kick without the ball is a wasted step: never choose it
        if self.w["sample"]:
            p = np.exp(z - z.max()); p /= p.sum()
            return int(self.rng.choice(len(p), p=p))
        return int(np.argmax(z))
