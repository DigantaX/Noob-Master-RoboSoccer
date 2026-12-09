"""training/export.py - an SB3 PPO model -> a team folder that plays from numpy weights (adapted from arena/tools/export_team.py).

    python training/export.py models/<run>/model.zip teams/noob_master [--sample]
"""
import common  # noqa: F401
import argparse, os, shutil
import numpy as np

SRC = os.path.join(common.REPO, "teams", "noob_master")


def policy_arrays(policy, feature_set, sample=False):
    sd = {k: v.detach().cpu().numpy() for k, v in policy.state_dict().items()}
    idx = sorted({int(k.split(".")[2]) for k in sd if k.startswith("mlp_extractor.policy_net.") and k.endswith(".weight")})
    w = {"n_layers": np.array(len(idx)), "feature_set": np.array(feature_set), "sample": np.array(bool(sample))}
    for i, j in enumerate(idx):
        w[f"W{i}"] = sd[f"mlp_extractor.policy_net.{j}.weight"]; w[f"b{i}"] = sd[f"mlp_extractor.policy_net.{j}.bias"]
    w["Wout"], w["bout"] = sd["action_net.weight"], sd["action_net.bias"]
    return w


def export_policy(policy, out_dir, feature_set, sample=False, check=True):
    w = policy_arrays(policy, feature_set, sample)
    os.makedirs(out_dir, exist_ok=True)
    for f in ("__init__.py", "agent.py", "feats.py"):
        if os.path.abspath(out_dir) != os.path.abspath(SRC):
            shutil.copy(os.path.join(SRC, f), os.path.join(out_dir, f))
    np.savez(os.path.join(out_dir, "weights.npz"), **w)
    if check:                                                   # the numpy forward pass must reproduce the torch actor
        import torch
        x = np.random.default_rng(0).uniform(-1, 1, size=(8, w["W0"].shape[1])).astype(np.float32)
        with torch.no_grad():
            ref = policy.action_net(policy.mlp_extractor.forward_actor(torch.as_tensor(x))).numpy()
        h = x
        for k in range(int(w["n_layers"])): h = np.tanh(h @ w[f"W{k}"].T + w[f"b{k}"])
        assert np.allclose(h @ w["Wout"].T + w["bout"], ref, atol=1e-4), "numpy forward pass does not match the torch policy"
    return out_dir


if __name__ == "__main__":
    from stable_baselines3 import PPO
    p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("out"); p.add_argument("--sample", action="store_true")
    a = p.parse_args()
    m = PPO.load(a.model, device="cpu")
    fs = "full" if m.observation_space.shape[0] > 25 else "flat"
    export_policy(m.policy, a.out, fs, a.sample); print("exported", a.model, "->", a.out, f"({fs} features)")
