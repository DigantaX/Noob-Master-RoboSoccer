"""noob_master - a Tier 1 team: one PPO actor shared by both robots (see agent.py, feats.py and the repo README)."""
from .agent import PolicyAgent

TIER = "discrete"


def make_team(team, agent_ids, env):
    shared = PolicyAgent.load_shared()
    return {a: PolicyAgent(env.adapters[a], env.rink, index=i, shared=shared) for i, a in enumerate(agent_ids)}
