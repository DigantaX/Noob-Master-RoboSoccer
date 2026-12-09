"""teams/noob_master/feats.py - the state representation (shared by training and by the match-time agent).

Two feature sets:
  "flat"  the arena's 23 numbers (grid2v2.features.flatten) + a one-hot robot index            -> 25
  "full"  "flat" + derived features computed from the observation only                           -> 81
          * what each of my four Tier-1 kicks would do right now (physics.simulate, robots standing still)
          * where the ball in flight will end up (physics.predict) and which row it reaches our goal line on
          * positions relative to me, distances to the ball, possession, shooting-zone flags
Everything is in the robot's own frame (we always attack towards +x), exactly as the observation is.
"""
import math
import numpy as np
from grid2v2.physics import simulate, predict
from grid2v2.features import flatten

KICK_ANGLES = (math.pi / 2, 0.0, -math.pi / 2, math.pi)      # N, E, S, W: the order of Tier-1 actions 5..8
KICK_SPEED = 3.0
N_FLAT = 25
N_FULL = 81


def n_features(feature_set: str) -> int:
    return N_FULL if feature_set == "full" else N_FLAT


def _manh(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def features(obs, rink, index: int, feature_set: str = "full", min_pass: int = 2) -> np.ndarray:
    W, H = rink.width, rink.height
    base = np.concatenate([flatten(obs, W, H), np.eye(2, dtype=np.float32)[index]])
    if feature_set != "full":
        return base
    me = (int(obs["self"][0]), int(obs["self"][1])); i_have = obs["self"][2] > 0.5
    mate = (int(obs["mate"][0]), int(obs["mate"][1])); mate_has = obs["mate"][2] > 0.5
    opps = [(int(r[0]), int(r[1])) for r in obs["opponents"]]
    opp_has = any(r[2] > 0.5 for r in obs["opponents"])
    bx, by, vx, vy = (float(v) for v in obs["ball"])
    ball_cell = (int(math.floor(bx + 0.5)), int(math.floor(by + 0.5)))
    loose = not (i_have or mate_has or opp_has)
    sx, sy = float(W - 1), float(H - 1)
    out = []

    # 1. my four kicks, dry-run (28): [goal this step, goal later, own goal, to mate, to opponent, comes to rest, end x]
    kick = np.zeros((4, 7), np.float32)
    if i_have:
        occ = {c: "opp" for c in opps}
        if _manh(mate, me) >= min_pass:
            occ[mate] = "mate"                                  # a teammate next to me cannot receive the kick
        for k, ang in enumerate(KICK_ANGLES):
            ev, b, steps, _ = simulate(rink, me[0], me[1], ang, KICK_SPEED, occ)
            if ev is None: kick[k, 5] = 1.0
            elif ev[0] == "goal" and ev[1] == "right": kick[k, 0 if steps <= 1 else 1] = 1.0
            elif ev[0] == "goal": kick[k, 2] = 1.0
            elif ev[1] == "mate": kick[k, 3] = 1.0
            else: kick[k, 4] = 1.0
            kick[k, 6] = b.x / sx
    out.append(kick.ravel())

    # 2. relative positions (8)
    rel = [(bx - me[0]) / sx, (by - me[1]) / sy, (mate[0] - me[0]) / sx, (mate[1] - me[1]) / sy]
    for o in opps:
        rel += [(o[0] - me[0]) / sx, (o[1] - me[1]) / sy]
    out.append(np.asarray(rel, np.float32))

    # 3. the ball in flight (8 + 2): where it ends, and the row it reaches our goal line on
    fl = np.zeros(10, np.float32)
    if loose and math.hypot(vx, vy) > 1e-6:
        occ = {c: "opp" for c in opps}; occ[mate] = "mate"; occ[me] = "me"
        ev, b, _, _ = predict(rink, bx, by, vx, vy, occ)
        if ev is None: fl[5] = 1.0
        elif ev[0] == "goal": fl[0 if ev[1] == "left" else 1] = 1.0
        else: fl[{"me": 2, "mate": 3, "opp": 4}[ev[1]]] = 1.0
        fl[6] = (b.x - me[0]) / sx; fl[7] = (b.y - me[1]) / sy
        if vx < -1e-6:
            _, _, _, pts = predict(rink, bx, by, vx, vy, {})
            fl[8] = 1.0; fl[9] = (min(pts, key=lambda p: p[0])[1] - me[1]) / sy
    out.append(fl)

    # 4. possession, distances, zones (10)
    d_me, d_mate = _manh(me, ball_cell), _manh(mate, ball_cell)
    d_opp = min(_manh(o, ball_cell) for o in opps)
    near = min(_manh(o, me) for o in opps)
    in_rows = me[1] in rink.goal_rows
    out.append(np.asarray([
        1.0 if loose else 0.0,
        d_me / (W + H), d_mate / (W + H), d_opp / (W + H), 1.0 if d_me <= d_mate else 0.0,
        (W - 3 - me[0]) / sx, 1.0 if in_rows else 0.0, 1.0 if me[0] >= W - 4 else 0.0,
        near / (W + H), 1.0 if near <= 1 else 0.0], np.float32))
    return np.concatenate([base] + out)
