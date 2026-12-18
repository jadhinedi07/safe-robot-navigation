"""Shared simulation loop, observation builder and RL environment.

Both controllers run through exactly the same loop: the true robot moves, the
EKF estimates its pose from noisy measurements, and the controller only ever
sees the EKF estimate, the obstacle map and the goal.
"""
import time
import numpy as np
import gymnasium as gym
from . import config as C
from .world import Scenario, TrueRobot, measure, collided, clearance, wrap
from .ekf import EKF

N_RAYS = 16
RAY_RANGE = 3.0
RAY_ANGLES = np.linspace(-np.pi, np.pi, N_RAYS, endpoint=False)
OBS_DIM = 3 + 2 + N_RAYS + 1


def cast_rays(pose, obstacles):
    """Distances along N_RAYS directions to the nearest obstacle or wall,
    computed on the robot's *estimated* pose and the known map."""
    angles = pose[2] + RAY_ANGLES
    d = np.c_[np.cos(angles), np.sin(angles)]          # (R, 2)
    p = pose[:2]
    t = np.full(N_RAYS, RAY_RANGE)
    # walls
    with np.errstate(divide="ignore", invalid="ignore"):
        for axis in (0, 1):
            for bound in (0.0, C.ARENA):
                tw = (bound - p[axis]) / d[:, axis]
                tw[~np.isfinite(tw) | (tw <= 0)] = RAY_RANGE
                t = np.minimum(t, tw)
    # circles
    if len(obstacles):
        c = obstacles[:, :2] - p                           # (M, 2)
        proj = d @ c.T                                     # (R, M)
        perp2 = (c ** 2).sum(1)[None, :] - proj ** 2
        r2 = obstacles[:, 2][None, :] ** 2
        hit = (perp2 < r2) & (proj > 0)
        th = proj - np.sqrt(np.clip(r2 - perp2, 0, None))
        th = np.where(hit & (th > 0), th, RAY_RANGE)
        t = np.minimum(t, th.min(1))
    return np.clip(t, 0, RAY_RANGE)


def make_obs(est, P, goal, obstacles, prev_u):
    dx, dy = goal[0] - est[0], goal[1] - est[1]
    dist = np.hypot(dx, dy)
    bearing = wrap(np.arctan2(dy, dx) - est[2])
    pos_std = np.sqrt(max(P[0, 0] + P[1, 1], 0.0))
    return np.concatenate([
        [min(dist / C.ARENA, 1.5), np.cos(bearing), np.sin(bearing)],
        [prev_u[0] / C.V_MAX, prev_u[1] / C.W_MAX],
        cast_rays(est, obstacles) / RAY_RANGE,
        [min(pos_std, 1.0)],
    ]).astype(np.float32)


def action_to_u(a):
    a = np.clip(a, -1, 1)
    return np.array([(a[0] + 1) / 2 * C.V_MAX, a[1] * C.W_MAX])


def sample_condition(params, rng):
    """Turn a condition (fixed values or (low, high) ranges) into numbers."""
    def s(v):
        return rng.uniform(*v) if isinstance(v, tuple) else v
    return {k: s(v) for k, v in params.items() if k != "layout"}


class Episode:
    """One run of the closed loop: true robot + sensors + EKF."""

    def __init__(self, scen, cond, rng):
        self.scen, self.rng = scen, rng
        self.c = cond
        self.robot = TrueRobot(scen.start, cond["kv"], cond["kw"], cond["w_bias"], rng)
        self.ekf = EKF(scen.start, cond["sigma_r"], cond["sigma_b"])
        self.prev_u = np.zeros(2)
        self.t = 0
        self.done = False
        self.outcome = None

    def obs(self):
        return make_obs(self.ekf.mu, self.ekf.P, self.scen.goal,
                        self.scen.obstacles, self.prev_u)

    def step(self, u):
        true = self.robot.step(*u)
        self.ekf.predict(*u)
        self.ekf.update(measure(true, self.scen.landmarks, self.c["sigma_r"],
                                self.c["sigma_b"], self.rng), self.scen.landmarks)
        self.prev_u = np.array(u)
        self.t += 1
        if collided(true, self.scen):
            self.done, self.outcome = True, "collision"
        elif np.hypot(*(true[:2] - self.scen.goal)) < C.GOAL_TOLERANCE:
            self.done, self.outcome = True, "success"
        elif self.t >= C.MAX_STEPS:
            self.done, self.outcome = True, "timeout"
        return true


def run_episode(controller, seed, cond_name, record=False, params=None):
    """Run one evaluation episode. Same seed => same scenario and parameters
    for every controller, which is what makes the comparison paired.
    `params` overrides the named condition (used for validation runs)."""
    params = params or C.CONDITIONS[cond_name]
    scen = Scenario(seed, params["layout"])
    rng = np.random.default_rng(seed + 1_000_000)
    cond = sample_condition(params, rng)
    ep = Episode(scen, cond, rng)
    controller.reset()

    path, est_path, times, est_err, clear, poses = [], [], [], [], [], []
    frames, interventions = [], []
    true = scen.start.copy()
    while not ep.done:
        est_before, P_before = ep.ekf.mu.copy(), ep.ekf.P.copy()
        u, ms = controller.act(ep)
        times.append(ms)
        info = getattr(controller, "info", {})
        interventions.append(info.get("intervened", False))
        if record:
            frames.append(dict(est=est_before, P=P_before, **info))
        true = ep.step(u)
        path.append(true[:2].copy())
        poses.append(true.copy())
        est_path.append(ep.ekf.mu[:2].copy())
        est_err.append(np.hypot(*(true[:2] - ep.ekf.mu[:2])))
        clear.append(clearance(true, scen))

    path = np.array(path)
    seg = np.diff(np.vstack([scen.start[:2], path]), axis=0)
    res = dict(seed=seed, condition=cond_name, outcome=ep.outcome,
               success=int(ep.outcome == "success"),
               collision=int(ep.outcome == "collision"),
               steps=ep.t, time_s=ep.t * C.DT,
               path_len=float(np.hypot(seg[:, 0], seg[:, 1]).sum()),
               min_clearance=float(min(clear)),
               ekf_err_mean=float(np.mean(est_err)),
               solve_ms_mean=float(np.mean(times)),
               solve_ms_p95=float(np.percentile(times, 95)),
               intervention_rate=float(np.mean(interventions)))
    if record:
        res["_scen"], res["_path"], res["_est"] = scen, path, np.array(est_path)
        res["_poses"] = np.array(poses)
        res["_frames"] = frames
    return res


# ---------------- Controllers (common interface: reset(), act(ep)) -----------

class MPCController:
    def __init__(self, **kw):
        from .mpc import MPC
        self.mpc = MPC(**kw)

    def reset(self):
        self.mpc.reset()

    def act(self, ep):
        u, ms = self.mpc.act(ep.ekf.mu.copy(), ep.scen.goal, ep.scen.obstacles)
        self.info = {"plan": self.mpc._prev_X[:2].copy()}   # predicted path (for plots)
        return u, ms


class RLController:
    def __init__(self, model_path):
        from stable_baselines3 import PPO
        import torch
        torch.set_num_threads(1)
        self.model = PPO.load(model_path, device="cpu")

    def reset(self):
        pass

    def act(self, ep):
        t0 = time.perf_counter()
        obs = ep.obs()
        a, _ = self.model.predict(obs, deterministic=True)
        self.info = {"rays": obs[5:5 + N_RAYS] * RAY_RANGE}   # what the policy "sees"
        return action_to_u(a), (time.perf_counter() - t0) * 1000.0


class SafeRLController(RLController):
    """RL policy + uncertainty-aware CBF safety filter (see safety.py)."""

    def __init__(self, model_path, **filter_params):
        super().__init__(model_path)
        from .safety import CBFSafetyFilter
        self.cbf = CBFSafetyFilter(**filter_params)

    def act(self, ep):
        u_rl, ms_rl = super().act(ep)
        u, intervened, ms_f = self.cbf.filter(u_rl, ep.ekf.mu, ep.ekf.P, ep.scen.obstacles)
        self.info["intervened"] = intervened
        return u, ms_rl + ms_f


# ---------------- Gymnasium environment for training -------------------------

class NavEnv(gym.Env):
    """Training environment with domain randomisation.

    Scenarios use seeds >= 10_000_000 so they never overlap the evaluation
    seeds (0..999).
    """
    metadata = {"render_modes": []}

    def __init__(self):
        self.observation_space = gym.spaces.Box(-2, 2, (OBS_DIM,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self._rng = np.random.default_rng()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        scen_seed = int(self._rng.integers(10_000_000, 2**31 - 1))
        self.scen = Scenario(scen_seed, "train")
        cond = sample_condition(C.TRAIN_RANDOMISATION, self._rng)
        self.ep = Episode(self.scen, cond, self._rng)
        self.prev_dist = np.hypot(*(self.scen.start[:2] - self.scen.goal))
        return self.ep.obs(), {}

    def step(self, action):
        true = self.ep.step(action_to_u(action))
        dist = np.hypot(*(true[:2] - self.scen.goal))
        reward = 2.0 * (self.prev_dist - dist) - 0.01
        self.prev_dist = dist
        cl = clearance(true, self.scen)
        if cl < 0.25:
            reward -= 0.05 * (0.25 - cl) / 0.25
        terminated = truncated = False
        if self.ep.done:
            if self.ep.outcome == "success":
                reward += 10.0
                terminated = True
            elif self.ep.outcome == "collision":
                reward -= 10.0
                terminated = True
            else:
                truncated = True
        return self.ep.obs(), float(reward), terminated, truncated, {"outcome": self.ep.outcome}
