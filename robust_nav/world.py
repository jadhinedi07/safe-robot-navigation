"""Scenario generation and the true (hidden) robot simulation."""
import numpy as np
from . import config as C


class Scenario:
    """One navigation problem: obstacles, landmarks, start pose and goal."""

    def __init__(self, seed, layout="train"):
        rng = np.random.default_rng(seed)
        self.seed = seed
        A = C.ARENA

        # Start in the bottom-left region, goal in the top-right region
        self.start = np.array([rng.uniform(0.8, 2.0), rng.uniform(0.8, 2.0),
                               rng.uniform(-np.pi, np.pi)])
        self.goal = np.array([rng.uniform(A - 2.0, A - 0.8),
                              rng.uniform(A - 2.0, A - 0.8)])

        # Landmarks spread around the edges of the arena
        angles = np.linspace(0, 2 * np.pi, C.N_LANDMARKS, endpoint=False)
        angles += rng.uniform(-0.3, 0.3, C.N_LANDMARKS)
        self.landmarks = np.c_[A / 2 + 0.48 * A * np.cos(angles),
                               A / 2 + 0.48 * A * np.sin(angles)]

        # Obstacles: circles. "dense" is an unseen, harder distribution.
        if layout == "train":
            n, rmin, rmax = rng.integers(5, 9), 0.3, 0.7
        elif layout == "dense":
            n, rmin, rmax = rng.integers(11, 15), 0.25, 0.55
        else:
            raise ValueError(layout)

        obs = []
        tries = 0
        while len(obs) < n and tries < 2000:
            tries += 1
            c = rng.uniform(1.0, A - 1.0, 2)
            r = rng.uniform(rmin, rmax)
            clear = r + C.ROBOT_RADIUS + 0.4
            if np.linalg.norm(c - self.start[:2]) < clear + 0.3:
                continue
            if np.linalg.norm(c - self.goal) < clear + 0.3:
                continue
            # keep a gap between obstacles so a path usually exists
            if any(np.linalg.norm(c - o[:2]) < r + o[2] + 2 * C.ROBOT_RADIUS + 0.15
                   for o in obs):
                continue
            obs.append(np.array([c[0], c[1], r]))
        self.obstacles = np.array(obs).reshape(-1, 3)  # columns: x, y, radius


class TrueRobot:
    """Ground-truth unicycle. Controllers never see this state directly.

    Model mismatch lives here: actuator gains kv, kw and a turn bias that the
    controllers' internal model does not know about.
    """

    def __init__(self, pose, kv=1.0, kw=1.0, w_bias=0.0, rng=None):
        self.x = np.array(pose, dtype=float)
        self.kv, self.kw, self.w_bias = kv, kw, w_bias
        self.rng = rng if rng is not None else np.random.default_rng()

    def step(self, v, w):
        v_true = self.kv * v + self.rng.normal(0, 0.02)
        w_true = self.kw * w + self.w_bias + self.rng.normal(0, 0.02)
        th = self.x[2]
        self.x[0] += C.DT * v_true * np.cos(th)
        self.x[1] += C.DT * v_true * np.sin(th)
        self.x[2] = wrap(th + C.DT * w_true)
        return self.x.copy()


def measure(pose, landmarks, sigma_r, sigma_b, rng):
    """Noisy range-bearing measurements to every landmark within range."""
    out = []
    for i, (lx, ly) in enumerate(landmarks):
        dx, dy = lx - pose[0], ly - pose[1]
        r = np.hypot(dx, dy)
        if r > C.SENSOR_RANGE:
            continue
        b = wrap(np.arctan2(dy, dx) - pose[2])
        out.append((i, r + rng.normal(0, sigma_r), wrap(b + rng.normal(0, sigma_b))))
    return out


def collided(pose, scen):
    """True if the robot body hits an obstacle or leaves the arena."""
    x, y = pose[0], pose[1]
    R = C.ROBOT_RADIUS
    if x < R or y < R or x > C.ARENA - R or y > C.ARENA - R:
        return True
    if len(scen.obstacles):
        d = np.hypot(scen.obstacles[:, 0] - x, scen.obstacles[:, 1] - y)
        if np.any(d < scen.obstacles[:, 2] + R):
            return True
    return False


def clearance(pose, scen):
    """Distance from robot edge to the nearest obstacle or wall."""
    x, y = pose[0], pose[1]
    walls = min(x, y, C.ARENA - x, C.ARENA - y)
    best = walls
    if len(scen.obstacles):
        d = np.hypot(scen.obstacles[:, 0] - x, scen.obstacles[:, 1] - y) - scen.obstacles[:, 2]
        best = min(best, d.min())
    return best - C.ROBOT_RADIUS


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
