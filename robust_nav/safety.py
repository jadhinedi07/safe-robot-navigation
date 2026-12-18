"""Uncertainty-aware Control Barrier Function (CBF) safety filter.

The RL policy proposes a control u_rl = (v, w). The filter returns the control
closest to u_rl that keeps every "barrier" h_j >= 0, where h_j >= 0 means
"safely away from obstacle j". It solves a tiny quadratic program each step:

    minimise   ((v - v_rl)/V_MAX)^2 + ((w - w_rl)/W_MAX)^2 + big * slack
    subject to dh_j/dt >= -alpha * h_j - slack      for every obstacle and wall
               0 <= v <= V_MAX,  |w| <= W_MAX

The CBF condition dh/dt >= -alpha*h lets the robot approach an obstacle, but
only ever more slowly as it gets close, so h never crosses zero.

Unicycle trick: the robot centre cannot move sideways, so dh/dt does not depend
on w at the centre. We use a look-ahead point p_l = p + l*(cos th, sin th),
whose velocity depends on both v and w:
    dp_l/dt = M(th) @ [v, w],   M = [[cos th, -l sin th], [sin th, l cos th]]

Default parameters were chosen by tune_filter.py on validation scenarios
(never the test scenarios), see results/filter_tuning.csv.

Uncertainty-aware: the safety radius is inflated by k * sigma, where sigma is
the EKF's position standard deviation. When the robot is unsure where it is,
it keeps further away.
"""
import os
import sys
import time
import numpy as np
import casadi as ca
from . import config as C

N_OBS = 8
LOOKAHEAD = 0.10     # look-ahead distance l [m]
ALPHA = 6.0          # CBF gain [1/s]: smaller = more cautious
MARGIN = 0.0         # base extra clearance [m]
K_SIGMA = 1.0        # inflate by 1 standard deviation of position error
W_SPEED = 5.0        # cost of changing speed relative to changing turn rate.
                     # > 1 makes the filter steer around obstacles rather than
                     # brake, which reduces "deadlock" (getting stuck).


class CBFSafetyFilter:
    def __init__(self, lookahead=LOOKAHEAD, alpha=ALPHA, margin=MARGIN,
                 k_sigma=K_SIGMA, w_speed=W_SPEED):
        self.l, self.alpha, self.margin, self.k_sigma = lookahead, alpha, margin, k_sigma
        self.w_speed = w_speed
        nc = N_OBS + 4
        H = ca.DM.zeros(3, 3)
        H[0, 0] = 2 * w_speed / C.V_MAX ** 2
        H[1, 1] = 2 / C.W_MAX ** 2
        H[2, 2] = 1e-6
        A_sp = ca.Sparsity.dense(nc, 3)
        with _quiet():
            self.solver = ca.conic("cbf", "qpoases", {"h": H.sparsity(), "a": A_sp},
                                   {"printLevel": "none", "error_on_fail": False})
        self.H = H
        self.nc = nc
        # qpOASES prints a licence banner on its first solve: hide it
        with _quiet():
            self.filter(np.zeros(2), np.array([5.0, 5.0, 0.0]), np.eye(3) * 1e-4,
                        np.zeros((0, 3)))

    def filter(self, u_rl, est, P, obstacles):
        """Return (safe control, intervened?, solve time ms)."""
        t0 = time.perf_counter()
        x, y, th = est
        l = self.l
        pl = np.array([x + l * np.cos(th), y + l * np.sin(th)])
        M = np.array([[np.cos(th), -l * np.sin(th)],
                      [np.sin(th), l * np.cos(th)]])
        sigma = np.sqrt(max(P[0, 0] + P[1, 1], 0.0))
        inflate = l + self.margin + self.k_sigma * sigma

        A = np.zeros((self.nc, 3))
        lba = np.full(self.nc, -np.inf)
        # obstacles: h = |p_l - o|^2 - rho^2,  dh/dt = 2 (p_l - o)^T M u
        ob = np.tile(np.array([[-100.0, -100.0, 0.1]]), (N_OBS, 1))
        if len(obstacles):
            d = np.hypot(obstacles[:, 0] - x, obstacles[:, 1] - y)
            near = obstacles[np.argsort(d)[:N_OBS]]
            ob[:len(near)] = near
        for j, (ox, oy, r) in enumerate(ob):
            diff = pl - np.array([ox, oy])
            rho = r + C.ROBOT_RADIUS + inflate
            h = diff @ diff - rho ** 2
            A[j, :2] = 2 * diff @ M
            A[j, 2] = 1.0                      # slack
            lba[j] = -self.alpha * h
        # walls: h = distance of p_l from each wall minus clearance
        lo = C.ROBOT_RADIUS + inflate
        hi = C.ARENA - lo
        rows = [(np.array([1, 0]), pl[0] - lo), (np.array([-1, 0]), hi - pl[0]),
                (np.array([0, 1]), pl[1] - lo), (np.array([0, -1]), hi - pl[1])]
        for k, (e, h) in enumerate(rows):
            A[N_OBS + k, :2] = e @ M
            A[N_OBS + k, 2] = 1.0
            lba[N_OBS + k] = -self.alpha * h

        g = np.array([-2 * self.w_speed * u_rl[0] / C.V_MAX ** 2, -2 * u_rl[1] / C.W_MAX ** 2, 1e4])
        sol = self.solver(h=self.H, g=g, a=A, lba=lba, uba=np.inf,
                          lbx=[0, -C.W_MAX, 0], ubx=[C.V_MAX, C.W_MAX, np.inf],
                          x0=[u_rl[0], u_rl[1], 0])
        u = np.array(sol["x"]).ravel()[:2]
        if not np.all(np.isfinite(u)):
            u = np.array([0.0, 0.0])           # fail safe: stop
        u = np.clip(u, [0, -C.W_MAX], [C.V_MAX, C.W_MAX])
        intervened = bool(abs(u[0] - u_rl[0]) > 0.02 or abs(u[1] - u_rl[1]) > 0.05)
        return u, intervened, (time.perf_counter() - t0) * 1000.0


class _quiet:
    """Temporarily silence C-level stdout (used to hide the qpOASES banner)."""

    def __enter__(self):
        sys.stdout.flush()
        self._saved = os.dup(1)
        self._null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self._null, 1)

    def __exit__(self, *exc):
        sys.stdout.flush()
        try:  # flush C's own stdout buffer before restoring
            import ctypes
            ctypes.CDLL(None).fflush(None)
        except Exception:
            pass
        os.dup2(self._saved, 1)
        os.close(self._null)
        os.close(self._saved)
