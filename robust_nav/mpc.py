"""Nonlinear Model Predictive Control with CasADi + IPOPT.

Every control step we solve:
    minimise   sum_k  q_goal * ||p_k - goal||^2 + q_head * (1 - cos(heading error))
                      + r * ||u_k||^2 + slack penalty
    subject to unicycle dynamics, actuator limits,
               distance(p_k, obstacle_j) >= r_j + robot_radius + margin - slack
then apply only the first control and re-solve next step (receding horizon).
"""
import time
import numpy as np
import casadi as ca
from . import config as C

N_OBS = 8  # nearest obstacles considered in each solve (fixed size problem)


class MPC:
    def __init__(self, horizon=15, margin=0.15):
        self.N = horizon
        opti = ca.Opti()
        N = horizon

        X = opti.variable(3, N + 1)        # predicted states
        U = opti.variable(2, N)            # controls (v, w)
        S = opti.variable(N_OBS, N)        # obstacle slack (soft constraints)
        x0 = opti.parameter(3)
        goal = opti.parameter(2)
        obs = opti.parameter(3, N_OBS)     # rows: x, y, radius

        cost = 0
        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            th = X[2, k]
            nxt = X[:, k] + C.DT * ca.vertcat(U[0, k] * ca.cos(th),
                                              U[0, k] * ca.sin(th),
                                              U[1, k])
            opti.subject_to(X[:, k + 1] == nxt)
            p = X[:2, k + 1]
            cost += 1.0 * ca.sumsqr(p - goal)
            # Heading alignment: without this, a robot facing away from the
            # goal sits still, because turning on the spot does not reduce
            # distance (a local minimum of the distance-only cost).
            to_goal = ca.atan2(goal[1] - X[1, k + 1], goal[0] - X[0, k + 1])
            cost += 0.5 * (1 - ca.cos(X[2, k + 1] - to_goal))
            cost += 0.05 * U[0, k] ** 2 + 0.05 * U[1, k] ** 2
            if k > 0:
                cost += 0.2 * ca.sumsqr(U[:, k] - U[:, k - 1])  # smoothness
            for j in range(N_OBS):
                d2 = (p[0] - obs[0, j]) ** 2 + (p[1] - obs[1, j]) ** 2
                rad = obs[2, j] + C.ROBOT_RADIUS + margin
                opti.subject_to(d2 >= rad ** 2 - S[j, k])
            # walls
            lo, hi = C.ROBOT_RADIUS + 0.05, C.ARENA - C.ROBOT_RADIUS - 0.05
            opti.subject_to(opti.bounded(lo, p[0], hi))
            opti.subject_to(opti.bounded(lo, p[1], hi))
        cost += 5.0 * ca.sumsqr(X[:2, N] - goal)  # terminal cost
        cost += 1e3 * ca.sum1(ca.sum2(S))
        opti.subject_to(ca.vec(S) >= 0)
        opti.subject_to(opti.bounded(0, U[0, :], C.V_MAX))
        opti.subject_to(opti.bounded(-C.W_MAX, U[1, :], C.W_MAX))

        opti.minimize(cost)
        opti.solver("ipopt", {"expand": True, "print_time": False},
                    {"print_level": 0, "max_iter": 100, "tol": 1e-4,
                     "acceptable_tol": 1e-2, "warm_start_init_point": "yes",
                     "sb": "yes"})
        self.opti, self.X, self.U, self.S = opti, X, U, S
        self.x0, self.goal_p, self.obs_p = x0, goal, obs
        self.reset()

    def reset(self):
        self._prev_X = None
        self._prev_U = None

    def act(self, est_pose, goal, obstacles):
        t0 = time.perf_counter()
        opti = self.opti
        # Pad / select the nearest N_OBS obstacles
        ob = np.tile(np.array([[-100.0, -100.0, 0.1]]), (N_OBS, 1))
        if len(obstacles):
            d = np.hypot(obstacles[:, 0] - est_pose[0], obstacles[:, 1] - est_pose[1])
            near = obstacles[np.argsort(d)[:N_OBS]]
            ob[:len(near)] = near
        opti.set_value(self.x0, est_pose)
        opti.set_value(self.goal_p, goal)
        opti.set_value(self.obs_p, ob.T)
        # Warm start from the shifted previous solution
        if self._prev_X is not None:
            opti.set_initial(self.X, np.c_[self._prev_X[:, 1:], self._prev_X[:, -1:]])
            opti.set_initial(self.U, np.c_[self._prev_U[:, 1:], self._prev_U[:, -1:]])
        else:
            opti.set_initial(self.X, np.tile(est_pose[:, None], (1, self.N + 1)))
            opti.set_initial(self.U, np.tile([[0.3], [0.0]], (1, self.N)))
        try:
            sol = opti.solve()
            Xs, Us = sol.value(self.X), sol.value(self.U)
        except RuntimeError:
            # Solver failed: use its last iterate (common practical fallback)
            Xs, Us = opti.debug.value(self.X), opti.debug.value(self.U)
        self._prev_X, self._prev_U = Xs, Us
        u = np.clip(Us[:, 0], [0, -C.W_MAX], [C.V_MAX, C.W_MAX])
        return u, (time.perf_counter() - t0) * 1000.0  # control, solve time [ms]
