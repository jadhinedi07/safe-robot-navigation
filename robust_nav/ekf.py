"""Extended Kalman Filter for unicycle localisation with known landmarks.

State: [x, y, theta]. Predict with the nominal motion model using the
commanded (v, w), then correct with range-bearing measurements.
"""
import numpy as np
from . import config as C
from .world import wrap


class EKF:
    def __init__(self, pose0, sigma_r, sigma_b):
        self.mu = np.array(pose0, dtype=float)
        self.P = np.diag([0.05, 0.05, 0.05]) ** 2
        # Process noise: how much we distrust the motion model each step
        self.Q = np.diag([0.03, 0.03, 0.03]) ** 2
        # Measurement noise: the filter is told the sensor's noise level
        self.R = np.diag([sigma_r, sigma_b]) ** 2

    def predict(self, v, w):
        x, y, th = self.mu
        dt = C.DT
        self.mu = np.array([x + dt * v * np.cos(th),
                            y + dt * v * np.sin(th),
                            wrap(th + dt * w)])
        # Jacobian of the motion model with respect to the state
        F = np.array([[1, 0, -dt * v * np.sin(th)],
                      [0, 1, dt * v * np.cos(th)],
                      [0, 0, 1]])
        self.P = F @ self.P @ F.T + self.Q

    def update(self, measurements, landmarks):
        for i, r_meas, b_meas in measurements:
            lx, ly = landmarks[i]
            dx, dy = lx - self.mu[0], ly - self.mu[1]
            q = dx * dx + dy * dy
            r_pred = np.sqrt(q)
            b_pred = wrap(np.arctan2(dy, dx) - self.mu[2])
            # Jacobian of the measurement model
            H = np.array([[-dx / r_pred, -dy / r_pred, 0],
                          [dy / q, -dx / q, -1]])
            innov = np.array([r_meas - r_pred, wrap(b_meas - b_pred)])
            S = H @ self.P @ H.T + self.R
            # Reject wild outliers (chi-square gate, 2 dof, 99.9%)
            if innov @ np.linalg.solve(S, innov) > 13.8:
                continue
            K = self.P @ H.T @ np.linalg.inv(S)
            self.mu = self.mu + K @ innov
            self.mu[2] = wrap(self.mu[2])
            self.P = (np.eye(3) - K @ H) @ self.P
