"""Shared constants and the four test conditions.

Everything that defines the experiment lives here, so the setup is easy to
explain and change in one place.
"""

# ---- Simulation ----
DT = 0.1                 # control period [s]
MAX_STEPS = 300          # episode timeout (30 s)
ARENA = 10.0             # square arena side length [m]
ROBOT_RADIUS = 0.2       # [m]
GOAL_TOLERANCE = 0.3     # reached goal if within this distance [m]

# ---- Actuator limits (both controllers obey these) ----
V_MAX = 1.0              # forward speed [m/s]
W_MAX = 1.5              # turn rate [rad/s]

# ---- Sensing ----
N_LANDMARKS = 6          # known beacons the robot measures range/bearing to
SENSOR_RANGE = 6.0       # landmarks further than this are not seen [m]

# ---- Test conditions ----
# sigma_r / sigma_b: range [m] and bearing [rad] measurement noise
# kv / kw: true actuator gains (1.0 = model is correct)
# w_bias: constant unmodelled turn drift [rad/s], e.g. wheel slip
# layout: "train" = same obstacle distribution as RL training, "dense" = unseen
CONDITIONS = {
    "nominal": dict(sigma_r=0.05, sigma_b=0.02, kv=(1.0, 1.0), kw=(1.0, 1.0),
                    w_bias=0.0, layout="train"),
    "high_noise": dict(sigma_r=1.0, sigma_b=0.30, kv=(1.0, 1.0), kw=(1.0, 1.0),
                       w_bias=0.0, layout="train"),
    "model_mismatch": dict(sigma_r=0.05, sigma_b=0.02, kv=(0.6, 0.75),
                           kw=(0.6, 0.75), w_bias=0.15, layout="train"),
    "unseen_layout": dict(sigma_r=0.05, sigma_b=0.02, kv=(1.0, 1.0),
                          kw=(1.0, 1.0), w_bias=0.0, layout="dense"),
}

# Ranges sampled during RL training (domain randomisation).
# Deliberately milder than the stress tests, so the tests measure generalisation.
TRAIN_RANDOMISATION = dict(sigma_r=(0.02, 0.2), sigma_b=(0.01, 0.07),
                           kv=(0.85, 1.0), kw=(0.85, 1.0), w_bias=(-0.05, 0.05))
