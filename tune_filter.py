"""Tune the safety filter on VALIDATION scenarios only.

Validation uses the RL training distribution (training-style layouts, noise and
actuator ranges) on seeds 5000-5099, which are never used in the final test
(seeds 0-199). Choosing parameters on the test set would be cheating.

Usage:  python tune_filter.py
"""
import itertools
import numpy as np
import pandas as pd
from robust_nav import config as C
from robust_nav.sim import run_episode, SafeRLController

VAL_SEEDS = range(5000, 5100)
VAL_PARAMS = dict(C.TRAIN_RANDOMISATION, layout="train")
GRID = dict(lookahead=[0.1, 0.15], alpha=[1.5, 3.0, 6.0], margin=[0.0, 0.05],
            k_sigma=[1.0, 2.0], w_speed=[1.0, 5.0])

rows = []
for vals in itertools.product(*GRID.values()):
    p = dict(zip(GRID, vals))
    ctrl = SafeRLController("results/ppo_nav_seed0.zip", **p)
    out = [run_episode(ctrl, s, "validation", params=VAL_PARAMS) for s in VAL_SEEDS]
    p.update(success=np.mean([o["success"] for o in out]),
             collision=np.mean([o["collision"] for o in out]),
             interventions=np.mean([o["intervention_rate"] for o in out]))
    rows.append(p)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items()}, flush=True)

df = pd.DataFrame(rows).sort_values(["collision", "success"], ascending=[True, False])
df.to_csv("results/filter_tuning.csv", index=False)
best = df[df.collision == df.collision.min()].sort_values("success", ascending=False).iloc[0]
print("\nChosen (fewest collisions, then most successes):")
print(best.to_string())
