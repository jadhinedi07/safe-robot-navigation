"""Step 5: draw example paths of all three controllers in each condition.

Usage:  python plot_trajectories.py [--seed 3] [--policy results/ppo_nav_seed0.zip]
If evaluation results exist, each panel automatically shows an informative
scenario: one where plain RL crashed but RL + safety filter succeeded (and,
where one exists, MPC also failed).
"""
import argparse
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from robust_nav import config as C
from robust_nav.sim import run_episode, MPCController, RLController, SafeRLController

LABELS = {"nominal": "Nominal", "high_noise": "High sensor noise",
          "model_mismatch": "Model mismatch", "unseen_layout": "Unseen layouts"}
COL = {"MPC": "#2a6fdb", "RL": "#e07a1f", "RL + safety filter": "#1a9e5c"}
MARK = {"success": "  (reached goal)", "collision": "  (CRASH)", "timeout": "  (stuck)"}

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--policy", default="results/ppo_nav_seed0.zip")
args = ap.parse_args()

seed_for = {c: args.seed for c in C.CONDITIONS}
if os.path.exists("results/episodes.csv"):
    df = pd.read_csv("results/episodes.csv")
    pol_seed = int(args.policy.split("seed")[-1].split(".")[0])
    for cond in C.CONDITIONS:
        u = df[(df.condition == cond) & ((df.controller == "MPC") | (df.rl_seed == pol_seed))]
        u = u.pivot_table(index="seed", columns="controller", values="outcome", aggfunc="first")
        good = (u["RL + safety filter"] == "success")
        for mask in (good & (u["RL"] == "collision") & (u["MPC"] != "success"),
                     good & (u["MPC"] == "collision"),
                     good & (u["RL"] == "collision")):
            if mask.any():
                seed_for[cond] = int(u[mask].index[0])
                break

# draw order: filtered RL underneath (thick), plain RL on top (thin), so both show
ctrls = {"MPC": MPCController(), "RL + safety filter": SafeRLController(args.policy),
         "RL": RLController(args.policy)}
LW = {"MPC": 2.0, "RL + safety filter": 4.0, "RL": 1.6}
fig, axs = plt.subplots(1, 4, figsize=(17, 4.9))
for ax, cond in zip(axs, C.CONDITIONS):
    for name, ctrl in ctrls.items():
        r = run_episode(ctrl, seed_for[cond], cond, record=True)
        sc = r["_scen"]
        p = r["_path"]
        ax.plot(*p.T, color=COL[name], lw=LW[name], label=f"{name}{MARK[r['outcome']]}",
                alpha=0.85 if name == "RL + safety filter" else 1.0)
        if r["outcome"] == "collision":
            ax.plot(*p[-1], "X", color="#d62728", ms=12, zorder=6)
    for o in sc.obstacles:
        ax.add_patch(plt.Circle(o[:2], o[2], color="#9a9a9a"))
    ax.scatter(*sc.landmarks.T, marker="^", color="k", s=30, zorder=3)
    ax.plot(*sc.start[:2], "o", color="green", ms=8)
    ax.plot(*sc.goal, "*", color="red", ms=15)
    ax.set_xlim(0, C.ARENA); ax.set_ylim(0, C.ARENA); ax.set_aspect("equal")
    ax.set_title(f"{LABELS[cond]} (scenario {seed_for[cond]})")
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.9)
fig.suptitle("Selected scenarios where plain RL crashed (see fig_outcomes.png for overall rates). "
             "Red X = crash. Triangles = EKF landmarks.")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig("results/fig_trajectories.png", dpi=130)
print("Saved results/fig_trajectories.png")
