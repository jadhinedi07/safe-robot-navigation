"""Watch the simulation: three controllers drive the same scenario side by side.

  MPC          : the dashed line is its 1.5 s planned path, re-planned every step
  RL           : the thin lines are the 16 range "rays" the neural network sees
  RL + filter  : same policy, the yellow ring flashes when the safety filter
                 overrides the network's command
  All panels   : the ellipse is the EKF's 3-sigma position uncertainty
                 (drawn 3x larger so it is visible), dotted line = EKF estimate

Usage:
    python watch.py                                      (nominal, scenario 3)
    python watch.py --condition unseen_layout --seed 8
    python watch.py --condition high_noise --seed 5
    python watch.py --save results/demo.gif              (save a GIF for GitHub)
    python watch.py --policy results/ppo_nav_seed2.zip   (another trained policy)

Conditions: nominal, high_noise, model_mismatch, unseen_layout
Close the window to exit.
"""
import argparse
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from matplotlib.animation import FuncAnimation, PillowWriter
from robust_nav import config as C
from robust_nav.sim import (run_episode, MPCController, RLController, SafeRLController,
                            RAY_ANGLES)

ap = argparse.ArgumentParser()
ap.add_argument("--condition", default="nominal", choices=list(C.CONDITIONS))
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--policy", default="results/ppo_nav_seed0.zip")
ap.add_argument("--save", default=None, help="save to a .gif instead of showing a window")
ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
args = ap.parse_args()
if args.save:
    matplotlib.use("Agg")

COL = {"MPC": "#2a6fdb", "RL": "#e07a1f", "RL + safety filter": "#1a9e5c"}
LABEL = {"nominal": "Nominal", "high_noise": "High sensor noise",
         "model_mismatch": "Model mismatch", "unseen_layout": "Unseen layout"}
ELLIPSE_SCALE = 3.0      # exaggerate the 3-sigma ellipse so it is visible

print("Simulating...")
runs = {
    "MPC": run_episode(MPCController(), args.seed, args.condition, record=True),
    "RL": run_episode(RLController(args.policy), args.seed, args.condition, record=True),
    "RL + safety filter": run_episode(SafeRLController(args.policy), args.seed,
                                      args.condition, record=True),
}
for k, r in runs.items():
    print(f"  {k:<20} {r['outcome']:<9} after {r['time_s']:.1f} s")
scen = runs["MPC"]["_scen"]
n_frames = max(len(r["_poses"]) for r in runs.values())


def cov_ellipse(P):
    vals, vecs = np.linalg.eigh(P[:2, :2])
    vals = np.clip(vals, 1e-9, None)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    w, h = 2 * 3 * np.sqrt(vals[::-1]) * ELLIPSE_SCALE
    return w, h, ang


fig, axs = plt.subplots(1, 3, figsize=(15, 5.6))
art = {}
for ax, (name, r) in zip(axs, runs.items()):
    for o in scen.obstacles:
        ax.add_patch(Circle(o[:2], o[2], color="#9a9a9a"))
    ax.scatter(*scen.landmarks.T, marker="^", color="k", s=40, zorder=3)
    ax.plot(*scen.start[:2], "o", color="green", ms=8)
    ax.plot(*scen.goal, "*", color="red", ms=16, zorder=4)
    ax.add_patch(Circle(scen.goal, C.GOAL_TOLERANCE, color="red", alpha=0.12))
    ax.set_xlim(0, C.ARENA); ax.set_ylim(0, C.ARENA); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#cccccc")
    a = {}
    a["trail"], = ax.plot([], [], color=COL[name], lw=2.2, zorder=4)
    a["est"], = ax.plot([], [], color="k", lw=1, ls=":", zorder=4)
    a["ell"] = Ellipse((0, 0), 0.01, 0.01, fill=False, ec="k", lw=1, zorder=6)
    ax.add_patch(a["ell"])
    a["body"] = Circle((0, 0), C.ROBOT_RADIUS, color=COL[name], zorder=7)
    ax.add_patch(a["body"])
    a["head"], = ax.plot([], [], color="white", lw=2, zorder=8)
    if name == "MPC":
        a["plan"], = ax.plot([], [], "--o", color="#0b3d91", lw=1.6, ms=2.5, alpha=0.9, zorder=6)
    else:
        a["rays"] = [ax.plot([], [], color=COL[name], lw=0.6, alpha=0.45, zorder=3)[0]
                     for _ in RAY_ANGLES]
    if name == "RL + safety filter":
        a["ring"] = Circle((0, 0), C.ROBOT_RADIUS + 0.12, fill=False, ec="#f2c200",
                           lw=3, zorder=9, visible=False)
        ax.add_patch(a["ring"])
    a["title"] = ax.set_title(name, fontsize=13)
    a["sub"] = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=9, color="#444")
    art[name] = a
fig.suptitle(f"{LABEL[args.condition]}, scenario {args.seed}", fontsize=14)
fig.text(0.5, 0.01, "Dashed: MPC's planned path.  Thin lines: what RL sees.  "
         "Yellow ring: safety filter overriding RL.  Ellipse: EKF uncertainty (3σ, ×3).  "
         "Dotted: EKF estimate.", ha="center", fontsize=9, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 0.96))


def draw(i):
    for name, r in runs.items():
        a = art[name]
        Pz, E, F = r["_poses"], r["_est"], r["_frames"]
        k = min(i, len(Pz) - 1)
        x, y, th = Pz[k]
        f = F[k]
        a["trail"].set_data(Pz[:k + 1, 0], Pz[:k + 1, 1])
        a["est"].set_data(E[:k + 1, 0], E[:k + 1, 1])
        a["body"].center = (x, y)
        a["head"].set_data([x, x + C.ROBOT_RADIUS * np.cos(th)],
                           [y, y + C.ROBOT_RADIUS * np.sin(th)])
        w, h, ang = cov_ellipse(f["P"])
        a["ell"].set_center(f["est"][:2]); a["ell"].width = w; a["ell"].height = h
        a["ell"].angle = ang
        if "plan" in a and "plan" in f:
            a["plan"].set_data(*f["plan"])
        if "rays" in a and "rays" in f:
            ex, ey, eth = f["est"]
            for ln, ang_r, d in zip(a["rays"], RAY_ANGLES, f["rays"]):
                ln.set_data([ex, ex + d * np.cos(eth + ang_r)], [ey, ey + d * np.sin(eth + ang_r)])
        if "ring" in a:
            a["ring"].center = (x, y)
            a["ring"].set_visible(bool(f.get("intervened", False)) and k < len(Pz) - 1)
            n_int = sum(fr.get("intervened", False) for fr in F[:k + 1])
            a["sub"].set_text(f"filter active {100 * n_int / (k + 1):.0f}% of steps")
        if k == len(Pz) - 1:
            colour = {"success": "green", "collision": "red", "timeout": "darkorange"}[r["outcome"]]
            a["title"].set_text(f"{name}: {r['outcome'].upper()} ({r['time_s']:.1f} s)")
            a["title"].set_color(colour)
            if r["outcome"] == "collision":
                a["body"].set_color("red")
        else:
            a["title"].set_text(f"{name}   t = {k * C.DT:.1f} s")
            a["title"].set_color("black")
    return []


step = 2 if args.save else 1                      # GIF: every 2nd step keeps it small
frames = list(range(0, n_frames, step)) + [n_frames - 1] * 15   # hold the final frame
anim = FuncAnimation(fig, draw, frames=frames, interval=1000 * C.DT * step / args.speed,
                     blit=False, repeat=not args.save)
if args.save:
    anim.save(args.save, writer=PillowWriter(fps=int(1 / (C.DT * step))), dpi=65)
    print("Saved", args.save)
else:
    plt.show()
