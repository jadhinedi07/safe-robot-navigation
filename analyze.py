"""Step 4: paired bootstrap statistics and figures.

Usage:  python analyze.py
Reads results/episodes.csv, writes results/summary.csv and figures.

How RL seeds are handled: for each test scenario, an RL controller's result is
averaged over its trained policies (e.g. 5 seeds), giving a per-scenario rate.
That rate is then compared with MPC on the same scenario (paired bootstrap).
The spread between seeds is reported separately.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from robust_nav import config as C

B = 10_000
rng = np.random.default_rng(42)
ORDER = list(C.CONDITIONS)
LABELS = {"nominal": "Nominal", "high_noise": "High sensor noise",
          "model_mismatch": "Model mismatch", "unseen_layout": "Unseen layouts"}
CTRLS = ["MPC", "RL", "RL + safety filter"]
COL = {"MPC": "#2a6fdb", "RL": "#e07a1f", "RL + safety filter": "#1a9e5c"}

df = pd.read_csv("results/episodes.csv")
df["timeout"] = (df.outcome == "timeout").astype(int)
n_seeds = df[df.controller == "RL"].rl_seed.nunique()


def per_scenario(cond, ctrl, metric):
    d = df[(df.condition == cond) & (df.controller == ctrl)]
    return d.groupby("seed")[metric].mean()          # averages over RL seeds


def boot_ci(x):
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def paired(a, b):
    """Mean of (a - b) over paired scenarios, 95% CI, two-sided bootstrap p."""
    d = (a - b).values
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    p = min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean()))
    return d.mean(), lo, hi, p


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


rows = []
for cond in ORDER:
    row = {"condition": cond}
    data = {c: {m: per_scenario(cond, c, m) for m in ("success", "collision", "timeout")}
            for c in CTRLS}
    seeds_idx = data["MPC"]["success"].index
    row["n_scenarios"] = len(seeds_idx)
    for c in CTRLS:
        for m in ("success", "collision", "timeout"):
            mean, lo, hi = boot_ci(data[c][m].loc[seeds_idx].values)
            row[f"{c}|{m}"], row[f"{c}|{m}_lo"], row[f"{c}|{m}_hi"] = mean, lo, hi
        sub = df[(df.condition == cond) & (df.controller == c)]
        row[f"{c}|ms"] = sub.solve_ms_mean.mean()
        if c != "MPC":
            by_seed = sub.groupby("rl_seed")[["success", "collision"]].mean()
            row[f"{c}|collision_seed_min"] = by_seed.collision.min()
            row[f"{c}|collision_seed_max"] = by_seed.collision.max()
            row[f"{c}|success_seed_std"] = by_seed.success.std()
            row[f"{c}|interventions"] = sub.intervention_rate.mean()
    for (a, b) in (("RL", "MPC"), ("RL + safety filter", "MPC"), ("RL + safety filter", "RL")):
        for m in ("success", "collision"):
            d, lo, hi, p = paired(data[a][m].loc[seeds_idx], data[b][m].loc[seeds_idx])
            row[f"{a} vs {b}|{m}"] = (d, lo, hi, p)
    row["ekf_err_cm"] = 100 * df[(df.condition == cond) & (df.controller == "MPC")].ekf_err_mean.mean()
    rows.append(row)

# ---------------- Printed report ----------------
print(f"\nTest: {rows[0]['n_scenarios']} paired scenarios per condition, "
      f"RL results averaged over {n_seeds} training seeds\n")
print(f"{'':<18}" + "".join(f"{c:>30}" for c in CTRLS))
for r in rows:
    cells = "".join(f"{100*r[c+'|success']:>9.1f}% ok {100*r[c+'|collision']:>5.1f}% crash "
                    f"{100*r[c+'|timeout']:>4.1f}% stuck" for c in CTRLS)
    print(f"{LABELS[r['condition']]:<18}{cells}")

print("\nPaired differences (95% CI)")
for r in rows:
    print(f"  {LABELS[r['condition']]}")
    for key in ("RL vs MPC", "RL + safety filter vs MPC", "RL + safety filter vs RL"):
        for m in ("success", "collision"):
            d, lo, hi, p = r[f"{key}|{m}"]
            print(f"    {key:<26} {m:<9} {100*d:+6.1f} pts [{100*lo:+.1f}, {100*hi:+.1f}] {fmt_p(p)}")

print(f"\nSpread across {n_seeds} RL training seeds (collision rate, min to max)")
for r in rows:
    print(f"  {LABELS[r['condition']]:<18} RL {100*r['RL|collision_seed_min']:.1f}-"
          f"{100*r['RL|collision_seed_max']:.1f}%   RL + filter "
          f"{100*r['RL + safety filter|collision_seed_min']:.1f}-"
          f"{100*r['RL + safety filter|collision_seed_max']:.1f}%   "
          f"filter active {100*r['RL + safety filter|interventions']:.1f}% of steps")

print("\nCompute per control step")
for c in CTRLS:
    print(f"  {c:<20} {df[df.controller == c].solve_ms_mean.mean():.2f} ms")
print("\nEKF mean position error: " + ", ".join(f"{LABELS[r['condition']]} {r['ekf_err_cm']:.1f} cm"
                                                for r in rows))

flat = []
for r in rows:
    f = {}
    for k, v in r.items():
        if isinstance(v, tuple):
            f[k + " diff"], f[k + " lo"], f[k + " hi"], f[k + " p"] = v
        else:
            f[k] = v
    flat.append(f)
pd.DataFrame(flat).to_csv("results/summary.csv", index=False)

# ---------------- Figure 1: outcome breakdown ----------------
fig, ax = plt.subplots(figsize=(12, 4.8))
w = 0.26
x = np.arange(len(ORDER))
for i, c in enumerate(CTRLS):
    xs = x + (i - 1) * w
    s = np.array([r[f"{c}|success"] for r in rows]) * 100
    t = np.array([r[f"{c}|timeout"] for r in rows]) * 100
    k = np.array([r[f"{c}|collision"] for r in rows]) * 100
    ax.bar(xs, s, w * 0.92, color=COL[c], label=c)
    ax.bar(xs, t, w * 0.92, bottom=s, color="#f0b429", hatch="///", edgecolor="white", lw=0)
    ax.bar(xs, k, w * 0.92, bottom=s + t, color="#d62728")
    for xi, ki in zip(xs, k):
        ax.text(xi, 101.5, f"{ki:.1f}%" if ki >= 0.05 else "0%", ha="center", fontsize=8.5,
                color="#d62728", fontweight="bold")
ax.set_xticks(x, [LABELS[c] for c in ORDER], fontsize=11)
ax.set_ylim(60, 106)
ax.set_ylabel("Outcome of episodes (%)\n(axis starts at 60%)")
ax.spines[["top", "right"]].set_visible(False)
h, l = ax.get_legend_handles_labels()
h += [plt.Rectangle((0, 0), 1, 1, color="#f0b429", hatch="///", ec="white"),
      plt.Rectangle((0, 0), 1, 1, color="#d62728")]
l += ["Stuck (timeout)", "Crash (collision)"]
ax.legend(h, l, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.09), frameon=False)
ax.set_title(f"Outcome of {rows[0]['n_scenarios']} paired test scenarios per condition "
             f"(RL averaged over {n_seeds} training seeds). Red numbers: crash rate.",
             fontsize=11)
fig.tight_layout()
fig.savefig("results/fig_outcomes.png", dpi=150)

# ---------------- Figure 2: crash rate with CIs and seed spread ----------------
fig, ax = plt.subplots(figsize=(12, 4.2))
for i, c in enumerate(CTRLS):
    xs = x + (i - 1) * w
    m = np.array([r[f"{c}|collision"] for r in rows]) * 100
    lo = np.array([r[f"{c}|collision_lo"] for r in rows]) * 100
    hi = np.array([r[f"{c}|collision_hi"] for r in rows]) * 100
    ax.bar(xs, m, w * 0.92, color=COL[c], label=c, yerr=[m - lo, hi - m], capsize=4)
    if c != "MPC":
        for xi, cond in zip(xs, ORDER):
            sub = df[(df.condition == cond) & (df.controller == c)]
            per_seed = sub.groupby("rl_seed").collision.mean() * 100
            ax.scatter(np.full(len(per_seed), xi) + rng.uniform(-0.05, 0.05, len(per_seed)),
                       per_seed, s=14, color="k", zorder=5, alpha=0.7)
ax.scatter([], [], s=14, color="k", label="individual RL training seeds")
ax.set_xticks(x, [LABELS[c] for c in ORDER], fontsize=11)
ax.set_ylabel("Crash rate (%)")
ax.set_title("Crash rate with 95% bootstrap CIs. The safety filter removes RL's crashes, "
             "except under model mismatch (the filter relies on the model).",
             fontsize=11)
ax.legend(frameon=False, ncol=4, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/fig_crashes.png", dpi=150)

# ---------------- Figure 3: compute time ----------------
fig, ax = plt.subplots(figsize=(6, 3.6))
ms = [df[df.controller == c].solve_ms_mean.mean() for c in CTRLS]
ax.bar(CTRLS, ms, color=[COL[c] for c in CTRLS])
ax.set_yscale("log")
ax.set_ylabel("Compute per control step (ms, log)")
for i, v in enumerate(ms):
    ax.text(i, v * 1.15, f"{v:.2f} ms", ha="center")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("results/fig_compute.png", dpi=150)
print("\nSaved results/summary.csv, fig_outcomes.png, fig_crashes.png, fig_compute.png")
