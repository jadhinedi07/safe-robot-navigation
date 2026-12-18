"""Step 3: evaluate all controllers on identical test scenarios.

Controllers: MPC, RL, and RL + safety filter. The RL ones are evaluated once
per trained policy (results/ppo_nav_seed*.zip), so results show how much they
vary between independent training runs.

Usage:  python evaluate.py              (200 scenarios per condition)
        python evaluate.py --n 30       (quick check)
        python evaluate.py --skip-mpc   (reuse MPC results already in episodes.csv)
Writes results/episodes.csv
"""
import argparse
import glob
import os
import re
from multiprocessing import Pool
import pandas as pd
from robust_nav import config as C

TEST_SEEDS_START = 0  # training >= 10,000,000, filter validation 5000-5099


def worker(job):
    name, policy, seeds = job
    from robust_nav.sim import run_episode, MPCController, RLController, SafeRLController
    if name == "MPC":
        ctrl = MPCController()
    elif name == "RL":
        ctrl = RLController(policy)
    else:
        ctrl = SafeRLController(policy)
    rl_seed = int(re.search(r"seed(\d+)", policy).group(1)) if policy else -1
    rows = []
    for cond in C.CONDITIONS:
        for s in seeds:
            r = run_episode(ctrl, s, cond)
            r.update(controller=name, rl_seed=rl_seed)
            rows.append(r)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--skip-mpc", action="store_true")
    args = ap.parse_args()

    seeds = list(range(TEST_SEEDS_START, TEST_SEEDS_START + args.n))
    policies = sorted(glob.glob("results/ppo_nav_seed*.zip"))
    if not policies:
        raise SystemExit("No trained policy found. Run: python train_rl.py")
    print(f"Policies: {', '.join(os.path.basename(p) for p in policies)}")

    jobs = []
    old = None
    if args.skip_mpc and os.path.exists("results/episodes.csv"):
        old = pd.read_csv("results/episodes.csv")
        old = old[(old.controller == "MPC") & (old.seed.isin(seeds))]
        print(f"Reusing {len(old)} MPC episodes")
    else:
        k = max(1, args.workers)
        jobs += [("MPC", None, seeds[i::k]) for i in range(k)]
    for p in policies:
        jobs += [("RL", p, seeds), ("RL + safety filter", p, seeds)]
    print(f"{len(seeds)} scenarios x {len(C.CONDITIONS)} conditions, {len(jobs)} jobs on "
          f"{args.workers} cores. MPC is the slow part (roughly 5-30 min).", flush=True)

    with Pool(max(1, args.workers)) as pool:
        rows = [r for part in pool.imap_unordered(worker, jobs) for r in part]
    df = pd.DataFrame(rows)
    if old is not None:
        old = old.assign(rl_seed=-1, intervention_rate=old.get("intervention_rate", 0.0))
        df = pd.concat([old, df], ignore_index=True)
    df = df.sort_values(["controller", "rl_seed", "condition", "seed"])
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/episodes.csv", index=False)
    print(df.groupby(["condition", "controller"])[["success", "collision"]].mean().round(3))
    print("Saved results/episodes.csv")
