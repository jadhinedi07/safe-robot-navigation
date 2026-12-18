"""Step 2: train the reinforcement learning (PPO) navigation policy.

Usage:  python train_rl.py                 (seed 0, 1,000,000 steps)
        python train_rl.py --seed 1        (another independent training run)
        python train_rl.py --steps 300000  (quicker, weaker policy)
Saves results/ppo_nav_seed<N>.zip
"""
import argparse
import os
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from robust_nav.sim import NavEnv


class Progress(BaseCallback):
    """Prints success rate of recent training episodes."""

    def __init__(self):
        super().__init__()
        self.outcomes = []

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.outcomes.append(info.get("outcome"))
        if self.n_calls % 5000 == 0 and self.outcomes:
            recent = self.outcomes[-300:]
            sr = sum(o == "success" for o in recent) / len(recent)
            cr = sum(o == "collision" for o in recent) / len(recent)
            print(f"steps {self.num_timesteps:>9,}  success {sr:5.1%}  collision {cr:5.1%}",
                  flush=True)
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    env = make_vec_env(NavEnv, n_envs=8, seed=args.seed)
    model = PPO("MlpPolicy", env, n_steps=512, batch_size=512, n_epochs=10,
                learning_rate=3e-4, gamma=0.99, gae_lambda=0.95, ent_coef=0.0,
                policy_kwargs=dict(net_arch=[128, 128]), seed=args.seed,
                device="cpu", verbose=0)
    model.learn(total_timesteps=args.steps, callback=Progress())
    os.makedirs("results", exist_ok=True)
    out = f"results/ppo_nav_seed{args.seed}"
    model.save(out)
    print(f"Saved policy to {out}.zip")
