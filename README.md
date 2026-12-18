# Safe Learning-Based Robot Navigation: MPC vs RL vs RL + Safety Filter

![Demo: unseen layout](results/demo_unseen.gif)

A simulated mobile robot must reach a goal through obstacles while localising
itself from noisy range-bearing measurements with an **Extended Kalman Filter**.
Three controllers are compared on **identical** test scenarios:

* **MPC**: nonlinear Model Predictive Control (CasADi + IPOPT), planning 1.5 s ahead
  with obstacle constraints.
* **RL**: a PPO neural-network policy (Stable-Baselines3) trained with domain
  randomisation, 5 independent training seeds.
* **RL + safety filter**: the same policies, with an **uncertainty-aware
  Control Barrier Function (CBF)** filter that minimally corrects the network's
  command so the robot stays clear of obstacles. Its safety margin grows with the
  EKF's position uncertainty.

**Research question:** learned controllers are fast and capable, but how do they
fail when conditions differ from training, and can a lightweight safety filter fix it?

| Condition | What changes |
|---|---|
| Nominal | Training-like obstacles, low sensor noise, correct model |
| High sensor noise | Range noise 1.0 m, bearing noise 0.3 rad (5-20x nominal) |
| Model mismatch | Motors deliver only 60-75% of commanded speed, plus 0.15 rad/s turn drift |
| Unseen layouts | 11-14 smaller obstacles, a denser layout never seen in training |

## Results

200 paired test scenarios per condition. RL results are averaged over 5 training
seeds (4,000 RL episodes per controller). Statistics are paired bootstrap 95% CIs.

![Outcomes](results/fig_outcomes.png)

| Condition | MPC success / crash | RL success / crash | RL + filter success / crash |
|---|---|---|---|
| Nominal | 98.5% / 0.0% | 96.7% / 3.0% | **99.2% / 0.0%** |
| High sensor noise | 93.5% / 6.5% | 93.3% / 6.6% | **98.5% / 0.3%** |
| Model mismatch | 96.0% / 2.5% | 94.1% / 5.6% | **96.8% / 2.1%** |
| Unseen layouts | 90.0% / 0.0% | 87.5% / 12.1% | **94.2% / 0.0%** |

**Findings**

1. **Plain RL matches MPC on success but fails unsafely.** On unseen layouts RL
   crashed in 12.1% of scenarios vs 0% for MPC (+12.1 points, 95% CI [+9.8, +14.5],
   p < 0.001). MPC fails safely instead, by getting stuck (10% timeouts).
   RL's crash rate also varies a lot between training seeds (7% to 20%).
2. **The safety filter removes RL's crashes without making it timid.** It cut
   crashes to 0% on unseen layouts and to 0.3% under heavy noise, and gave the
   highest success rate of the three controllers in every condition. It beat plain RL
   significantly everywhere (p < 0.001) and beat MPC significantly under heavy noise
   (+5.0 points, p < 0.001) and on unseen layouts (+4.2 points, p = 0.024).
   It overrides the network on only about 2-10% of steps.
3. **Limitation: the filter relies on the robot model.** Under model mismatch it
   still crashed in 2.1% of runs (no better than MPC), because its safety
   guarantee assumes the motors do what they are told.
4. **Compute:** RL + filter needs 0.64 ms per step, about **29x less** than MPC (18 ms).

![Crash rates](results/fig_crashes.png)
![Example paths](results/fig_trajectories.png)

## Method notes
* Training, filter-tuning and test scenarios use separate seed ranges
  (≥10,000,000 / 5000-5099 / 0-199). The filter was tuned on validation scenarios
  only (`tune_filter.py`, `results/filter_tuning.csv`), never on the test set.
* All controllers see only the EKF estimate, the obstacle map and the goal.
  Success and crashes are judged on the hidden true position.
* See `HOW_IT_WORKS.md` for the maths.
* Developed with AI coding assistance.

---

## Step-by-step: running it on your laptop

### Step 1. Install Python 3.12
From python.org. On Windows, tick **"Add python.exe to PATH"** during install.

### Step 2. Open a terminal in the project folder
* Windows: open the `robust_nav` folder in File Explorer, click the address bar, type `powershell`, press Enter.
* Mac: open Terminal and run `cd ~/Documents/robust_nav` (or wherever you put it).

### Step 3. Set up (once only, about 5 min)
Windows:
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Mac (use `python3` instead of `python` in all later commands too):
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
If Windows says "running scripts is disabled", run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, answer `Y`, and activate again.
Next time, you only need the activate line.

### Step 4. Watch the simulation
```
python watch.py
python watch.py --condition unseen_layout --seed 68
python watch.py --condition high_noise --seed 40
```
Three panels show MPC, RL and RL + safety filter driving the same scenario.
Try any `--seed` and any condition: `nominal`, `high_noise`, `model_mismatch`, `unseen_layout`.

### Step 5. Train RL policies yourself (about 10-20 min each)
```
python train_rl.py --seed 0
python train_rl.py --seed 1
```
(and so on up to `--seed 4`). Trained policies for seeds 0-4 are already included,
so this step is optional, but run at least one so you have done it yourself.

### Step 6. Tune the safety filter (optional, about 10-20 min)
```
python tune_filter.py
```

### Step 7. Run the full experiment
```
python evaluate.py
python analyze.py
python plot_trajectories.py
```
`evaluate.py` takes roughly 10-40 minutes depending on your CPU (MPC is the slow part).
For a quick 2-minute check use `python evaluate.py --n 20`.

### Step 8. Put it on GitHub
Create a public repository called `safe-robot-navigation`, click
"uploading an existing file", drag in everything **except the `venv` folder**,
and commit. This README, with the GIF, appears on the front page.

---

## File map

| File | What it does |
|---|---|
| `robust_nav/config.py` | All constants and the four test conditions |
| `robust_nav/world.py` | Random scenarios, true robot motion, sensors, collision checks |
| `robust_nav/ekf.py` | Extended Kalman Filter localisation |
| `robust_nav/mpc.py` | Nonlinear MPC formulation and solver |
| `robust_nav/safety.py` | Uncertainty-aware CBF safety filter (a small QP each step) |
| `robust_nav/sim.py` | Shared episode loop, controllers, RL observations, Gymnasium environment |
| `train_rl.py` | PPO training with domain randomisation |
| `tune_filter.py` | Grid search of filter parameters on validation scenarios |
| `evaluate.py` | Paired evaluation of all controllers and RL seeds |
| `analyze.py` | Paired bootstrap statistics and figures |
| `plot_trajectories.py` | Example paths in every condition |
| `watch.py` | Live three-panel animation |
