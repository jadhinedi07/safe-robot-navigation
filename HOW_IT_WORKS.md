# How it works (read this before any interview)

An academic will ask you to explain this project. You must be able to answer
every question at the bottom of this file in your own words. Read each code
file alongside the matching section.

---

## 1. The robot (`world.py`)

A **unicycle model**: state is position and heading, `[x, y, θ]`. Controls are
forward speed `v` and turn rate `ω`. Every 0.1 s:

```
x  ← x + Δt · v · cos θ
y  ← y + Δt · v · sin θ
θ  ← θ + Δt · ω
```

The *true* robot also has hidden effects the controllers do not know about:
actuator gains `kv`, `kw` (motors weaker than commanded) and a turn bias
(like wheel slip). That is what "model mismatch" means.

## 2. Localisation with an Extended Kalman Filter (`ekf.py`)

The robot never knows its true position. It measures **range and bearing** to
6 known landmarks, with noise. The EKF keeps a best guess `μ` and an
uncertainty matrix `P`, and repeats two steps:

**Predict** (move the guess using the motion model and commanded controls):
```
μ ← f(μ, u)
P ← F P Fᵀ + Q
```
`F` is the Jacobian of the motion model (how small changes in state change the
next state). `Q` is process noise, our distrust of the model.

**Update** (correct using each measurement `z`):
```
innovation  y = z − h(μ)          (measured minus predicted range/bearing)
S = H P Hᵀ + R                    (expected spread of the innovation)
K = P Hᵀ S⁻¹                      (Kalman gain: how much to trust the sensor)
μ ← μ + K y
P ← (I − K H) P
```
`H` is the Jacobian of the measurement model, `R` the sensor noise.

**Why "Extended"?** A normal Kalman filter needs linear models. Range and
bearing involve square roots and arctan, so the EKF linearises them around
the current estimate using the Jacobians.

**Outlier gate:** a measurement is rejected if `yᵀ S⁻¹ y > 13.8` (the 99.9%
chi-square threshold for 2 dimensions). This stops one wild reading from
throwing the estimate off.

Result: mean position error 2.5 cm normally, about 10 cm under heavy noise or
model mismatch.

## 3. Model Predictive Control (`mpc.py`)

At every step MPC solves an optimisation problem over the next 15 steps (1.5 s):

```
minimise   Σ  ‖p_k − goal‖²                 (get close to the goal)
             + 0.5 (1 − cos(heading error))  (face the goal)
             + small control and smoothness costs
             + 1000 · slack                  (penalty for breaking obstacle constraints)
subject to  unicycle dynamics
            0 ≤ v ≤ 1 m/s,  |ω| ≤ 1.5 rad/s
            distance to each obstacle ≥ radius + robot radius + 0.15 m − slack
            stay inside the arena
```

It applies only the **first** control, then re-solves next step from the new
estimate. This is the **receding horizon**, and it is why MPC is naturally
robust to model mismatch: every step is a fresh correction.

* **CasADi** builds the problem and computes derivatives automatically.
* **IPOPT** is the nonlinear optimiser (interior point method).
* **Warm start:** each solve starts from the previous solution shifted by one
  step, which makes it much faster.
* **Soft constraints (slack):** if noise makes the constraints impossible, the
  solver can break them at a heavy cost and does not just fail.
* **A bug found and fixed:** with only a distance cost, a robot facing away
  from the goal stayed still forever, because turning on the spot does not
  reduce distance. Adding a heading term fixed it. This is a good story to tell.

## 4. Reinforcement learning (`sim.py`, `train_rl.py`)

**PPO** (Proximal Policy Optimisation) trains a neural network (two hidden
layers of 128) that maps observations directly to controls.

**Observation (22 numbers):** distance and bearing to goal, previous controls,
16 "virtual lidar" ray distances computed from the EKF estimate and the map,
and the EKF's position uncertainty.

**Reward:** +2 per metre of progress towards the goal, −0.01 per step (be
quick), a small penalty for getting close to obstacles, +10 for reaching the
goal, −10 for a collision.

**Domain randomisation:** each training episode samples a random layout,
random sensor noise and random actuator gains. The ranges are deliberately
*milder* than the stress tests, so the tests measure generalisation, not
memorisation. Training and test scenarios never overlap (different seed ranges).

Training: 1 million steps, about 8 minutes on a 2-core CPU, reaching about 96%
training success.

## 5. The safety filter (`safety.py`)

The RL network proposes a command `u_rl = (v, ω)`. The filter returns the
command **closest** to it that is guaranteed (under the model) to keep the robot
out of obstacles. If the network is already safe, the filter changes nothing.

**Barrier functions.** For each obstacle define
```
h = ‖p_l − o‖² − ρ²
```
`h > 0` means safely outside a circle of radius `ρ` around obstacle centre `o`.
The **CBF condition** is
```
dh/dt ≥ −α · h
```
Far from the obstacle (`h` large) this allows almost anything. As `h` shrinks
towards 0, the robot is only allowed to approach more and more slowly, so `h`
can never cross zero. `α` sets how late it starts braking or steering.

**The unicycle problem.** The robot cannot move sideways, so at its centre
`dh/dt` does not depend on the turn rate `ω` at all. The fix is to apply the
barrier to a **look-ahead point** `p_l` 10 cm in front of the centre, whose
velocity depends on both `v` and `ω`:
```
dp_l/dt = M(θ) [v, ω]ᵀ,   M = [[cos θ, −l sin θ], [sin θ, l cos θ]]
```
So `dh/dt = 2(p_l − o)ᵀ M u`, which is **linear in u**. The radius `ρ` adds `l`
so the whole body stays clear.

**The quadratic program (QP), solved every step in about 0.4 ms:**
```
minimise   5 ((v − v_rl)/V_max)² + ((ω − ω_rl)/W_max)² + big · slack
subject to 2(p_l − o_j)ᵀ M u ≥ −α h_j − slack     for 8 nearest obstacles
           the same for the 4 walls
           0 ≤ v ≤ V_max,  |ω| ≤ W_max
```
Linear constraints plus a quadratic cost is a QP, solved by qpOASES.

**Two design choices that made it work:**
* **Steer, don't brake.** The first version weighted speed and turn changes
  equally, so the filter mostly braked, and the robot froze in front of obstacles
  (up to 58% of runs stuck). Making speed changes 5x more expensive pushes the
  filter to steer around obstacles instead. This "deadlock" is a known CBF problem.
* **Uncertainty-aware margin.** `ρ = r_obstacle + r_robot + l + 1·σ`, where `σ` is
  the EKF's position standard deviation (from `P`). When the robot is unsure where
  it is, it keeps further away. This is why the filter works under heavy noise,
  where MPC (which trusts the estimate as exact) crashes.

**Tuning without cheating.** `tune_filter.py` tried 48 parameter combinations on
100 **validation** scenarios from the training distribution (seeds 5000-5099).
The best (fewest crashes, then most successes) became the defaults. The test
scenarios (seeds 0-199) were never used for tuning.

## 6. Experimental design (`evaluate.py`, `analyze.py`)

* **Paired comparison:** test scenario `s` has the same layout, start, goal and
  noise parameters for every controller. Comparing on identical problems removes
  scenario difficulty as a source of variation, so small differences become
  detectable.
* **5 RL training seeds.** RL results depend on random initialisation, so 5
  policies were trained independently. For each scenario an RL controller's
  result is averaged over the 5 policies, then paired with MPC on that scenario.
* **Scale:** 200 scenarios × 4 conditions, giving 800 MPC episodes and 4,000 for
  each RL controller (8,800 in total).
* **Paired bootstrap:** for each scenario compute `d = (controller A) − (controller B)`.
  Resample the 200 values of `d` with replacement 10,000 times, take the mean
  each time, and use the 2.5th and 97.5th percentiles as the 95% confidence
  interval. If the interval excludes zero, the difference is real.

## 7. Results

| Condition | MPC success / crash | RL success / crash | RL + filter success / crash |
|---|---|---|---|
| Nominal | 98.5% / 0.0% | 96.7% / 3.0% | 99.2% / 0.0% |
| High sensor noise | 93.5% / 6.5% | 93.3% / 6.6% | 98.5% / 0.3% |
| Model mismatch | 96.0% / 2.5% | 94.1% / 5.6% | 96.8% / 2.1% |
| Unseen layouts | 90.0% / 0.0% | 87.5% / 12.1% | 94.2% / 0.0% |

1. **Plain RL ties MPC on success but fails unsafely.** On unseen layouts RL
   crashed in 12.1% of scenarios vs 0% for MPC (+12.1 points, 95% CI [+9.8, +14.5],
   p < 0.001). MPC fails *safely* by getting stuck (10% timeouts), because its
   obstacle constraints are explicit. RL's crash rate varies from 7% to 20%
   between training seeds, so a single seed would have been misleading.
2. **The filter fixes it.** Crashes fell to 0% on unseen layouts and 0.3% under
   heavy noise. Success was the highest of all three controllers in every
   condition, significantly above plain RL everywhere (p < 0.001), and above MPC
   under heavy noise (+5.0 points, p < 0.001) and on unseen layouts (+4.2 points,
   p = 0.024). The filter only intervened on about 2-10% of steps.
3. **Why does the filter beat MPC under heavy noise?** MPC treats the EKF
   estimate as exact. When the estimate is 10 cm off, its "safe" margin is not
   really safe, so it crashed 6.5% of the time. The filter widens its margin
   using the EKF's own uncertainty.
4. **Where it fails: model mismatch** (2.1% crashes, no better than MPC). The CBF
   guarantee assumes the robot obeys the model. If the motors only deliver 60-75%
   of the command and the robot drifts, the predicted `dh/dt` is wrong.
5. **Compute:** MPC 18 ms per step, RL 0.27 ms, RL + filter 0.64 ms (about 29x
   cheaper than MPC).

**The one-sentence takeaway:** a learned policy alone matches MPC on average but
fails by crashing outside its training distribution. Adding an uncertainty-aware
safety filter keeps RL's speed and performance while removing those crashes,
except when the robot's model itself is wrong.

## 8. Limitations (saying these unprompted impresses academics)

* 2D simulation with a simple unicycle model, no real hardware.
* A perfect obstacle map is assumed. Only the robot's own position is uncertain.
* The CBF guarantee is for continuous time. It is applied every 0.1 s, so it is
  an approximation, and it assumes the model is right (see model mismatch).
* MPC was not given the same uncertainty-aware margin. A fairer comparison would
  also test a covariance-aware MPC.
* Both controllers are local, with no global path planner, so both can still get
  stuck in dense layouts (5.8% for the filtered RL).

**Natural next steps:** a robust CBF that accounts for actuator uncertainty,
covariance-aware MPC, training RL with the filter in the loop, or testing on a
real robot.

---

## Questions you should be able to answer

1. Why do you need an *Extended* Kalman Filter here and not a normal one?
2. What do the matrices `Q` and `R` represent, and what happens if `R` is set too small?
3. What does the Kalman gain do intuitively?
4. What does "receding horizon" mean, and why does it help with model mismatch?
5. Why use soft constraints (slack) in the MPC and the filter?
6. Why did the robot get stuck before you added the heading cost to the MPC?
7. What is domain randomisation, and why were training ranges milder than the tests?
8. What is a control barrier function, in plain words?
9. Why do you need a look-ahead point for a unicycle robot?
10. Why did the first version of the filter freeze the robot, and how did you fix it?
11. Why does the filter work under heavy noise but not under model mismatch?
12. Why did you tune the filter on separate validation scenarios?
13. Why train 5 RL seeds instead of one?
14. Why is a *paired* comparison better than comparing separate sets of runs?
15. Explain the bootstrap confidence interval in plain words.
16. Which controller would you put on a real robot, and why?
