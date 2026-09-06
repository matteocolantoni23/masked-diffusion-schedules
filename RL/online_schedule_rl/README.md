# online_schedule_rl

Experiments for the bachelor thesis **"Masked Diffusion Models and
Data-Driven Optimal Schedules"** (Bocconi). This repository studies the
*online* version of masked-diffusion schedule design via reinforcement
learning, when the information profile of the target distribution is unknown
and must be discovered from noisy observations.

## Research question

A masked-diffusion sampler reveals a length-`N` sequence in `K` steps along a
**schedule**

```
0 = a_0 < a_1 < ... < a_K = N,        block sizes  s_k = a_k - a_{k-1}.
```

The quality of a schedule is governed by the **information profile** `f(i)` of
the target distribution `pi`. The finite-`K` factorization-error objective is

```
A_f(a) = sum_{i=0}^{N-1} f(i)  -  sum_{k=0}^{K-1} (a_{k+1}-a_k) f(a_k),
```

and minimizing `A_f` is equivalent to **maximizing** the reward

```
R_f(a) = sum_{k=0}^{K-1} s_k f(a_k).
```

When `f` is known, the optimal schedule is found exactly by dynamic
programming. **The thesis question studied here is the data-driven one:** what
if `f` is unknown and the agent only sees noisy observations of it as it
generates? Can a policy *learn* to adapt the schedule online?

## Mathematical setup

The hidden target is an **equicorrelated Gaussian** with unknown common
correlation `rho`. Its information profile is closed-form (thesis, "The
Equicorrelated Gaussian"):

```
f_rho(i) = -1/2 [ log(2*pi*e*sigma2)
                  + log( ((1-rho)(1+i*rho)) / (1+(i-1)*rho) ) ],   i = 0..N-1,
```

with `f_rho(0) = -1/2 log(2*pi*e*sigma2)` independent of `rho`. The profile is
non-decreasing and concave for `rho > 0`.

At a visited depth `a` the agent observes `Y = f_rho(a) + eps`, with either

* **fixed** noise `eps ~ N(0, obs_noise^2)`, or
* **profile** noise from the exact equicorrelated estimator variance

```
Var(Y | a, rho, n) = 1 / (2 n (N-a)) * [ 1 + (N-a-1) rho^2 / (1+a rho)^2 ].
```

The agent maintains a **grid posterior over `rho`** and acts on posterior
summaries; it never sees `rho`.

## Oracle DP vs online RL

* **Oracle DP** (`baselines.oracle_dp_policy`, `dp.dp_optimal_schedule`) knows
  the *true* `f_rho` and solves the schedule exactly. It is a **lower bound /
  benchmark**, not a fair competitor.
* **Online methods** (PPO and the plug-in DP baselines) see only the noisy
  observations and the posterior. These are the **fair comparisons**.

Performance is reported as **normalized regret**:

```
NormRegret = (A_alg - A_oracle) / max(A_uniform - A_oracle, eps).
```

`0` matches the oracle; `1` matches the uniform schedule.

PPO uses **discrete masked actions** (block sizes), not DDPG: the action space
is discrete and constrained, so rounding a continuous action would destroy the
clean reward gradient `R_f`.

## Layout

```
online_schedule_rl/
  src/online_schedule_rl/
    profiles.py     # f_rho, objectives A/R, uniform & geodesic schedules, variance
    dp.py           # exact offline DP + truncated remaining-DP first action
    posterior.py    # grid posterior over rho (log-weights)
    envs.py         # OnlineScheduleEnv (Gymnasium), action masking, metrics
    baselines.py    # oracle / uniform / geodesic / posterior-mean / Thompson / UCB
    ppo.py          # masked-action PPO (actor-critic, GAE, clipped objective)
    train_ppo.py    # training CLI
    evaluate.py     # evaluation CLI (PPO vs baselines)
    run_nk_sweep.py # multi-setting (N,K) sweep: train + eval + aggregate
    plotting.py     # single-run + sweep figures, summary table
    utils.py        # seeding, YAML/JSON/CSV, run dirs
  scripts/          # local + SLURM launchers (incl. run_nk_sweep / slurm_nk_sweep*)
  configs/          # default, ppo_equicorr, sweep, sweep_NK(+_debug).yaml
  tests/            # pytest suite
```

## Installation

Python 3.10+.

```bash
cd online_schedule_rl
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
```

If you do not install the package, prefix commands with `PYTHONPATH=src`.

## Run the tests

```bash
pytest                      # uses pyproject pythonpath=src
# or
PYTHONPATH=src pytest -q
```

The DP test checks the dynamic program against brute-force enumeration on small
`(N, K)`; other tests check the profile formulas, environment feasibility, and
posterior normalization/concentration.

## Train PPO locally

```bash
scripts/run_train_ppo.sh configs/ppo_equicorr.yaml
# or directly:
PYTHONPATH=src python -m online_schedule_rl.train_ppo --config configs/ppo_equicorr.yaml
```

Override any config value on the command line:

```bash
PYTHONPATH=src python -m online_schedule_rl.train_ppo \
    --config configs/ppo_equicorr.yaml \
    --set K=16 --set n_obs=400 --set ppo.total_timesteps=50000
```

Outputs land in `runs/<timestamp>_ppo/`:

* `ppo_model.pt`         — trained weights
* `config.yaml`          — exact config used
* `train_episodes.csv`   — per-episode `episode_reward, A_alg, A_oracle, A_uniform, normalized_regret, rho`
* `learning_curve.csv`   — running means + PPO losses
* `train_summary.json`

## Evaluate and plot

```bash
scripts/run_eval.sh runs/<timestamp>_ppo            # eval + figures
# or directly:
PYTHONPATH=src python -m online_schedule_rl.evaluate \
    --config runs/<timestamp>_ppo/config.yaml \
    --checkpoint runs/<timestamp>_ppo/ppo_model.pt \
    --output runs/<timestamp>_ppo/eval.csv

PYTHONPATH=src python -m online_schedule_rl.plotting \
    --eval runs/<timestamp>_ppo/eval.csv \
    --curve runs/<timestamp>_ppo/learning_curve.csv \
    --outdir runs/<timestamp>_ppo/figures
```

`eval.csv` has one row per `(method, rho, seed)` with columns
`method, rho, seed, N, K, n_obs, A_alg, A_oracle, A_uniform, A_geodesic,
regret, normalized_regret, schedule`. The evaluator also prints a mean
normalized-regret summary by method.

## Large (N, K) sweep

`configs/sweep_NK.yaml` defines a multi-setting study over

```
(N, K) in {(64, 8), (64, 16), (128, 8), (128, 16), (128, 32)}
```

with a per-setting training budget that grows with the horizon `K` and the
action space `N`. For every setting and every entry of `train_seeds`, the
runner trains one PPO policy and then evaluates **PPO and all baselines** on a
`rho` grid, writing one row per evaluation episode. `configs/sweep_NK_debug.yaml`
is a tiny version (a few thousand timesteps, one seed) for smoke-testing the
whole pipeline in well under a minute.

```bash
# full sweep + figures + summary table (local)
scripts/run_nk_sweep.sh configs/sweep_NK.yaml
# smoke test the whole pipeline first:
scripts/run_nk_sweep.sh configs/sweep_NK_debug.yaml
# resume a partially-finished sweep (reuse existing checkpoints / eval CSVs):
SWEEP_ARGS="--skip-existing" scripts/run_nk_sweep.sh configs/sweep_NK.yaml
```

Run the module directly for finer control:

```bash
PYTHONPATH=src python -m online_schedule_rl.run_nk_sweep --config configs/sweep_NK.yaml
#   --skip-existing   reuse existing checkpoints / eval CSVs (resumability)
#   --eval-only       skip training; evaluate existing checkpoints
#   --baselines-only  skip training and PPO; evaluate baselines only
#   --task-index I    run a single (setting, seed) cell (for SLURM arrays)
#   --aggregate-only  concatenate per-cell CSVs into aggregate_results.csv
```

Layout under `runs/nk_sweep/`:

```
runs/nk_sweep/
  N64_K8/seed_0/   ppo_model.pt, config.yaml, learning_curve.csv,
                   train_episodes.csv, train_summary.json, eval_results.csv
  N64_K8/seed_1/   ...
  ...
  aggregate_results.csv     # one row per (method, N, K, seed, rho, episode)
  figures/                  # sweep figures + summary_table.csv
```

`aggregate_results.csv` columns: `method, N, K, N_over_K, seed, rho, episode,
A_alg, A_oracle, A_uniform, A_geodesic, regret, normalized_regret, schedule,
block_sizes`. Build the sweep figures and the per-`(N, K, method)` summary
table from it:

```bash
PYTHONPATH=src python -m online_schedule_rl.plotting \
    --aggregate runs/nk_sweep/aggregate_results.csv \
    --sweep-dir runs/nk_sweep \
    --outdir runs/nk_sweep/figures
```

Sweep figures: (A) normalized regret vs `rho` faceted by setting, (B) regret
vs the compression ratio `N/K`, (C) grouped regret bars by setting, (D) mean
`A_f` by method per setting (all methods), (E) PPO learning curves across
settings. Plus `summary_table.csv` with mean/std normalized regret and mean
objectives per `(N, K, method)`.

## SLURM jobs

Edit `--partition/--qos/--account` and `CONDA_ENV` at the top of the scripts.

```bash
sbatch scripts/slurm_train_ppo.sh configs/ppo_equicorr.yaml
sbatch scripts/slurm_sweep.sh      configs/ppo_equicorr.yaml   # job array over (K, n_obs, seed)

# (N, K) sweep — one job, all settings sequentially:
sbatch scripts/slurm_nk_sweep.sh configs/sweep_NK.yaml
# (N, K) sweep — job array, one cell per task (5 settings x 3 seeds = 15):
sbatch scripts/slurm_nk_sweep_array.sh configs/sweep_NK.yaml
# then aggregate + plot once the array finishes (see comments in the script).
```

A local sweep equivalent:

```bash
scripts/run_sweep_local.sh configs/ppo_equicorr.yaml
```

## Expected outputs

* The oracle DP attains the lowest `A_f` by construction (normalized regret 0).
* The uniform schedule sits near normalized regret 1.
* The online plug-in DP baselines (posterior-mean / Thompson / UCB) and a
  trained PPO policy should land **between** the two, improving as the
  observation budget `n_obs` grows and the posterior over `rho` sharpens.
* Figures: normalized regret vs `rho` / `K` / `n_obs`, mean `A_f` by method,
  block sizes for a representative `rho`, and the PPO learning curve.
