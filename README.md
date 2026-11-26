# Data-Driven Schedules for Masked Diffusion Models

Companion code for my bachelor thesis **"Masked Diffusion Models and Data-Driven Optimal Schedules"** (Bocconi University, 2026), building on Lavenant & Zanella (2025), *Error Bounds and Optimal Schedules for Masked Diffusions with Factorized Approximation*. Chen, Cong & Li independently studied the exact dynamic-programming formulation; the linear-time Monge result described below is my thesis contribution.

**Research question.** If revealing tokens in parallel saves model evaluations but introduces dependence error, how should a sampler allocate a fixed number of steps when the information guiding that choice must itself be estimated?

**What I contributed.** The thesis analyzes a Monte Carlo information-profile estimator and the quality of schedules chosen from its noisy output; it also proves that the exact finite-step scheduling problem has Monge structure, yielding an $O(KN)$ algorithm in theory. The experiments in this repository compare schedules using a conventional dynamic program and study online adaptation with posterior-based baselines and PPO. **The $O(KN)$ algorithm is a theoretical result, not the implementation used for these plots.**

A masked-diffusion sampler reveals a length-$N$ sequence in $K$ steps along a schedule $0 = a_0 < a_1 < \dots < a_K = N$. The quality of a schedule is governed by the **information profile** $f(i)$ of the target distribution through the factorization-error objective

$$A_f(\mathbf{a}) = \sum_{i=0}^{N-1} f(i) - \sum_{k=0}^{K-1} (a_{k+1}-a_k)\, f(a_k).$$

This repository studies how to choose the schedule, in two settings of increasing difficulty:

| Study | Setting | Methods |
| --- | --- | --- |
| [`gaussian_profiles/`](gaussian_profiles) | $f$ known (multivariate Gaussians, closed form) | asymptotic geodesic schedule vs **exact dynamic programming** |
| [`RL/online_schedule_rl/`](RL/online_schedule_rl) | $f$ unknown, observed through noise while sampling | **PPO** with masked discrete actions vs posterior-based DP baselines (Thompson, UCB, posterior mean) |

## Study 1 — Schedules when the profile is known (`gaussian_profiles/`)

For an equicorrelated Gaussian, $f(i)$ has a closed form, so schedule quality can be measured exactly. The code provides a Monte Carlo estimator of $f(i)$ (validated against the analytic profile, including a general-SPD-covariance version), an asymptotic geodesic schedule, and a backward-induction DP that computes the *exact* optimal schedule for any profile.

![Information profiles and schedule boundaries](assets/fig1_profiles_schedules.png)

*DP (blue) and the asymptotic geodesic schedule (orange) both concentrate refinement steps where $f$ rises fastest; at high correlation the DP schedule improves on the asymptotic rule in the reported settings.*

```bash
cd gaussian_profiles
pip install -r requirements.txt
python dp.py       # DP vs asymptotic geodesic vs uniform: 4 figures
python plots.py    # estimator-accuracy figures (saved to ./figures/)
```

## Study 2 — Learning the schedule online (`RL/online_schedule_rl/`)

An installable Python package (`pyproject.toml`, src layout, 78-test pytest suite). The agent must schedule *while* only seeing noisy point evaluations of the unknown profile; it maintains a grid posterior over the correlation parameter and acts through a Gymnasium environment with masked discrete actions.

![Normalized regret by setting](assets/rl_sweep_regret_by_setting.png)

*In the reported one-parameter Gaussian sweep, posterior-based DP baselines nearly match the oracle (normalized regret ≈ 0), while uniform schedules pay full regret (= 1); PPO sits in between and degrades as the horizon grows. These observations do not establish performance on arbitrary unknown profiles.*

```bash
cd RL/online_schedule_rl
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                              # 78 tests, ~5 s
scripts/run_train_ppo.sh configs/ppo_equicorr.yaml  # train PPO locally
scripts/run_nk_sweep.sh configs/sweep_NK_debug.yaml # smoke-test the full sweep (<1 min)
```

See the package's own [README](RL/online_schedule_rl/README.md) for the full mathematical setup, CLI reference, and SLURM launchers, and [`docs/methods_and_results.pdf`](RL/online_schedule_rl/docs/methods_and_results.pdf) for a write-up of methods and results.

The SLURM scripts contain `YOUR_SLURM_ACCOUNT` as a placeholder; set it to your own cluster account before submission.

## Author and license

**Matteo Colantoni** — bachelor thesis research internship, Bocconi University (2026). Released under the [MIT License](LICENSE).
