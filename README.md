# Data-Driven Schedules for Masked Diffusion Models

Companion code for my bachelor thesis **"Masked Diffusion Models and Data-Driven Optimal Schedules"** (Bocconi University, 2026), building on Lavenant & Zanella (2025), *Error Bounds and Optimal Schedules for Masked Diffusions with Factorized Approximation*.

A masked-diffusion sampler reveals a length-$N$ sequence in $K$ steps along a schedule $0 = a_0 < a_1 < \dots < a_K = N$. The quality of a schedule is governed by the **information profile** $f(i)$ of the target distribution through the factorization-error objective

$$A_f(\mathbf{a}) = \sum_{i=0}^{N-1} f(i) - \sum_{k=0}^{K-1} (a_{k+1}-a_k)\, f(a_k).$$

This repository studies how to choose the schedule, in two settings of increasing difficulty:

| Study | Setting | Methods |
| --- | --- | --- |
| [`gaussian_profiles/`](gaussian_profiles) | $f$ known (multivariate Gaussians, closed form) | geodesic schedule of Eq. (19) vs **exact dynamic programming** |
| [`RL/online_schedule_rl/`](RL/online_schedule_rl) | $f$ unknown, observed through noise while sampling | **PPO** with masked discrete actions vs posterior-based DP baselines (Thompson, UCB, posterior mean) |

## Study 1 — Schedules when the profile is known (`gaussian_profiles/`)

For an equicorrelated Gaussian, $f(i)$ has a closed form, so schedule quality can be measured exactly. The code provides a Monte Carlo estimator of $f(i)$ (validated against the analytic profile, including a general-SPD-covariance version), the geodesic schedule of Eq. (19), and a backward-induction DP that computes the *exact* optimal schedule for any profile.

![Information profiles and schedule boundaries](assets/fig1_profiles_schedules.png)

*DP (blue) and Eq. (19) (orange) both concentrate refinement steps where $f$ rises fastest; at high correlation the DP schedule strictly improves on the asymptotic Eq. (19) rule.*

```bash
cd gaussian_profiles
pip install -r requirements.txt
python dp.py       # DP vs Eq.(19) vs uniform: 4 figures
python plots.py    # estimator-accuracy figures (saved to ./figures/)
```

## Study 2 — Learning the schedule online (`RL/online_schedule_rl/`)

An installable Python package (`pyproject.toml`, src layout, 78-test pytest suite). The agent must schedule *while* only seeing noisy point evaluations of the unknown profile; it maintains a grid posterior over the correlation parameter and acts through a Gymnasium environment with masked discrete actions.

![Normalized regret by setting](assets/rl_sweep_regret_by_setting.png)

*Across $(N, K)$ settings, posterior-based DP baselines nearly match the oracle (normalized regret ≈ 0), while uniform schedules pay full regret (= 1); PPO sits in between and degrades as the horizon grows.*

```bash
cd RL/online_schedule_rl
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                              # 78 tests, ~5 s
scripts/run_train_ppo.sh configs/ppo_equicorr.yaml  # train PPO locally
scripts/run_nk_sweep.sh configs/sweep_NK_debug.yaml # smoke-test the full sweep (<1 min)
```

See the package's own [README](RL/online_schedule_rl/README.md) for the full mathematical setup, CLI reference, and SLURM launchers, and [`docs/methods_and_results.pdf`](RL/online_schedule_rl/docs/methods_and_results.pdf) for a write-up of methods and results.

## Related work

A third companion project (in a separate repository, `ARMs-vs-MDMs`) tests the same schedule theory at scale on CIFAR-10 with a VQ-VAE tokenizer, comparing autoregressive models against masked diffusion models under uniform, cosine, and Eq. (19) schedules.

## Author and license

**Matteo Colantoni** — bachelor thesis research internship, Bocconi University (2026). Released under the [MIT License](LICENSE).
