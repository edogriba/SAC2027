# DeepRL-for-ALM

## Repository layout

| Path | Purpose |
| --- | --- |
| `environment/` | ALM environment, bonds, scenario generators, and experiment configuration. |
| `environment/config.py` | Main experiment parameters: horizon, bond universe, yield grids/transitions, liabilities, penalties, and DP grid sizes. |
| `models/source/` | Implementations of SAC/PPO/A2C helpers, deep hedging, the hybrid actor–critic and static benchmarks. |
| `models/optimize_baselines.py` | Optuna tuning for PPO, A2C, and SAC. |
| `models/optimize_dh.py` | Optuna tuning for the differentiable deep-hedging policy. |
| `models/optimize_pnn.py` | Optuna tuning for the hybrid policy-network actor–critic. |
| `models/run_ablation.py` | Proposed-model ablations. |
| `dp.py` | Grid-based robust DP benchmark and policy export. |
| `evaluation.py` | Rollout, comparison, and paper-quality plotting utilities. |
| `comparison.ipynb`, `models/notebooks/` | Exploratory training and comparison notebooks. |

## Setup

Use Python 3.10+ and create an isolated environment from the project root:

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```
## Configuration

All core experiment choices live in [`environment/config.py`](environment/config.py):

- `VERSION` selects the `2Y` (24 monthly steps) or longer-horizon bond universe.
- `bond_configs` defines available bond maturities and coupon schedules.
- `BETA0_GRID`, `BETA1_GRID`, `P0_MATRIX`, and `P1_MATRIX` define the Markov yield-curve process.
- `INITIAL_CASH`, `ALPHA`, and `BETA_DEPOSIT` control the initial balance sheet and liability process.
- `RHO`, `THETA`, and `F` specify liquidity/default penalties.
- `N_W` and `N_B1` control the DP state-grid resolution.

The default environment is created with `DeepALMEnv(markov_config=markov_config)`. It exposes a Gymnasium dictionary observation containing cash, bond holdings, Nelson–Siegel parameters, liabilities and coupon states. Actions allocate between cash and the available bond types.

## Running experiments

Run commands from the repository root so imports resolve consistently.

### Dynamic-programming benchmark

```bash
python dp.py alm_base donotshowfigs
```

This solves the bounded DP recursion and writes the policy and value arrays to `models/notebooks/saved_models/dp_ns_solution_bounded.pkl`.

> **Memory warning:** DP stores several arrays with dimensions proportional to `T × N_W × N_B1 × (N0 × N1) × N_X2`. The default `N_W = N_B1 = 350` is memory-intensive.
### Tune reinforcement-learning baselines

```bash
python models/optimize_baselines.py
```

The script tunes PPO, A2C, and SAC with Optuna. Its trial count, training budget, evaluation episodes, and selected target metric are defined near the top of the file.
### Tune the hybrid actor–critic

```bash
python models/optimize_pnn.py
```

This tunes the proposed hybrid policy-network actor–critic. The default configuration evaluates each candidate over multiple seeds.

### Tune differentiable deep hedging

```bash
python models/optimize_dh.py
```

This trains a time-specific differentiable allocation policy and tunes its hyperparameters with Optuna. It uses a large generated-scenario set by default; reduce `NUM_SCENARIOS`, `TRIAL_EPOCHS`, and `N_TRIALS` for an initial check.

### Run ablations

```bash
python models/run_ablation.py
```

The ablation suite compares the full hybrid model against Gaussian-policy, no-time, no-previous-action, and no-entropy variants. Its model registry and training settings are in `models/run_ablation.py`.

## Evaluation and figures

[`evaluation.py`](evaluation.py) provides functions to compare a trained deep-hedging model, a trained SAC model, and a DP solution on shared scenarios:

```python
from evaluation import compare_all_models
from environment.config import markov_config

results = compare_all_models(
    dh_model=dh_model,
    sac_model=sac_model,
    dp=dp_solution,
    n_test_scenarios=1_000,
    plot_action_scenarios=3,
    markov_config=markov_config,
)
```

It produces terminal-NAV, utility, and allocation-comparison figures in `models/notebooks/saved_models/results/`. Run the DP benchmark before loading or comparing its policy. The notebooks contain examples of training, loading models, and calling these utilities.

## Outputs

Generated artifacts are written to directories created at runtime:

- `models/notebooks/saved_models/` — DP policy/value pickle and any manually saved learned models;
- `models/notebooks/saved_models/fig/` — DP Q-function plots;
- `models/notebooks/saved_models/results/` — evaluation plots.