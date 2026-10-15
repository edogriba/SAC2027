import numpy as np
import torch

PRECISION = torch.float64 # valid for deep hedging only

LAMBDA = 0.1

RHO = 0

THETA = 5.0

F = 0.0

BETA0_GRID = np.array([0.06, 0.06, 0.06, 0.07, 0.07])
BETA1_GRID = np.array([-0.08, -0.08, -0.08])


N0, N1 = len(BETA0_GRID), len(BETA1_GRID)
BETA2 = 0.0

P0_MATRIX = np.array([
    [0.80, 0.20, 0.00, 0.00, 0.00], 
    [0.20, 0.60, 0.20, 0.00, 0.00], 
    [0.45, 0.05, 0.00, 0.05, 0.45],  # State 2 forces a dilemma
    [0.00, 0.00, 0.20, 0.60, 0.20], 
    [0.00, 0.00, 0.00, 0.20, 0.80], 
])


P1_MATRIX = np.array([
    [0.50, 0.35, 0.15],
    [0.30, 0.40, 0.30],
    [0.15, 0.35, 0.50],
])

I0_INIT = 2  
I1_INIT = 0  

bond_configs = [
    {'bond_type': '1M_Bill', 'nominal_value': 100,
     'maturity_months': 1, 'coupon_dates': [1]},
    {'bond_type': '2M_ZeroCoupon', 'nominal_value': 100,
     'maturity_months': 2, 'coupon_dates': [2]},
]

GAMMA = 0.05
T = 1
INITIAL_CASH = 95.0
B1_0 = 0.0
ALPHA = 15.0
BETA_DEPOSIT = 300.0

N_W, N_B1, N_X2 = 350, 350, 350
W_GRID  = np.linspace(-0.25 * (INITIAL_CASH + B1_0), (INITIAL_CASH + B1_0 - ALPHA), N_W)
B1_GRID = np.linspace(0.0, int(np.round(INITIAL_CASH)), N_B1)

# NELSON-SIEGEL PARAMETERS
TAU1   = 1.0 / 12.0
TAU2   = 2.0 / 12.0

def get_nelson_siegel_yield(tau_years, beta, lmbda=LAMBDA):
    tau_years = np.asarray(tau_years, dtype=float)
    x = tau_years / lmbda
    small = np.abs(x) < 1e-10

    f1 = np.empty_like(x)
    f2 = np.empty_like(x)

    f1[small] = 1.0
    f2[small] = 0.0

    exp_term = np.exp(-x[~small])
    f1[~small] = (1.0 - exp_term) / x[~small]
    f2[~small] = f1[~small] - exp_term

    yield_rate = beta[0] + beta[1] * f1 + beta[2] * f2
    return yield_rate

# PRECOMPUTED MATRICES
Y1M   = np.array([[get_nelson_siegel_yield(TAU1, [BETA0_GRID[i0], BETA1_GRID[i1], BETA2]) for i1 in range(N1)] for i0 in range(N0)])
Y2M   = np.array([[get_nelson_siegel_yield(TAU2, [BETA0_GRID[i0], BETA1_GRID[i1], BETA2]) for i1 in range(N1)] for i0 in range(N0)])

R1_M  = 1.0 + Y1M / 12.0
R2_M  = 1.0 + Y2M * 2 / 12.0

L_ALL = ALPHA + BETA_DEPOSIT * Y1M

# ALM SETUP 
markov_config = {
    "i0_init": I0_INIT,
    "i1_init": I1_INIT,
    "BETA0_GRID": BETA0_GRID,
    "BETA1_GRID": BETA1_GRID,
    "BETA2": BETA2,
    "P0": P0_MATRIX,
    "P1": P1_MATRIX,
    "LAMBDA": LAMBDA,
    "T": T,
    "W0": INITIAL_CASH,
    "yield_1m": Y1M,
    "yield_2m": Y2M,
    "L_ALL": L_ALL,
    "N_W": N_W,
    "N_B1": N_B1,
    "N_X2": N_X2,
    "W_GRID": W_GRID,
    "B1_GRID": B1_GRID,
    "B1_0": B1_0,
    "R1_M": R1_M,
    "R2_M": R2_M,
    "bond_configs": bond_configs,
    "N0": N0,
    "N1": N1,
    "b1_issuance_yield": Y2M[I0_INIT, I1_INIT],
    "GAMMA": GAMMA
}