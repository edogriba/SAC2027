import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from types import SimpleNamespace

from environment.bond import Bond
from models.utils import get_nelson_siegel_yield_batched, build_state
from environment.scenario import DepositBetaLiabilityGenerator, MarkovYieldCurveGenerator
from environment.config_dp import GAMMA, RHO, F, THETA


torch.set_default_dtype(torch.float64)

# Softplus + Normalization Layer
class SoftplusNormalize(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        x = torch.nn.functional.softplus(x) + self.eps
        return x / x.sum(dim=-1, keepdim=True)


# Multiple Architecture Layer (Buehler's Classical Approach)
class DeepALMPolicyDH(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, T: int, hidden_dim: int = 64):
        super().__init__()
        self.T = T
        # Independent neural network for each time step
        self.monthly_policies = nn.ModuleList([
            nn.Sequential(
                nn.Linear(state_dim + action_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, action_dim),
                SoftplusNormalize()
            )
            for _ in range(T)
        ])

    def forward(self, t, state, prev_action):
        # Index the specific network for time t
        x = torch.cat([state, prev_action], dim=-1)
        return self.monthly_policies[t](x)
    
    def save(self, path: str):
        torch.save({
            "model_state_dict": self.state_dict(),
            "T": self.T
        }, path)

    def load(self, path: str, map_location=None, evaluation=False):
        checkpoint = torch.load(path, map_location=map_location)
        self.load_state_dict(checkpoint["model_state_dict"])
        self.T = checkpoint.get("T", self.T)
        if evaluation:
            self.eval()  


# Standard CARA Utility
def cara_utility_torch(v: torch.Tensor, gamma: float = GAMMA, scale: float = 1.0) -> torch.Tensor:
    """
    Constant Absolute Risk Aversion (CARA) utility function in PyTorch.
    Used for standardized evaluation scoring.
    """
    exponent = torch.clamp(-gamma * (v / scale), max=20.0)
    return -torch.exp(exponent)


# Training Utility (OCE Utility)
class OCEUtilityExp(nn.Module):
    def __init__(self, gamma: float = GAMMA):
        super().__init__()
        self.gamma = gamma
        # The trainable 'y' intercept parameter
        self.y = nn.Parameter(torch.tensor(0.0))

    def forward(self, X):
        gains = X + self.y
        inf = X.min().detach() # Robustness stabilization
        u = (1.0 - torch.exp(-self.gamma * (gains - inf))) / self.gamma - self.y + inf
        return -u.mean() # Return negative mean because PyTorch minimizes


# --- 5. ROLLOUT LOGIC ---
def batched_differentiable_rollout(
    model: torch.nn.Module, yields_batch: torch.Tensor, liabilities_batch: torch.Tensor,
    T: int, bond_maturities: list, bond_coupon_dates: list, bond_nominal: float = 100.0,
    initial_cash: float = 1000.0, initial_holdings: torch.Tensor = None, initial_coupons: torch.Tensor = None
):
    device = yields_batch.device
    batch_size = yields_batch.shape[0]
    K, max_M = len(bond_maturities), max(bond_maturities)

    cash = torch.full((batch_size, 1), initial_cash, device=device)
    holdings = initial_holdings.to(device).clone() if initial_holdings is not None else torch.zeros(batch_size, K, max_M, device=device)
    coupons = initial_coupons.to(device).clone() if initial_coupons is not None else torch.zeros(batch_size, K, max_M, device=device)

    prev_action = torch.zeros(batch_size, K + 1, device=device) 
    cumulative_penalty = torch.zeros(batch_size, 1, device=device) 

    for t in range(T):
        betas_t = yields_batch[:, t]                 
        liability_due = liabilities_batch[:, t]      

        inflows = torch.zeros(batch_size, 1, device=device)
        for k, M in enumerate(bond_maturities):
            coupon_dates_k = bond_coupon_dates[k]
            coupons_per_year_k = len(coupon_dates_k) * 12.0 / M
            inflows += holdings[:, k, 0:1] * bond_nominal
            for c in coupon_dates_k:
                slot_c = M - c  
                if 0 <= slot_c < max_M:
                    coupon_per_unit = bond_nominal * coupons[:, k, slot_c:slot_c+1] / coupons_per_year_k
                    inflows += holdings[:, k, slot_c:slot_c+1] * coupon_per_unit

        cash = cash + inflows - liability_due
        y_1m_current = get_nelson_siegel_yield_batched(1.0 / 12.0, betas_t)
        r1_current = 1.0 + y_1m_current * (1.0 / 12.0)
        cash = torch.where(cash < 0, cash * r1_current, cash)
        
        investable = torch.relu(cash) 
        cash = cash - torch.where(cash < 0, torch.tensor(float(F), device=device), torch.tensor(0.0, device=device))
        future_cash_projection = torch.zeros(batch_size, max_M, device=device)

        for k, M in enumerate(bond_maturities):
            coupon_dates_k = bond_coupon_dates[k]
            coupons_per_year_k = len(coupon_dates_k) * 12.0 / M if M > 0 else 0
            for m in range(1, max_M):          
                units = holdings[:, k, m]
                if units.abs().sum() == 0: continue
                tau_face, issuance_yield = m, coupons[:, k, m]
                y_face = get_nelson_siegel_yield_batched(float(tau_face) / 12.0, betas_t)
                df_face = (1.0 / (1.0 + y_face * (tau_face / 12.0))).squeeze(-1)
                future_cash_projection[:, tau_face - 1] += units * bond_nominal * df_face
                for c in coupon_dates_k:
                    if c > M - m:                   
                        tau_c = c - (M - m)         
                        coupon_cash_per_unit = bond_nominal * issuance_yield / coupons_per_year_k
                        y_c = get_nelson_siegel_yield_batched(float(tau_c) / 12.0, betas_t)
                        df_c = (1.0 / (1.0 + y_c * (tau_c / 12.0))).squeeze(-1)
                        future_cash_projection[:, tau_c - 1] += units * coupon_cash_per_unit * df_c

        norm_cash = cash / initial_cash
        norm_future_cash = future_cash_projection / initial_cash
        norm_liability = liability_due.view(-1, 1) / initial_cash
        
        state = build_state(norm_cash, norm_future_cash, betas_t, norm_liability)
        weights = model(t, state, prev_action)

        new_holdings, new_coupons = torch.zeros_like(holdings), torch.zeros_like(coupons)
        new_holdings[:, :, :-1], new_coupons[:, :, :-1] = holdings[:, :, 1:], coupons[:, :, 1:]

        for k, M in enumerate(bond_maturities):
            amount_k = weights[:, k:k+1] * investable
            issuance_yield = get_nelson_siegel_yield_batched(float(M) / 12.0, betas_t)
            new_holdings[:, k, M-1:M] += amount_k / bond_nominal
            new_coupons[:, k, M-1:M] = issuance_yield

        bond_spend = investable - (weights[:, K:K+1] * investable)
        cash, holdings, coupons, prev_action = cash - bond_spend, new_holdings, new_coupons, weights

        y_1m = get_nelson_siegel_yield_batched(1.0 / 12.0, betas_t)
        df_1m = 1.0 / (1.0 + y_1m * (1.0 / 12.0))
        hqla = cash.clone()
        for k in range(K):
            coupon_dates_k = bond_coupon_dates[k]
            months_per_pmt_k = coupon_dates_k[0] if len(coupon_dates_k) == 1 else coupon_dates_k[1] - coupon_dates_k[0]
            coupon_k = coupons[:, k, 0:1] * bond_nominal * (months_per_pmt_k / 12.0)
            hqla += holdings[:, k, 0:1] * (bond_nominal + coupon_k) * df_1m

        next_liability = liabilities_batch[:, t + 1].view(-1, 1) if t + 1 < liabilities_batch.shape[1] else torch.zeros_like(liability_due).view(-1, 1)
        lcr = hqla / (next_liability + 1e-8)
        cash -= torch.where(lcr < 1.0, (1.0 - lcr) * RHO + float(THETA), 0.0)

    # Terminal Value Calculation
    last_betas = yields_batch[:, T]
    inflows_t = torch.zeros(batch_size, 1, device=device)
    for k, M in enumerate(bond_maturities):
        coupon_dates_k = bond_coupon_dates[k]
        coupons_per_year_k = len(coupon_dates_k) * 12.0 / M if M > 0 else 0
        inflows_t += holdings[:, k, 0:1] * bond_nominal
        for c in coupon_dates_k:
            slot_c = M - c  
            if 0 <= slot_c < max_M:
                inflows_t += holdings[:, k, slot_c:slot_c+1] * (bond_nominal * coupons[:, k, slot_c:slot_c+1] / coupons_per_year_k)

    terminal_value = cash + inflows_t - liabilities_batch[:, T].view(-1, 1)
    new_holdings, new_coupons = torch.zeros_like(holdings), torch.zeros_like(coupons)
    new_holdings[:, :, :-1], new_coupons[:, :, :-1] = holdings[:, :, 1:], coupons[:, :, 1:]
    holdings, coupons = new_holdings, new_coupons

    for k, M in enumerate(bond_maturities):
        coupon_dates_k = bond_coupon_dates[k]
        coupons_per_year_k = len(coupon_dates_k) * 12.0 / M if M > 0 else 0
        for m in range(max_M):
            units = holdings[:, k, m]
            if units.abs().sum() == 0: continue
            tau_face, issuance_yield = m + 1, coupons[:, k, m]
            y_face = get_nelson_siegel_yield_batched(float(tau_face) / 12.0, last_betas)
            terminal_value += (units * bond_nominal).unsqueeze(-1) * (1.0 / (1.0 + y_face * (tau_face / 12.0)))
            for c in coupon_dates_k:
                if c > M - m - 1:              
                    tau_c = c - (M - m - 1)    
                    y_c = get_nelson_siegel_yield_batched(float(tau_c) / 12.0, last_betas)
                    terminal_value += (units * bond_nominal * issuance_yield / coupons_per_year_k).unsqueeze(-1) * (1.0 / (1.0 + y_c * (tau_c / 12.0)))
    
    terminal_value = terminal_value - torch.where(terminal_value < 0, torch.tensor(float(F), device=device), torch.tensor(0.0, device=device))
    return terminal_value.squeeze(-1), cumulative_penalty.squeeze(-1)


# --- 6. MINI-BATCH TRAINING LOOP ---
def train_deep_hedging(model, epochs=150, batch_size=512, total_paths=10000, lr=5e-3, markov_config=None):
    T = markov_config["T"]
    bond_configs = markov_config["bond_configs"]
    bond_maturities = [int(cfg["maturity_months"]) for cfg in bond_configs]
    bond_coupon_dates = [Bond(**cfg).coupon_dates for cfg in bond_configs]
    
    safe_config = {k: markov_config[k] for k in ["i0_init", "i1_init", "BETA0_GRID", "BETA1_GRID", "BETA2", "P0", "P1"] if k in markov_config}

    # 1. Pre-generate Dataset for the Epochs
    print(f"Generating {total_paths} paths for training...")
    y_list, l_list = [], []
    for i in range(total_paths):
        y_path = MarkovYieldCurveGenerator.generate(T * 2, seed=i, pure_grid=True, **safe_config)
        l_path = DepositBetaLiabilityGenerator.generate(y_path, noise_std=0.0, seed=i)
        y_list.append(y_path)
        l_list.append(l_path)

    yields_tensor = torch.tensor(np.stack(y_list), dtype=torch.float32)
    liabs_tensor = torch.tensor(np.stack(l_list), dtype=torch.float32)

    dataset = TensorDataset(yields_tensor, liabs_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 2. Setup Optimizer and OCE Criterion
    criterion = OCEUtilityExp(gamma=GAMMA)
    optimizer = torch.optim.Adam(list(model.parameters()) + list(criterion.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    
    model.train()
    for epoch in range(epochs):
        epoch_losses = []
        epoch_navs = []
        epoch_grad_norms = []

        # 3. Iterate through Mini-Batches
        for yields_batch, liabs_batch in dataloader:
            # Handle Initial Holdings configuration
            init_h, init_c = None, None
            b1_grid = markov_config.get("B1_GRID", None)
            k_2m = next((k for k, M in enumerate(bond_maturities) if M == 2), None)
            if b1_grid is not None and k_2m is not None:
                b1_samples = torch.tensor(np.random.choice(b1_grid, size=yields_batch.shape[0]), dtype=torch.float32)
                betas_0 = yields_batch[:, 0]
                iy_2m = get_nelson_siegel_yield_batched(2.0 / 12.0, betas_0).squeeze(-1)
                effective_face = b1_samples / (1.0 + iy_2m * (2.0 / 12.0))
                init_h = torch.zeros(yields_batch.shape[0], len(bond_maturities), max(bond_maturities))
                init_c = torch.zeros_like(init_h)
                init_h[:, k_2m, 1] = effective_face / 100.0
                init_c[:, k_2m, 1] = iy_2m

            # Rollout
            terminal_assets, penalties = batched_differentiable_rollout(
                model, yields_batch, liabs_batch, T, bond_maturities, bond_coupon_dates, 
                100, markov_config["W0"], initial_holdings=init_h, initial_coupons=init_c
            )
            penalized_nav = terminal_assets + penalties 
            
            # Optimize using OCE Utility
            loss = criterion(penalized_nav)
            
            optimizer.zero_grad()
            loss.backward()
            
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.detach().data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            
            optimizer.step()

            epoch_losses.append(loss.item())
            epoch_navs.append(penalized_nav.mean().item())
            epoch_grad_norms.append(total_norm)

        scheduler.step()

        if epoch % 5 == 0:
            print(f"Epoch {epoch:4d} | Loss: {np.mean(epoch_losses):.4f} | "
                  f"Mean NAV: {np.mean(epoch_navs):.2f} € | "
                  f"Grad Norm: {np.mean(epoch_grad_norms):.4f} | "
                  f"OCE 'y': {criterion.y.item():.4f}")
    return model


# --- 7. EVALUATION ---
def evaluate_dh_agent(model, action_dim, max_maturity, bond_maturities, seed=0, markov_config=None, b1_issuance_yield=None, verbose=False):
    if verbose: print(f"\n--- Evaluating Agent (seed={seed}) ---")
    
    markov_config = markov_config or {}
    safe_config = {k: markov_config[k] for k in ["i0_init", "i1_init", "BETA0_GRID", "BETA1_GRID", "BETA2", "P0", "P1"] if k in markov_config}
    bond_configs = markov_config["bond_configs"]
    initial_cash = markov_config["W0"]
    T = markov_config["T"]
    B1_0 = markov_config["B1_0"]

    y_eval = MarkovYieldCurveGenerator.generate(T * 2, seed=seed, pure_grid=True, **safe_config)
    l_eval = DepositBetaLiabilityGenerator.generate(y_eval, noise_std=0.0, seed=seed)
    
    bond_objects  = [SimpleNamespace(**cfg) for cfg in bond_configs]
    yields_t      = torch.as_tensor(y_eval, dtype=torch.float32).unsqueeze(0)
    liabs_t       = torch.as_tensor(l_eval, dtype=torch.float32).unsqueeze(0)
    K = len(bond_configs)

    shadow_cash      = torch.full((1, 1), initial_cash)
    prev_action      = torch.zeros(1, action_dim)            
    n_slots          = T + max_maturity + 1
    scheduled_cash   = [torch.zeros(1, 1) for _ in range(n_slots)]
    actions_history = []
    wealth_history  = []
    
    k_2m = next((k for k, M in enumerate(bond_maturities) if M == 2), None)
    if B1_0 > 0.0 and k_2m is not None:
        if b1_issuance_yield is None:
            betas_t0          = yields_t[:, 0]
            b1_issuance_yield = get_nelson_siegel_yield_batched(2.0 / 12.0, betas_t0).item()
        
        scheduled_cash[1] += torch.tensor([[B1_0]])
    
    holdings_matrix = np.zeros((K, max_maturity))
    if B1_0 > 0.0 and k_2m is not None:
        r2_at_issuance = 1.0 + b1_issuance_yield * (2.0 / 12.0)
        effective_face = B1_0 / r2_at_issuance
        holdings_matrix[k_2m, 0] = float(effective_face) 
    
    model.eval()
    with torch.no_grad():
        for t in range(T):
            if t > 0:
                new_holdings = np.zeros_like(holdings_matrix)
                new_holdings[:, :-1] = holdings_matrix[:, 1:]
                holdings_matrix = new_holdings
            
            betas_t       = yields_t[:, t]
            l_t           = liabs_t[:, t].view(1, -1)
            liability_due = l_t[0, 0].item()
            inflows     = scheduled_cash[t].item()
            shadow_cash = shadow_cash + scheduled_cash[t]

            shadow_cash = shadow_cash - l_t[:, 0:1]
            y_1m_current = get_nelson_siegel_yield_batched(1.0 / 12.0, betas_t)
            r1_current = 1.0 + y_1m_current * (1.0 / 12.0)
            shadow_cash = torch.where(shadow_cash < 0, shadow_cash * r1_current, shadow_cash)
            
            investable  = torch.relu(shadow_cash)
            if shadow_cash.item() < 0:
                shadow_cash = shadow_cash - F

            wealth_history.append(investable.item())
            
            future_cash_list = []
            for s in range(1, max_maturity + 1):
                cf = scheduled_cash[t + s] if (t + s) < n_slots else torch.zeros(1, 1)
                y_s = get_nelson_siegel_yield_batched(float(s) / 12.0, betas_t)
                df_s = 1.0 / (1.0 + y_s * (s / 12.0))
                future_cash_list.append(cf * df_s)
            future_cash_tensor = torch.cat(future_cash_list, dim=1)

            norm_shadow_cash = shadow_cash / initial_cash
            norm_future_cash = future_cash_tensor / initial_cash
            norm_l_t = l_t / initial_cash

            state = build_state(norm_shadow_cash, norm_future_cash, betas_t, norm_l_t)
            
            weights = model(t, state, prev_action)
            bond_abs = np.array([weights[0, k].item() * investable.item() for k in range(K)])
            cash_abs = weights[0, K].item() * investable.item()
            actions_history.append(np.append(bond_abs, cash_abs))

            for k in range(K):
                tau_k          = int(bond_maturities[k])
                coupon_dates_k = bond_configs[k]['coupon_dates']
                n_coupons_k    = len(coupon_dates_k)
                coupons_per_year_k = n_coupons_k * 12.0 / tau_k if tau_k > 0 else 0
                amount_k       = (weights[0, k] * investable[0, 0]) 
                issuance_yield_k = get_nelson_siegel_yield_batched(tau_k / 12.0, betas_t).item()

                face = amount_k.item()
                coupon_cash = amount_k.item() * issuance_yield_k / coupons_per_year_k if coupons_per_year_k > 0 else 0

                if t + tau_k < n_slots: scheduled_cash[t + tau_k] += torch.tensor([[face]])
                for c in coupon_dates_k:
                    if t + c < n_slots: scheduled_cash[t + c] += torch.tensor([[coupon_cash]])

                col_idx = int(tau_k) - 1
                if 0 <= col_idx < max_maturity: holdings_matrix[k, col_idx] += amount_k.item() 

            bond_spend  = investable - (weights[:, K:K+1] * investable)
            shadow_cash = shadow_cash - bond_spend
            prev_action = weights 
            
            y_1m = get_nelson_siegel_yield_batched(1.0 / 12.0, betas_t).item()
            df_1m = 1.0 / (1.0 + y_1m * (1.0 / 12.0))
            hqla = shadow_cash.item() + scheduled_cash[t + 1].item() * df_1m
            next_l = liabs_t[:, t + 1].item() if t + 1 < liabs_t.shape[1] else 0.0
            lcr = hqla / (next_l + 1e-8)
            
            lcr_penalty = (max(0.0, 1.0 - lcr) * RHO + THETA) if lcr < 1.0 else 0.0
            shadow_cash = shadow_cash - lcr_penalty          

    if verbose: print("\n" + "="*60 + "\nTERMINAL MARK-TO-MARKET\n" + "="*60)

    terminal_cash = shadow_cash.clone().item()
    last_betas = yields_t[:, T]

    for future_t in range(T, n_slots):
        cf = scheduled_cash[future_t].item()
        if cf <= 0.001: continue
        tau_remaining = future_t - T
        if tau_remaining == 0:
            terminal_cash += cf
        else:
            y_res = get_nelson_siegel_yield_batched(tau_remaining / 12.0, last_betas).item()
            terminal_cash += cf * (1.0 / (1.0 + y_res * (tau_remaining / 12.0)))

    final_nav_euros = terminal_cash - liabs_t[:, T].item()
    if final_nav_euros < 0: final_nav_euros -= F
    
    # We use CARA standard expected utility for evaluating the true score here, rather than OCE
    final_agent_score = cara_utility_torch(torch.tensor([final_nav_euros])).item()

    if verbose:
        print(f"\nTerminal NAV (Mark-to-Market): {final_nav_euros:.2f} €")
        print(f"Final Agent Score (Utility)  : {final_agent_score:.4f}")
    
    return np.array(actions_history), np.array(wealth_history), final_nav_euros, final_agent_score