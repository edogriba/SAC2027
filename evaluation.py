import os
import numpy as np
import torch
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde

from environment.config_dp import GAMMA, RHO, THETA, F, bond_configs
from environment.scenario import Scenario, MarkovYieldCurveGenerator, DepositBetaLiabilityGenerator
from models.source.bdh_dp import batched_differentiable_rollout, evaluate_dh_agent
from dp import run_dp_rollout, evaluate_dp_agent, dp_policy_lookup
from models.utils import cara_utility, get_nelson_siegel_yield, cara_utility_torch, build_state

# =====================================================================
# Global style for Thesis
# =====================================================================
_PAPER_RC = {
    "font.family":        "DejaVu Serif",
    "font.size":          11,
    "axes.titlesize":     12,
    "axes.labelsize":     11,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
    "figure.dpi":         150,
    "axes.linewidth":     0.8,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          True,
    "grid.alpha":         0.35,
    "grid.linewidth":     0.5,
    "lines.linewidth":    1.8,
    "patch.linewidth":    0.6,
    "savefig.bbox":       "tight",
    "savefig.dpi":        300,
}

# Colorblind-safe palette (Wong 2011)
_COLORS = {
    "dh":   "#0072B2",   # blue
    "dp":   "#009E73",   # green
    "cash": "#999999",   # grey
    "liab": "#D55E00",   # vermilion
}

def _paper_ctx():
    """Return a context manager that applies the paper RC."""
    return mpl.rc_context(_PAPER_RC)

def _ce(u, gamma=GAMMA):
    """Certainty equivalent (€) of a CARA utility u = -exp(-gamma * x)."""
    u = np.asarray(u, dtype=float)
    return -np.log(np.clip(-u, 1e-300, None)) / gamma

# =====================================================================
# Core scenario & rollout helpers 
# =====================================================================

def generate_dp_comparison_scenarios(n_scenarios=1_000, seed_base=0, markov_config=None):
    markov_config = markov_config or {}
    safe_config = {k: markov_config[k] for k in ["i0_init", "i1_init", "BETA0_GRID", "BETA1_GRID", "BETA2", "P0", "P1"] if k in markov_config}
    y_list, l_list = [], []
    for i in range(n_scenarios):
        seed = seed_base + i
        y = MarkovYieldCurveGenerator.generate(markov_config["T"] * 2, seed=seed, pure_grid=True, **safe_config)
        l = DepositBetaLiabilityGenerator.generate(y, noise_std=0.0, seed=seed)
        if np.ndim(l) == 1:
            l = l[:, np.newaxis]
        y_list.append(y)
        l_list.append(l)
    return y_list, l_list

def run_dh_rollout(dh_model, y_list, l_list, markov_config):
    model_parameter = next(dh_model.parameters())
    device = model_parameter.device
    dtype = model_parameter.dtype
    maturities   = [int(cfg["maturity_months"]) for cfg in markov_config["bond_configs"]]
    coupon_dates = [cfg["coupon_dates"] for cfg in markov_config["bond_configs"]]
    # Evaluation inputs must use the policy's precision.  Checkpoints may have
    # been trained/saved in float64 even when the default PyTorch dtype is float32.
    yields_batch = torch.tensor(np.stack(y_list), dtype=dtype, device=device)
    liabs_batch  = torch.tensor(np.stack(l_list), dtype=dtype, device=device)
    
    batch_size = len(y_list)
    K = len(maturities)
    max_M = max(maturities)
    
    init_h = torch.zeros((batch_size, K, max_M), dtype=dtype, device=device)
    init_c = torch.zeros((batch_size, K, max_M), dtype=dtype, device=device)
    
    B1_0 = float(markov_config.get("B1_0", 0.0))
    if B1_0 > 0.0 and 2 in maturities:
        k_2m = maturities.index(2)
        bond_nominal = 100.0  
        units = B1_0 / bond_nominal 
        init_h[:, k_2m, 1] = units
        init_c[:, k_2m, 1] = 0.0
        
    dh_model.eval()
    with torch.no_grad():
        pv_a, penalties = batched_differentiable_rollout(
            dh_model, yields_batch, liabs_batch, markov_config["T"], maturities, coupon_dates, 100, markov_config["W0"], initial_holdings=init_h, initial_coupons=init_c
        )
        penalized_nav = pv_a + penalties
        navs = penalized_nav.cpu().numpy()
        utilities = cara_utility_torch(penalized_nav, gamma=GAMMA).cpu().numpy()
                
    return navs, utilities

def compute_metrics(arr, tail_pct=0.05):
    n_tail = max(1, int(tail_pct * len(arr)))
    return {
        "mean": arr.mean(),
        "std":  arr.std(),
        "cvar": np.sort(arr)[:n_tail].mean(),
    }


# =====================================================================
# PnL & Utilities Plots
# =====================================================================

def plot_pnl_comparison(dh_pnls, dp_pnls, dh_cvar, dp_cvar, dp_half_w=3.27, save_path="models/notebooks/saved_models/results/fig1_pnl_comparison.pdf"):
    os.makedirs("models/notebooks/saved_models/results", exist_ok=True)

    with _paper_ctx():
        fig = plt.figure(figsize=(14, 5))
        gs  = gridspec.GridSpec(1, 2, figure=fig, wspace=0.38)
        ax_kde  = fig.add_subplot(gs[0, 0])
        ax_box  = fig.add_subplot(gs[0, 1])

        pnl_data   = [("dh", dh_pnls, dh_cvar), ("dp", dp_pnls, dp_cvar)]
        model_names = {"dh": "Deep Hedging", "dp": "DP (Ground Truth)"}

        # KDE panel 
        for key, pnls, cvar in pnl_data:
            c   = _COLORS[key]
            lbl = model_names[key]
            pnls = pnls[np.isfinite(pnls)]
            
            if len(pnls) > 0 and np.std(pnls) >= 1e-5:
                try:
                    kde = gaussian_kde(pnls, bw_method="scott")
                    xs  = np.linspace(pnls.min() - 5, pnls.max() + 5, 400)
                    ax_kde.fill_between(xs, kde(xs), alpha=0.18, color=c)
                    ax_kde.plot(xs, kde(xs), color=c, lw=2, label=lbl)
                except np.linalg.LinAlgError:
                    ax_kde.axvline(np.nanmean(pnls), color=c, lw=2, label=lbl)
            else:
                ax_kde.axvline(np.nanmean(pnls), color=c, lw=2, label=lbl)
            
            ax_kde.axvline(cvar, color=c, ls="--", lw=1.5, alpha=0.85, label=f"{key.upper()} CVaR = {cvar:.1f}")

        ax_kde.set_xlabel("Terminal NAV (€)")
        ax_kde.set_ylabel("Density")
        ax_kde.set_title("(a) Terminal NAV Distribution", loc="left", fontweight="bold")
        ax_kde.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#cccccc", ncol=1)
        
        _, current_ymax = ax_kde.get_ylim()
        ax_kde.set_ylim(0, current_ymax * 1.15)

        # Box-plot panel
        box_colors  = [_COLORS[k] for k in ("dh", "dp")]
        box_data    = [dh_pnls, dp_pnls]
        tick_labels = [model_names[k] for k in ("dh", "dp")]

        bp = ax_box.boxplot(
            box_data, tick_labels=tick_labels, patch_artist=True, widths=0.45, zorder=2,
            medianprops=dict(color="#111111", linewidth=2), whiskerprops=dict(linewidth=1.2),
            capprops=dict(linewidth=1.2), flierprops=dict(marker="o", markersize=2.5, alpha=0.35, linewidth=0),
        )
        
        for patch, c in zip(bp["boxes"], box_colors):
            patch.set(facecolor=c, alpha=0.25)
            patch.set_edgecolor(c)

        for j, (key, pnls, _) in enumerate(pnl_data, start=1):
            m = pnls.mean()
            ax_box.plot(j, m, marker="D", markersize=7, color=_COLORS[key], markeredgecolor="white", markeredgewidth=1.2, zorder=10, label=f"Mean = {m:.1f}")

        # DP is now the 2nd box
        ax_box.errorbar(2, dp_pnls.mean(), yerr=dp_half_w, fmt="none", color=_COLORS["dp"], capsize=5, lw=1.5, zorder=11, label=f"Grid Resolution ±{dp_half_w:.1f} €")

        ax_box.set_ylabel("Terminal NAV (€)")
        ax_box.set_title("(b) NAV Spread", loc="left", fontweight="bold")
        ax_box.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="#cccccc")

        fig.suptitle(f"Deep Hedging vs DP: ALM Strategy Comparison (N = {len(dh_pnls):,} scenarios)", fontsize=13, fontweight="bold", y=1.01)

        plt.savefig(save_path)
        plt.show()

def plot_utility_comparison(dh_scores, dp_scores, dp_utility_half_w=None, save_path="models/notebooks/saved_models/results/fig3_utility_comparison.pdf"):
    os.makedirs("models/notebooks/saved_models/results", exist_ok=True)
    model_names = {"dh": "Deep Hedging", "dp": "DP (Ground Truth)"}
    score_data  = [("dh", dh_scores), ("dp", dp_scores)]

    with _paper_ctx():
        fig, ax = plt.subplots(figsize=(8, 5))

        for key, scores in score_data:
            c, lbl = _COLORS[key], model_names[key]
            scores = scores[np.isfinite(scores)]
            
            if len(scores) > 0 and np.std(scores) >= 1e-5:
                try:
                    kde = gaussian_kde(scores, bw_method="scott")
                    xs  = np.linspace(scores.min() - 1, scores.max() + 1, 400)
                    ax.fill_between(xs, kde(xs), alpha=0.18, color=c)
                    ax.plot(xs, kde(xs), color=c, lw=2, label=lbl)
                except:
                    ax.axvline(np.nanmean(scores), color=c, lw=2, label=lbl)
            ax.axvline(scores.mean(), color=c, ls="--", lw=1.5, alpha=0.85, label=f"{key.upper()} Mean = {scores.mean():.2f}")

        if dp_utility_half_w is not None and np.std(dp_scores) >= 1e-5:
            dp_kde = gaussian_kde(dp_scores, bw_method="scott")
            dp_xs  = np.linspace(dp_scores.min() - 1, dp_scores.max() + 1, 400)
            ax.fill_betweenx(dp_kde(dp_xs), dp_xs - dp_utility_half_w, dp_xs + dp_utility_half_w, alpha=0.25, color=_COLORS["dp"], label=f"DP Error Bound ±{dp_utility_half_w:.2f}")
            
        ax.set_xlabel("Terminal Utility Score")
        ax.set_ylabel("Density")
        ax.set_title("Terminal Utility Score Distribution", loc="left", fontweight="bold")
        ax.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#cccccc")
        plt.savefig(save_path)
        plt.show()

# =====================================================================
# Allocations Plot
# =====================================================================

def plot_allocation_comparison(dh_model, dp, markov_config, num_scenarios=3, save_path="models/notebooks/saved_models/results/fig2_allocations.pdf"):
    os.makedirs("models/notebooks/saved_models/results", exist_ok=True)
    safe_config = {k: markov_config[k] for k in ["i0_init","i1_init","BETA0_GRID","BETA1_GRID","BETA2","P0","P1"] if k in markov_config}
    scenarios = []
    
    for i in range(num_scenarios):
        y = MarkovYieldCurveGenerator.generate(markov_config["T"] * 2, seed=i, pure_grid=True, **safe_config)
        l = DepositBetaLiabilityGenerator.generate(y, noise_std=0.0, seed=i)
        scenarios.append((y, l[:, np.newaxis] if np.ndim(l) == 1 else l))
        
    k = len(markov_config["bond_configs"])
    bond_cm = plt.get_cmap("tab10")
    dh_colors = [bond_cm(i / max(k, 1)) for i in range(k)] + [_COLORS["cash"]]
    dh_labels = [cfg["bond_type"] for cfg in markov_config["bond_configs"]] + ["Cash"]
    dp_colors = [bond_cm(0), bond_cm(1), _COLORS["cash"]]
    dp_labels = ["1-Month Bond", "2-Month Bond", "Cash (residual)"]

    with _paper_ctx():
        fig, axes = plt.subplots(num_scenarios, 2, figsize=(10, 3.8 * num_scenarios), sharex=True)
        if num_scenarios == 1: axes = axes[np.newaxis, :]
        col_titles = ["Deep Hedging", "DP (Ground Truth)"]
        time_steps = np.arange(1, markov_config["T"] + 1)

        for row, (y_eval, l_eval) in enumerate(scenarios):
            liabilities = l_eval[:markov_config["T"], 0].astype(float)

            dh_acts, dh_wealth, _, _ = evaluate_dh_agent(dh_model, action_dim=k+1, max_maturity=max([cfg["maturity_months"] for cfg in markov_config["bond_configs"]]), bond_maturities=[cfg["maturity_months"] for cfg in markov_config["bond_configs"]], seed=row, markov_config=markov_config, verbose=False)
            dp_acts, dp_wealth, _, _ = evaluate_dp_agent(dp=dp, y_eval=y_eval, l_eval=l_eval, T=markov_config["T"], seed=row, verbose=False)
            
            if dp_acts.shape[1] < k + 1:
                dp_acts = np.hstack([dp_acts, np.zeros((markov_config["T"], k + 1 - dp_acts.shape[1]))])

            row_ymax = max([np.clip(acts, 0, None).sum(axis=1).max() for acts in (dh_acts, dp_acts)] + [np.max(wealth) for wealth in (dh_wealth, dp_wealth)] + [np.max(liabilities)]) * 1.12

            for col, (acts, wealth, labels, colors, model_key) in enumerate([(dh_acts, dh_wealth, dh_labels, dh_colors, "dh"), (dp_acts, dp_wealth, dp_labels, dp_colors, "dp")]):
                ax = axes[row, col]
                bottom = np.zeros(markov_config["T"])

                for i, (lbl, col_c) in enumerate(zip(labels, colors)):
                    vals = np.clip(acts[:, i], 0, None)
                    ax.bar(time_steps, vals, bottom=bottom, label=lbl, color=col_c, alpha=0.82, width=0.7, linewidth=0.3, edgecolor="white")
                    bottom += vals

                ax.step(time_steps, wealth, where="mid", color=_COLORS[model_key], lw=1.5, ls="-", alpha=0.9, label="Investable wealth", zorder=5)
                ax.step(time_steps, liabilities, where="mid", color=_COLORS["liab"], lw=1.2, ls=":", alpha=0.9, label="Liability (Lₜ)", zorder=6)
                ax.set_ylim(0, row_ymax)

                if col == 0: ax.set_ylabel(f"Scenario {row+1}\n\nAmount (€)", labelpad=4)
                if row == 0: ax.set_title(col_titles[col], fontweight="bold", pad=6)
                if row == num_scenarios - 1: ax.set_xlabel("Time step t")
                if row == 0: ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.9, edgecolor="#cccccc", ncol=1)

        fig.suptitle("Absolute Investment Allocations per Time Step (€)", fontsize=13, fontweight="bold", y=1.01)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.show()

# =====================================================================
# Main Execution Function 
# =====================================================================

def compare_all_models(dh_model, dp, n_test_scenarios=1_000, plot_action_scenarios=3, markov_config=None):
    markov_config = markov_config or {}
    print(f"\nGenerating {n_test_scenarios} DP-aligned scenarios...")
    y_list, l_list = generate_dp_comparison_scenarios(n_scenarios=n_test_scenarios, markov_config=markov_config)

    dh_res = run_dh_rollout(dh_model, y_list, l_list, markov_config)
    dp_res = run_dp_rollout(dp, y_list, l_list, markov_config["T"])

    dh_m, dp_m = compute_metrics(dh_res[0]), compute_metrics(dp_res[0])

    W_grid, B1_grid = np.atleast_1d(dp['W_GRID']), np.atleast_1d(dp['B1_GRID'])
    W0, B1_0 = float(dp.get('W0', 1000.0)), float(dp.get('B1_0', 0.0))
    wi, bi = int(np.argmin(np.abs(W_grid - W0))), int(np.argmin(np.abs(B1_grid - B1_0)))

    N0, N1 = len(np.atleast_1d(dp['BETA0_GRID'])), len(np.atleast_1d(dp['BETA1_GRID']))
    state_map = [(i0, i1) for i0 in range(N0) for i1 in range(N1)]
    yi = state_map.index((dp.get('i0_init', 2), dp.get('i1_init', 0)))

    v_lo_0, v_hi_0 = dp['V_LO'][0, wi, bi, yi], dp['V_HI'][0, wi, bi, yi]
    dp_util_error = abs(v_hi_0 - v_lo_0) / 2.0
    dp_half_w = abs(_ce(v_hi_0) - _ce(v_lo_0)) / 2.0

    if np.isnan(dp_half_w): dp_half_w = (W_grid[1] - W_grid[0]) / 2.0 

    plot_pnl_comparison(dh_res[0], dp_res[0], dh_m["cvar"], dp_m["cvar"], dp_half_w=dp_half_w)
    plot_utility_comparison(dh_res[1], dp_res[1], dp_utility_half_w=dp_util_error)
    plot_allocation_comparison(dh_model, dp, markov_config, num_scenarios=plot_action_scenarios)

    return {"dh": dh_res[0], "dp": dp_res[0], "dh_scores": dh_res[1], "dp_scores": dp_res[1]}

# =====================================================================
# Rigorous Math Helpers & Q-Plots
# =====================================================================

def compute_rigorous_q_bounds(dp, markov_config, t, W_t, B1_t, i0_t, i1_t):
    """
    Calculates on-the-fly Corner Bounds. 
    MODIFIED: Forces grid lookup even at the terminal step to expose 
    the DP grid interpolation errors.
    """
    dp_get = lambda k, d=None: getattr(dp, k, d) if not isinstance(dp, dict) else dp.get(k, d)

    W_grid  = np.atleast_1d(dp_get('W_GRID'))
    B1_grid = np.atleast_1d(dp_get('B1_GRID'))
    w_step  = W_grid[1] - W_grid[0] if len(W_grid) > 1 else 1.0
    X2_grid = np.atleast_1d(dp_get('X2_GRID', np.arange(0.0, W_grid[-1] + w_step, w_step)))

    P0 = markov_config['P0']
    P1 = markov_config['P1']
    L_ALL = dp_get('L_ALL', markov_config['L_ALL'])
    R1_M  = dp_get('R1_M', markov_config['R1_M'])
    R2_M  = dp_get('R2_M', markov_config['R2_M'])
    T_max = markov_config['T']

    N0, N1 = len(np.atleast_1d(dp_get('BETA0_GRID'))), len(np.atleast_1d(dp_get('BETA1_GRID')))
    state_map = [(i0, i1) for i0 in range(N0) for i1 in range(N1)]

    s_idx = state_map.index((i0_t, i1_t))
    L_cur = float(L_ALL[i0_t, i1_t])
    avail_cash = W_t - L_cur
    illiquid = avail_cash < 0
    investable = max(avail_cash, 0.0)

    # NO MORE TRAPDOOR: We always grab the DP value grids for the next step, 
    # even if t+1 is the terminal payout grid.
    V_LO_next = dp_get('V_LO', dp_get('V'))[t + 1]
    V_HI_next = dp_get('V_HI', dp_get('V'))[t + 1]

    trans_prob = np.zeros((N0 * N1, N0 * N1))
    for i, (i0, i1) in enumerate(state_map):
        for j, (j0, j1) in enumerate(state_map):
            trans_prob[i, j] = P0[i0, j0] * P1[i1, j1]

    r1_cur, r2_cur = R1_M[i0_t, i1_t], R2_M[i0_t, i1_t]
    
    # Using global F from your config if available, otherwise defaulting to 0
    from environment.config_dp import F, RHO, THETA
    fixed_fine = F if illiquid else 0.0

    q_lo_curve, q_hi_curve = [], []

    for x2 in X2_grid:
        if illiquid and x2 > 1e-9:
            q_lo_curve.append(np.nan); q_hi_curve.append(np.nan); continue
        if x2 > avail_cash + 1e-5:
            q_lo_curve.append(np.nan); q_hi_curve.append(np.nan); continue

        x1 = avail_cash - x2
        W_next_base = x1 * r1_cur + B1_t
        B1_next = x2 * r2_cur

        bi_lo = max(0, np.searchsorted(B1_grid, B1_next, side='right') - 1)
        bi_hi = min(len(B1_grid)-1, np.searchsorted(B1_grid, B1_next, side='left'))

        elo, ehi = 0.0, 0.0
        for s_next_idx, (i0p, i1p) in enumerate(state_map):
            prob = trans_prob[s_idx, s_next_idx]
            if prob <= 0: continue

            r1_next, L_next = R1_M[i0p, i1p], L_ALL[i0p, i1p]
            lcr = (W_next_base / r1_next) / (L_next + 1e-8)
            lcr_pen = (RHO * (1.0 - lcr) + THETA) if lcr < 1.0 else 0.0

            W_next_real = W_next_base - lcr_pen - fixed_fine

            # ALWAYS map to the grid indices, forcing the interpolation gap
            wi_lo = max(0, np.searchsorted(W_grid, W_next_real, side='right') - 1)
            wi_hi = min(len(W_grid)-1, np.searchsorted(W_grid, W_next_real, side='left'))

            elo += prob * V_LO_next[wi_lo, bi_lo, s_next_idx]
            ehi += prob * V_HI_next[wi_hi, bi_hi, s_next_idx]

        q_lo_curve.append(elo)
        q_hi_curve.append(ehi)

    return np.array(q_lo_curve), np.array(q_hi_curve), X2_grid, investable

def compute_exact_one_shot_q(markov_config, W_t, B1_t, i0_cur, i1_cur, X2_grid):
    """
    Computes the exact Q-function analytically for the final step (T=1).
    """
    import numpy as np
    
    L_ALL, R1_M, R2_M = markov_config["L_ALL"], markov_config["R1_M"], markov_config["R2_M"]
    P0, P1 = markov_config["P0"], markov_config["P1"]
    N0, N1 = markov_config["N0"], markov_config["N1"]
    state_map = [(i0, i1) for i0 in range(N0) for i1 in range(N1)]

    trans_prob = np.zeros((N0 * N1, N0 * N1))
    for s_idx, (i0, i1) in enumerate(state_map):
        for s_next_idx, (j0, j1) in enumerate(state_map):
            trans_prob[s_idx, s_next_idx] = P0[i0, j0] * P1[i1, j1]

    s_idx = state_map.index((i0_cur, i1_cur))
    current_L = L_ALL[i0_cur, i1_cur]
    avail_cash = W_t - current_L
    illiquid = avail_cash < 0
    fixed_fine_penalty = F if illiquid else 0.0

    r1_cur, r2_cur = R1_M[i0_cur, i1_cur], R2_M[i0_cur, i1_cur]
    expected_utilities = []

    for x2 in X2_grid:
        if illiquid and x2 > 1e-9: expected_utilities.append(np.nan); continue
        elif x2 > avail_cash + 1e-5: expected_utilities.append(np.nan); continue

        x1 = avail_cash - x2
        W_next_temp = x1 * r1_cur + B1_t
        B1_next = x2 * r2_cur
        expected_u = 0.0

        for s_next_idx, (i0p, i1p) in enumerate(state_map):
            prob = trans_prob[s_idx, s_next_idx]
            if prob <= 0: continue

            r1_next, L_next = R1_M[i0p, i1p], L_ALL[i0p, i1p]
            lcr = (W_next_temp / r1_next) / (L_next + 1e-8)
            lcr_penalty = (RHO * (1.0 - lcr) + THETA) if lcr < 1.0 else 0.0

            nav_terminal = W_next_temp - lcr_penalty - fixed_fine_penalty + (B1_next / r1_next) - L_next
            if nav_terminal < 0: nav_terminal -= F

            expected_u += prob * cara_utility(np.array([nav_terminal]), gamma=GAMMA).item()

        expected_utilities.append(expected_u)

    expected_utilities = np.array(expected_utilities)
    valid_mask = ~np.isnan(expected_utilities)
    best_x2 = X2_grid[np.where(valid_mask)[0][np.argmax(expected_utilities[valid_mask])]] if np.any(valid_mask) else 0.0
        
    return expected_utilities, best_x2


def plot_q_evolution_trajectory(dp, markov_config, model_dh=None, dh_bond_index=1):
    # model_dh      : optional trained DeepALMPolicyDH. When given, its chosen 2M-bond
    #                 investment is marked on each step's Q-curve next to the DP point.
    # dh_bond_index : index of the 2M bond in the policy's weight vector.
    #                 bond_configs = [1M_Bill(0), 2M_ZeroCoupon(1)], so the 2M bond is 1.

    dp_get = lambda k, d=None: getattr(dp, k, d) if not isinstance(dp, dict) else dp.get(k, d)

    T_max = markov_config.get('T', dp_get('T', 1))
    W_t = float(dp_get('W0', 1000.0))
    B1_t = float(dp_get('B1_0', 0.0))
    i0_t = int(dp_get('i0_init', 2))
    i1_t = int(dp_get('i1_init', 0))
    
    W_grid  = np.atleast_1d(dp_get('W_GRID'))
    B1_grid = np.atleast_1d(dp_get('B1_GRID'))
    N0, N1 = len(np.atleast_1d(dp_get('BETA0_GRID'))), len(np.atleast_1d(dp_get('BETA1_GRID')))
    state_map = [(i0, i1) for i0 in range(N0) for i1 in range(N1)]

    # Any failure prints a one-line warning and the plot still renders.
    dh_prev_action = None

    def _dh_query(t, W_t, B1_t, i0_t, i1_t, investable, prev_action):
        try:
            weights, _ = _dh_weights_at_state(model_dh, markov_config, t, W_t, B1_t, i0_t, i1_t, investable, prev_action)
            return weights, float(weights[0, dh_bond_index].item()) * float(investable)
        except Exception as e:
            print(f"[plot_q_evolution_trajectory] model_dh query failed at t={t}: {e}")
            return None, None
    # =============================================================================

    plt.style.use('dark_background')
    fig, axes = plt.subplots(int(np.ceil(T_max/2)), 2, figsize=(16, 5 * int(np.ceil(T_max/2))), facecolor='#0d1117')
    axes = axes.flatten()
    colors = ['#58a6ff', '#3fb950', '#d29922', '#f85149', '#a371f7', '#ff7b72']

    lam = GAMMA
    y_axis_label = "Certainty Equivalent of Q (€)" if lam is not None else "Expected Value"

    for t in range(T_max):
        ax = axes[t]
        ax.set_facecolor('#161b22')
        
        q_lo, q_hi, X2_grid, investable = compute_rigorous_q_bounds(dp, markov_config, t, W_t, B1_t, i0_t, i1_t)
        mask = np.isfinite(q_lo) & np.isfinite(q_hi)

        if np.any(mask) and investable >= 0:
            if lam is not None:
                valid_q = _ce(q_lo[mask])
                valid_q_hi = _ce(q_hi[mask])
            else:
                valid_q, valid_q_hi = q_lo[mask], q_hi[mask]
                
            valid_actions = X2_grid[mask]

            ax.plot(valid_actions, valid_q, color=colors[t % len(colors)], lw=2.5, label="$Q^{lo}$")
            if not np.array_equal(valid_q, valid_q_hi):
                ax.fill_between(valid_actions, valid_q, valid_q_hi, color=colors[t % len(colors)], alpha=0.2, label="Corner Bounds")
            
            best_x2 = np.clip(dp_policy_lookup(dp_get('PI'), W_grid, B1_grid, t, i0_t, i1_t, W_t, B1_t, state_map), 0.0, investable)
            idx_best = int(np.argmin(np.abs(valid_actions - best_x2)))
            
            ax.scatter(valid_actions[idx_best], valid_q[idx_best], color='white', edgecolors='red', s=80, zorder=5, label="DP optimal $x_2$")

            # Deep-hedging choice at this same state, marked on the Q^lo curve
            if model_dh is not None:
                weights_dh, dh_x2 = _dh_query(t, W_t, B1_t, i0_t, i1_t, investable, dh_prev_action)
                if weights_dh is not None:
                    dh_prev_action = weights_dh
                if dh_x2 is not None and np.isfinite(dh_x2):
                    dh_x2c = float(np.clip(dh_x2, 0.0, investable))
                    idx_dh = int(np.argmin(np.abs(valid_actions - dh_x2c)))
                    ax.scatter(valid_actions[idx_dh], valid_q[idx_dh], color='#00e5ff', edgecolors='black',
                               marker='D', s=90, zorder=6, label="Deep hedging $x_2$")
                    ax.axvline(valid_actions[idx_dh], color='#00e5ff', lw=1.0, ls=':', alpha=0.5, zorder=1)

            ax.set_title(f"Step t={t} | W={W_t:.0f}€ | B1={B1_t:.0f}€ | Investable: {investable:.0f}€", color='white', fontsize=11, fontweight='bold')
            ax.legend(loc='lower left', fontsize=8, facecolor='#161b22', edgecolor='#30363d', labelcolor='white')
            
            W_t = ((investable - best_x2) * markov_config['R1_M'][i0_t, i1_t]) + B1_t
            B1_t = best_x2 * markov_config['R2_M'][i0_t, i1_t]
        else:
            ax.set_title(f"Step t={t} | W={W_t:.0f}€", color='white', fontsize=11)
            ax.text(0.5, 0.5, "NO VALID ACTIONS\n(Bankruptcy)", ha='center', va='center', color='red', transform=ax.transAxes)

        ax.grid(color='#30363d', linestyle='--', alpha=0.3)
        ax.set_xlabel("Invested in 2M Bond ($x_{2,t}$ €)", color='#8b949e', fontsize=9)
        ax.set_ylabel(y_axis_label, color='#8b949e', fontsize=9)

    for t_empty in range(T_max, len(axes)):
        fig.delaxes(axes[t_empty])

    real_w0 = float(dp_get('W0', 1000.0))
    plt.suptitle(f"Rigorous Corner Bounds Evolution along Optimal Trajectory\nStarting W={real_w0:.0f}€", fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    os.makedirs("models/notebooks/saved_models/results", exist_ok=True)
    plt.savefig("models/notebooks/saved_models/results/q_trajectory_evolution.png", dpi=200, facecolor='#0d1117')
    plt.show()
    
def _dh_weights_at_state(dh_model, markov_config, t, W_t, B1_t, i0_t, i1_t, investable, prev_action=None):
    """
    Query the DH policy directly at a given DP state (W_t, B1_t, i0_t, i1_t), so its action
    lives on the same budget as the Q-curve being plotted. Same state construction as the
    one used by plot_q_evolution_trajectory (build_state with shadow cash, future cash
    profile, betas, liability). Returns (weights tensor [1, K+1], prev_action for next step).
    """
    mats = [int(bc['maturity_months']) for bc in markov_config['bond_configs']]
    max_M, K = max(mats), len(mats)
    dtype = next(dh_model.parameters()).dtype
    if prev_action is None:
        prev_action = torch.zeros(1, K + 1, dtype=dtype)

    BETA0 = np.atleast_1d(markov_config['BETA0_GRID'])
    BETA1 = np.atleast_1d(markov_config['BETA1_GRID'])
    BETA2_ = float(markov_config.get('BETA2', 0.0))
    L_ALL = np.asarray(markov_config['L_ALL'])

    betas_t     = torch.tensor([[float(BETA0[i0_t]), float(BETA1[i1_t]), BETA2_]], dtype=dtype)
    shadow_cash = torch.tensor([[float(investable)]], dtype=dtype)
    liability   = torch.tensor([[float(L_ALL[i0_t, i1_t])]], dtype=dtype)
    fcp = torch.zeros(1, max_M, dtype=dtype)
    if t >= 1:
        fcp[0, 0] = float(W_t)
    if max_M > 1:
        fcp[0, 1] = float(B1_t)

    state = build_state(shadow_cash, fcp, betas_t, liability)
    dh_model.eval()
    with torch.no_grad():
        weights = dh_model(t, state, prev_action)
    return weights.detach(), weights.detach()


def _dh_x2_at_dp_state(dh_model, markov_config, W_t, B1_t, i0_t, i1_t, investable, t=0, bond_index=1, verbose=True):
    """Euros the DH policy puts in the 2M bond at exactly the plotted DP state."""
    weights, _ = _dh_weights_at_state(dh_model, markov_config, t, W_t, B1_t, i0_t, i1_t, investable)
    w = weights[0].cpu().numpy().astype(float)
    x2 = float(w[bond_index]) * float(investable)
    if verbose:
        print(f"[DH @ DP state] t={t} | W={W_t:.2f} € | B1={B1_t:.2f} € | investable={investable:.2f} € | "
              f"weights={np.round(w * 100, 1)} % | x2={x2:.2f} €")
    return x2


def plot_q_vs_all_models_trajectory(dp, dh_model, bond_configs, markov_config, seed=0, save_path="models/notebooks/saved_models/results/fig_q_vs_all_models_t0.pdf"):

    os.makedirs("models/notebooks/saved_models/results", exist_ok=True)
    dp_get = lambda k, d=None: getattr(dp, k, d) if not isinstance(dp, dict) else dp.get(k, d)

    W_grid, B1_grid = np.atleast_1d(dp_get('W_GRID')), np.atleast_1d(dp_get('B1_GRID'))
    N0, N1 = len(np.atleast_1d(dp_get('BETA0_GRID'))), len(np.atleast_1d(dp_get('BETA1_GRID')))
    state_map = [(i0, i1) for i0 in range(N0) for i1 in range(N1)]

    W_t, B1_t = float(dp_get('W0', 1000.0)), float(dp_get('B1_0', 0.0))
    i0_t, i1_t = int(dp_get('i0_init', 2)), int(dp_get('i1_init', 0))

    q_lo, q_hi, X2_grid, investable = compute_rigorous_q_bounds(dp, markov_config, 0, W_t, B1_t, i0_t, i1_t)
    
    dp_x2 = np.clip(dp_policy_lookup(dp_get('PI'), W_grid, B1_grid, 0, i0_t, i1_t, W_t, B1_t, state_map), 0.0, investable)
    max_mat = max(c["maturity_months"] for c in bond_configs)
    b_mats = [c["maturity_months"] for c in bond_configs]
    dh_x2 = _dh_x2_at_dp_state(dh_model, markov_config, W_t, B1_t, i0_t, i1_t, investable)
    mask = np.isfinite(q_lo) & np.isfinite(q_hi)
    if not np.any(mask): 
        print(f"ATTENZIONE: Nessuna Q-Function valida (W={W_t}€, Investable={investable}€).")
        return

    lam = GAMMA
    if lam is not None:
        valid_q = _ce(q_lo[mask])
        valid_q_hi = _ce(q_hi[mask])
        y_axis_label = "Certainty Equivalent of Q (€)"
    else:
        valid_q, valid_q_hi = q_lo[mask], q_hi[mask]
        y_axis_label = "Expected Utility Value"

    valid_actions = X2_grid[mask]
    q_dp, q_dh = valid_q[int(np.argmin(np.abs(valid_actions - dp_x2)))], valid_q[int(np.argmin(np.abs(valid_actions - dh_x2)))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor='#0d1117')
    fig.suptitle(f"Rigorous Off-Grid Corner Bounds t=0 | W={W_t:.0f}€ | Investable={investable:.0f}€", color='white', fontsize=16, fontweight='bold', y=1.05)

    def style_axis(ax):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='white', labelsize=9)
        ax.grid(color='#30363d', linestyle='--', alpha=0.5)
        for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
        ax.set_xlabel("Invested into Bond 2M ($x_{2,t}$ €)", color='#8b949e', fontsize=10)
        ax.set_ylabel(y_axis_label, color='#8b949e', fontsize=10)

    def _add_markers(ax, q_dp_, q_dh_):
        ax.scatter([dp_x2], [q_dp_], color='#ffffff', s=140, zorder=6, label=f'DP: {dp_x2:.0f}€')
        ax.scatter([dh_x2], [q_dh_], color='#58a6ff', s=140, marker='D', zorder=6, label=f'DH: {dh_x2:.0f}€')

    style_axis(ax1)
    ax1.plot(valid_actions, valid_q, color='#3fb950', lw=2.5, label='$Q^{lo}$ (Robust Lower Bound)')
    if not np.array_equal(valid_q, valid_q_hi): 
        ax1.plot(valid_actions, valid_q_hi, color='#3fb950', lw=1.5, linestyle='--', alpha=0.8, label='$Q^{hi}$ (Upper Bound)')
        ax1.fill_between(valid_actions, valid_q, valid_q_hi, color='#3fb950', alpha=0.2, label='Corner Bound Corridor')
    _add_markers(ax1, q_dp, q_dh)
    ax1.set_title("1. Global Exact Bounds", color='white', pad=10)
    ax1.legend(facecolor='#161b22', labelcolor='white', edgecolor='#30363d')

    yrng = max(np.max(valid_q_hi) - np.min(valid_q), 1e-6)
    x_lims_zoom = (max(0, dp_x2 - 30), min(valid_actions[-1], dp_x2 + 30))
    y_lower_zoom, y_upper_zoom = np.min(valid_q) - yrng * 0.15, np.max(valid_q_hi) + yrng * 0.15

    style_axis(ax2)
    ax2.plot(valid_actions, valid_q, color='#3fb950', lw=2, marker='o', markersize=4, label='$Q^{lo}$')
    if not np.array_equal(valid_q, valid_q_hi):
        ax2.plot(valid_actions, valid_q_hi, color='#3fb950', lw=1.5, linestyle='--', marker='x', markersize=4, label='$Q^{hi}$')
        ax2.fill_between(valid_actions, valid_q, valid_q_hi, color='#3fb950', alpha=0.2)
    _add_markers(ax2, q_dp, q_dh)
    ax2.set(xlim=x_lims_zoom, ylim=(y_lower_zoom, y_upper_zoom), title="2. Zoom at Optimum")
    ax2.legend(facecolor='#161b22', labelcolor='white', edgecolor='#30363d')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='#0d1117')
    plt.show()

def plot_one_shot_exact_comparison(dp, dh_model, bond_configs, markov_config, seed=0, save_path="models/notebooks/saved_models/results/fig_one_shot_exact.pdf"):

    os.makedirs("models/notebooks/saved_models/results", exist_ok=True)
    dp_get = lambda k, d=None: getattr(dp, k, d) if not isinstance(dp, dict) else dp.get(k, d)

    W_grid, B1_grid = np.atleast_1d(dp_get('W_GRID')), np.atleast_1d(dp_get('B1_GRID'))
    N0, N1 = len(np.atleast_1d(dp_get('BETA0_GRID'))), len(np.atleast_1d(dp_get('BETA1_GRID')))
    state_map = [(i0, i1) for i0 in range(N0) for i1 in range(N1)]

    W_t, B1_t = float(dp_get('W0', 1000.0)), float(dp_get('B1_0', 0.0))
    i0_t, i1_t = int(dp_get('i0_init', 2)), int(dp_get('i1_init', 0))

    q_lo, q_hi, X2_grid, investable = compute_rigorous_q_bounds(dp, markov_config, 0, W_t, B1_t, i0_t, i1_t)
    
    dp_x2 = np.clip(dp_policy_lookup(dp_get('PI'), W_grid, B1_grid, 0, i0_t, i1_t, W_t, B1_t, state_map), 0.0, investable)
    dh_x2 = _dh_x2_at_dp_state(dh_model, markov_config, W_t, B1_t, i0_t, i1_t, investable)

    exact_u_curve, exact_x2 = compute_exact_one_shot_q(markov_config, W_t, B1_t, i0_t, i1_t, X2_grid)

    mask = np.isfinite(q_lo) & np.isfinite(q_hi) & np.isfinite(exact_u_curve)
    if not np.any(mask): return

    lam = GAMMA
    if lam is not None:
        valid_q = _ce(q_lo[mask])
        valid_q_hi = _ce(q_hi[mask])
        valid_exact_q = _ce(exact_u_curve[mask])
        y_axis_label = "Certainty Equivalent of Q (€)"
    else:
        valid_q, valid_q_hi, valid_exact_q = q_lo[mask], q_hi[mask], exact_u_curve[mask]
        y_axis_label = "Expected Utility Value"

    valid_actions = X2_grid[mask]
    q_exact_val = valid_exact_q[int(np.argmin(np.abs(valid_actions - exact_x2)))]
    q_dp, q_dh = valid_q[int(np.argmin(np.abs(valid_actions - dp_x2)))], valid_q[int(np.argmin(np.abs(valid_actions - dh_x2)))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), facecolor='#0d1117')
    fig.suptitle(f"Exact Validation T=1 vs Rigorous Bounds | W={W_t:.0f}€ | Investable={investable:.0f}€", color='white', fontsize=15, fontweight='bold', y=1.02)

    def style_axis(ax):
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='white')
        ax.grid(color='#30363d', linestyle='--', alpha=0.5)
        for spine in ax.spines.values(): spine.set_edgecolor('#30363d')
        ax.set_xlabel("Invested into Bond 2M ($x_{2,t}$ €)", color='#8b949e', fontsize=10)
        ax.set_ylabel(y_axis_label, color='#8b949e', fontsize=10)

    style_axis(ax1)
    ax1.plot(valid_actions, valid_q, color='#3fb950', lw=2.5, label='$Q^{lo}$ (Lower Bound)')
    ax1.plot(valid_actions, valid_exact_q, color='#ff3333', lw=2, linestyle=':', label='Exact Analytic Curve')
    if not np.array_equal(valid_q, valid_q_hi): 
        ax1.plot(valid_actions, valid_q_hi, color='#3fb950', lw=1.5, linestyle='--', alpha=0.8, label='$Q^{hi}$ (Upper Bound)')
        ax1.fill_between(valid_actions, valid_q, valid_q_hi, color='#3fb950', alpha=0.2, label='Corner Bound Corridor')
    
    ax1.scatter([exact_x2], [q_exact_val], color='#ff3333', marker='X', s=160, zorder=6, label='Exact Optimum')
    #ax1.scatter([dp_x2], [q_dp], color='#ffffff', s=100, zorder=5, label='DP Action')
    ax1.scatter([dh_x2], [q_dh], color='#58a6ff', marker='D', s=100, zorder=5, label='DH Action')
    ax1.set_title("1. Global View", color='white', pad=10)
    ax1.legend(facecolor='#161b22', labelcolor='white', edgecolor='#30363d')

    # ---- 2. Zoom: window covers exact optimum and DH action, y-range from the visible points only
    x_lo = max(valid_actions[0],  min(exact_x2, dh_x2) - 30)
    x_hi = min(valid_actions[-1], max(exact_x2, dh_x2) + 30)
    in_win = (valid_actions >= x_lo) & (valid_actions <= x_hi)
    if not np.any(in_win):
        in_win = np.ones_like(valid_actions, dtype=bool)
    y_vals = np.concatenate([valid_q[in_win], valid_q_hi[in_win], valid_exact_q[in_win]])
    y_min, y_max = np.min(y_vals), np.max(y_vals)
    pad = max(y_max - y_min, 1e-6) * 0.15

    style_axis(ax2)
    ax2.plot(valid_actions, valid_q, color='#3fb950', lw=2, marker='o', markersize=4, label='$Q^{lo}$')
    ax2.plot(valid_actions, valid_exact_q, color='#ff3333', lw=2, linestyle=':', label='Exact Analytic Curve')
    if not np.array_equal(valid_q, valid_q_hi):
        ax2.plot(valid_actions, valid_q_hi, color='#3fb950', lw=1.5, linestyle='--', marker='x', markersize=4, label='$Q^{hi}$')
        ax2.fill_between(valid_actions, valid_q, valid_q_hi, color='#3fb950', alpha=0.2)
    ax2.scatter([exact_x2], [q_exact_val], color='#ff3333', marker='X', s=160, zorder=6, label='Exact Optimum')
    ax2.scatter([dh_x2], [q_dh], color='#58a6ff', marker='D', s=100, zorder=5, label='DH Action')
    ax2.set_xlim(x_lo, x_hi)
    ax2.set_ylim(y_min - pad, y_max + pad)
    ax2.set_title("2. Zoom at Optimum", color='white', pad=10)
    ax2.legend(facecolor='#161b22', labelcolor='white', edgecolor='#30363d')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='#0d1117')
    plt.show()