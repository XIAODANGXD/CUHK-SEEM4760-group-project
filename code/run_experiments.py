"""
Master Experiment Runner for SEEM4760/ESTR4512 Project 7: Thompson Sampling
Toy Problem Edition: Online Dynamic Pricing (Weighted Beta-Bernoulli Bandit)

Generates 6 publication-quality figures and quantitative summary tables:
1. fig1_posterior_intuition.png       : Tutorial Fig. 2.2 + Probability Matching comparison
2. fig2_ch3_action_probs.png          : Tutorial Fig. 3.1 exact reproduction (10,000 sims)
3. fig3_ch3_regret_benchmark.png      : Tutorial Fig. 3.2(a)(b) + Cumulative Regret (10,000 sims)
4. fig4_dynamic_pricing_main.png      : Core Toy Problem - Online Dynamic Pricing (K=5 prices)
5. fig5_pricing_prior_sensitivity.png : Extension A - Market Research Prior vs Uniform Prior (Sec. 6.1)
6. fig6_pricing_nonstationary.png     : Extension B - Peak-Season Demand Shift (Sec. 6.3, Eq. 6.1)

Usage:
    python code/run_experiments.py
"""

from __future__ import annotations
import os
import tempfile
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_seem4760"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from algorithms import (
    BernGreedy,
    BernTS,
    EpsilonGreedy,
    ExploreThenCommit,
    NonstationaryBernTS,
    PricingUCB1,
    run_simulation,
)
from bandit_env import VectorizedBernoulliBandit

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 12.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def exp0_posterior_intuition(seed_seq: np.random.SeedSequence) -> dict:
    """Reproduce Tutorial Figure 2.2 and verify exact Probability Matching odds."""
    rng = np.random.default_rng(seed_seq)
    params = [(601, 401), (401, 601), (2, 3)]
    labels = [
        "Action 1: Beta(601, 401)\n(mean=0.60, high conf.)",
        "Action 2: Beta(401, 601)\n(mean=0.40, high conf.)",
        "Action 3: Beta(2, 3)\n(mean=0.40, uncertain)",
    ]
    colors = ["#2563EB", "#16A34A", "#DC2626"]

    n_mc = 500_000
    samples = np.column_stack([rng.beta(a, b, size=n_mc) for a, b in params])
    ts_probs = np.bincount(np.argmax(samples, axis=1), minlength=3) / n_mc

    greedy_probs = np.array([1.0, 0.0, 0.0])
    eps = 0.10
    eps_greedy_probs = np.array([1.0 - eps + eps / 3.0, eps / 3.0, eps / 3.0])

    x = np.linspace(0.0, 1.0, 1000)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    ax = axes[0]
    for (a, b), lbl, col in zip(params, labels, colors):
        y = beta_dist.pdf(x, a, b)
        ax.plot(x, y, label=lbl, color=col, linewidth=2.2)
        ax.fill_between(x, y, alpha=0.12, color=col)
    ax.set_title("(a) Posterior Beta Densities (Tutorial Fig. 2.2)")
    ax.set_xlabel(r"Mean Reward $\theta_k$")
    ax.set_ylabel("Probability Density")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 31.0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9.0)

    ax2 = axes[1]
    arm_names = ["Action 1\n(Best known)", "Action 2\n(Clearly poor)", "Action 3\n(Uncertain)"]
    x_pos = np.arange(3)
    width = 0.25

    bars1 = ax2.bar(x_pos - width, greedy_probs, width, label="Greedy", color="#64748B")
    bars2 = ax2.bar(x_pos, eps_greedy_probs, width, label="0.10-Greedy", color="#F59E0B")
    bars3 = ax2.bar(x_pos + width, ts_probs, width, label="Thompson Sampling", color="#DC2626")

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.8,
            )

    ax2.set_title("(b) Next-Step Selection Probability Comparison")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(arm_names)
    ax2.set_ylabel("Selection Probability")
    ax2.set_ylim(0.0, 1.12)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_posterior_intuition.png", bbox_inches="tight")
    plt.close(fig)

    return {"ts_probs_fig2_2": ts_probs.tolist()}


def exp1_ch3_reproduction(seed_seq: np.random.SeedSequence, n_sims: int = 10_000, T: int = 1_000) -> list[dict]:
    """Reproduce Tutorial Chapter 3 Benchmarks (Figures 3.1, 3.2a, 3.2b)."""
    summary_rows = []
    K = 3
    t_axis = np.arange(1, T + 1)
    ss_fixed_g, ss_fixed_ts, ss_rand_env, ss_rand_g, ss_rand_ts = seed_seq.spawn(5)

    # Fixed theta = (0.9, 0.8, 0.7)
    theta_fixed = np.tile(np.array([0.9, 0.8, 0.7]), (n_sims, 1))
    env_fixed = VectorizedBernoulliBandit(theta_fixed)

    rng_fg = np.random.default_rng(ss_fixed_g)
    greedy_fixed = run_simulation(env_fixed, BernGreedy(n_sims, K, rng_fg), T, rng_fg, track_action_probs=True)
    rng_fts = np.random.default_rng(ss_fixed_ts)
    ts_fixed = run_simulation(env_fixed, BernTS(n_sims, K, rng_fts), T, rng_fts, track_action_probs=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), sharey=True)
    arm_colors = ["#DC2626", "#2563EB", "#16A34A"]
    arm_labels = [r"Action 1 ($\theta_1 = 0.9$)", r"Action 2 ($\theta_2 = 0.8$)", r"Action 3 ($\theta_3 = 0.7$)"]

    for ax, res, title in zip(
        axes,
        [greedy_fixed, ts_fixed],
        ["(a) Greedy Algorithm (BernGreedy)", "(b) Thompson Sampling (BernTS)"],
    ):
        for k in range(K):
            ax.plot(t_axis, res.action_probs[:, k], label=arm_labels[k], color=arm_colors[k], linewidth=2.0)
        ax.set_title(title)
        ax.set_xlabel("Time Period (t)")
        ax.set_xlim(0, T)
        ax.set_ylim(0.0, 1.02)
        ax.legend(loc="center right", frameon=True, framealpha=0.92)
    axes[0].set_ylabel("Action Selection Probability")
    fig.suptitle(r"Reproduction of Tutorial Fig. 3.1: $\theta = (0.9, 0.8, 0.7)$, 10,000 Simulations", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ch3_action_probs.png", bbox_inches="tight")
    plt.close(fig)

    # Random theta ~ Uniform[0, 1]^3
    rng_env = np.random.default_rng(ss_rand_env)
    theta_rand = rng_env.uniform(0.0, 1.0, size=(n_sims, K))
    env_rand = VectorizedBernoulliBandit(theta_rand)

    rng_rg = np.random.default_rng(ss_rand_g)
    greedy_rand = run_simulation(env_rand, BernGreedy(n_sims, K, rng_rg), T, rng_rg)
    rng_rts = np.random.default_rng(ss_rand_ts)
    ts_rand = run_simulation(env_rand, BernTS(n_sims, K, rng_rts), T, rng_rts)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    ax = axes[0]
    ax.plot(t_axis, greedy_fixed.per_period_regret, label="Greedy", color="#2563EB", linewidth=2.0)
    ax.plot(t_axis, ts_fixed.per_period_regret, label="Thompson Sampling", color="#DC2626", linewidth=2.0)
    ax.set_title(r"(a) Per-Period Regret: Fixed $\theta=(0.9,0.8,0.7)$")
    ax.set_xlabel("Time Period (t)")
    ax.set_ylabel("Per-Period Regret")
    ax.set_xlim(0, T)
    ax.set_ylim(0, 0.25)
    ax.legend(frameon=True, framealpha=0.92)

    ax = axes[1]
    ax.plot(t_axis, greedy_rand.per_period_regret, label="Greedy", color="#2563EB", linewidth=2.0)
    ax.plot(t_axis, ts_rand.per_period_regret, label="Thompson Sampling", color="#DC2626", linewidth=2.0)
    ax.set_title(r"(b) Per-Period Regret: Random $\theta \sim U[0,1]^3$")
    ax.set_xlabel("Time Period (t)")
    ax.set_ylabel("Per-Period Regret")
    ax.set_xlim(0, T)
    ax.set_ylim(0, 0.25)
    ax.legend(frameon=True, framealpha=0.92)

    ax = axes[2]
    ax.plot(t_axis, greedy_fixed.cumulative_regret, label="Greedy (Fixed θ)", color="#2563EB", linestyle="-", linewidth=2.0)
    ax.plot(t_axis, greedy_rand.cumulative_regret, label="Greedy (Random θ)", color="#60A5FA", linestyle="--", linewidth=2.0)
    ax.plot(t_axis, ts_fixed.cumulative_regret, label="TS (Fixed θ)", color="#DC2626", linestyle="-", linewidth=2.0)
    ax.plot(t_axis, ts_rand.cumulative_regret, label="TS (Random θ)", color="#F87171", linestyle="--", linewidth=2.0)
    ax.set_title("(c) Expected Cumulative Regret")
    ax.set_xlabel("Time Period (t)")
    ax.set_ylabel("Cumulative Regret")
    ax.set_xlim(0, T)
    ax.legend(frameon=True, framealpha=0.92)

    fig.suptitle("Reproduction of Tutorial Fig. 3.2 & Cumulative Regret (10,000 Simulations)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ch3_regret_benchmark.png", bbox_inches="tight")
    plt.close(fig)

    for setting, res in [
        ("Exp1a_Ch3_Fixed_0.9_0.8_0.7", greedy_fixed),
        ("Exp1a_Ch3_Fixed_0.9_0.8_0.7", ts_fixed),
        ("Exp1b_Ch3_Random_Uniform3", greedy_rand),
        ("Exp1b_Ch3_Random_Uniform3", ts_rand),
    ]:
        summary_rows.append({
            "Experiment": setting,
            "Algorithm": res.name,
            "Unit": "Successes",
            "K": K,
            "T": T,
            "Simulations": n_sims,
            "CumRegret_Final": round(float(res.cumulative_regret[-1]), 2),
            "CumRegret_SD": round(float(res.cumulative_regret_std[-1]), 2),
            "PerPeriodRegret_Final": round(float(res.per_period_regret[-1]), 4),
            "OptimalArmProb_Final": round(float(res.optimal_action_prob[-1]), 4),
        })
    return summary_rows


def exp2_dynamic_pricing_main(seed_seq: np.random.SeedSequence, n_sims: int = 3_000, T: int = 2_000) -> list[dict]:
    """
    Core Toy Problem: Online Dynamic Pricing with K = 5 Candidate Prices.
    Candidate prices:   p     = [$10,  $15,   $20,   $25,   $30]
    True demand curve:  theta = [0.85, 0.70,  0.58,  0.42,  0.22]
    Expected revenue:   p*th  = [$8.50, $10.50, $11.60*, $10.50, $6.60]  (Optimal: $20)
    """
    summary_rows = []
    prices = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
    theta_vec = np.array([0.85, 0.70, 0.58, 0.42, 0.22])
    K = len(prices)

    theta = np.tile(theta_vec, (n_sims, 1))
    env = VectorizedBernoulliBandit(theta, prices=prices)
    t_axis = np.arange(1, T + 1)

    agent_specs = [
        (lambda r: BernGreedy(n_sims, K, r, prices=prices, name="Greedy Pricing"), "#64748B", "-"),
        (lambda r: EpsilonGreedy(n_sims, K, r, prices=prices, epsilon=0.10, name="0.10-Greedy"), "#F59E0B", "--"),
        (lambda r: EpsilonGreedy(n_sims, K, r, prices=prices, epsilon=0.05, name="0.05-Greedy"), "#D97706", "-."),
        (lambda r: ExploreThenCommit(n_sims, K, r, prices=prices, pulls_per_arm=60, name="A/B Price Test (ETC, m=60)"), "#8B5CF6", ":"),
        (lambda r: PricingUCB1(n_sims, K, r, prices=prices, c=float(np.sqrt(2.0)), name="Pricing UCB1 (c=√2)"), "#2563EB", "-"),
        (lambda r: PricingUCB1(n_sims, K, r, prices=prices, c=0.5, name="Pricing UCB1-tuned (c=0.5)"), "#06B6D4", "--"),
        (lambda r: BernTS(n_sims, K, r, prices=prices, name="Pricing Thompson Sampling"), "#DC2626", "-"),
    ]
    sub_seeds = seed_seq.spawn(len(agent_specs))

    results = []
    for (builder, col, ls), ss in zip(agent_specs, sub_seeds):
        rng_i = np.random.default_rng(ss)
        res = run_simulation(env, builder(rng_i), T, rng_i)
        results.append((res, col, ls))
        summary_rows.append({
            "Experiment": "Exp2_DynamicPricing_K5",
            "Algorithm": res.name,
            "Unit": "USD ($)",
            "K": K,
            "T": T,
            "Simulations": n_sims,
            "CumRegret_Final": round(float(res.cumulative_regret[-1]), 2),
            "CumRegret_SD": round(float(res.cumulative_regret_std[-1]), 2),
            "PerPeriodRegret_Final": round(float(res.per_period_regret[-1]), 4),
            "OptimalArmProb_Final": round(float(res.optimal_action_prob[-1]), 4),
        })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel (a): Per-Customer Revenue Loss ($)
    ax = axes[0]
    for res, col, ls in results:
        lw = 2.6 if "Thompson" in res.name else 1.8
        ax.plot(t_axis, res.per_period_regret, label=res.name, color=col, linestyle=ls, linewidth=lw)
    ax.set_title("(a) Per-Customer Revenue Loss ($)")
    ax.set_xlabel("Customer Arrivals (t)")
    ax.set_ylabel("Per-Period Regret ($ / customer)")
    ax.set_xlim(0, T)
    ax.set_ylim(0, 5.2)

    # Panel (b): Cumulative Lost Revenue ($)
    ax = axes[1]
    for res, col, ls in results:
        lw = 2.6 if "Thompson" in res.name else 1.8
        ax.plot(t_axis, res.cumulative_regret, label=res.name, color=col, linestyle=ls, linewidth=lw)
    ax.set_title("(b) Cumulative Revenue Loss ($)")
    ax.set_xlabel("Customer Arrivals (t)")
    ax.set_ylabel("Expected Cumulative Regret ($)")
    ax.set_xlim(0, T)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.5)

    # Panel (c): Probability of Offering Optimal Price ($20)
    ax = axes[2]
    for res, col, ls in results:
        lw = 2.6 if "Thompson" in res.name else 1.8
        ax.plot(t_axis, res.optimal_action_prob, label=res.name, color=col, linestyle=ls, linewidth=lw)
    ax.set_title("(c) Probability of Offering Optimal Price ($20)")
    ax.set_xlabel("Customer Arrivals (t)")
    ax.set_ylabel("P(Offer $20)")
    ax.set_xlim(0, T)
    ax.set_ylim(0.0, 1.02)

    fig.suptitle(
        r"Core Toy Problem: Online Dynamic Pricing ($p=[\$10,\$15,\$20,\$25,\$30]$, $\theta=[0.85,0.70,0.58,0.42,0.22]$, 3,000 Sims)",
        y=1.02,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_dynamic_pricing_main.png", bbox_inches="tight")
    plt.close(fig)

    return summary_rows


def exp3a_pricing_prior_sensitivity(seed_seq: np.random.SeedSequence, n_sims: int = 5_000, T: int = 1_000) -> list[dict]:
    """
    Extension A: Value of Market Research Prior in Dynamic Pricing (Tutorial Sec. 6.1).
    Across 5,000 simulated product launches, true purchase probabilities follow a
    downward-sloping prior reflecting the Law of Demand:
      p=$10: Beta(8, 2)   (mean 0.80)
      p=$15: Beta(7, 3)   (mean 0.70)
      p=$20: Beta(5.5,4.5)(mean 0.55)
      p=$25: Beta(4, 6)   (mean 0.40)
      p=$30: Beta(2, 8)   (mean 0.20)
    Compares Coherent Market-Prior TS vs Uniform-Prior TS vs Pricing UCB1 vs A/B Test.
    """
    summary_rows = []
    prices = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
    K = len(prices)
    alpha_mkt = np.array([8.0, 7.0, 5.5, 4.0, 2.0])
    beta_mkt = np.array([2.0, 3.0, 4.5, 6.0, 8.0])

    agent_specs = [
        (lambda r: BernTS(n_sims, K, r, prices=prices, alpha0=alpha_mkt, beta0=beta_mkt, name="Coherent TS (Market Prior)"), "#DC2626", "-"),
        (lambda r: BernTS(n_sims, K, r, prices=prices, alpha0=1.0, beta0=1.0, name="Uniform-Prior TS (Beta(1,1))"), "#2563EB", "-"),
        (lambda r: ExploreThenCommit(n_sims, K, r, prices=prices, pulls_per_arm=40, name="A/B Price Test (ETC, m=40)"), "#8B5CF6", ":"),
        (lambda r: PricingUCB1(n_sims, K, r, prices=prices, c=float(np.sqrt(2.0)), name="Pricing UCB1 (No Prior)"), "#16A34A", "--"),
    ]
    sub_seeds = seed_seq.spawn(1 + len(agent_specs))
    rng_env = np.random.default_rng(sub_seeds[0])

    theta = np.column_stack([rng_env.beta(a, b, size=n_sims) for a, b in zip(alpha_mkt, beta_mkt)])
    env = VectorizedBernoulliBandit(theta, prices=prices)
    t_axis = np.arange(1, T + 1)

    results = []
    for (builder, col, ls), ss in zip(agent_specs, sub_seeds[1:]):
        rng_i = np.random.default_rng(ss)
        res = run_simulation(env, builder(rng_i), T, rng_i)
        results.append((res, col, ls))
        summary_rows.append({
            "Experiment": "Exp3a_Pricing_Prior_Sensitivity",
            "Algorithm": res.name,
            "Unit": "USD ($)",
            "K": K,
            "T": T,
            "Simulations": n_sims,
            "CumRegret_Final": round(float(res.cumulative_regret[-1]), 2),
            "CumRegret_SD": round(float(res.cumulative_regret_std[-1]), 2),
            "PerPeriodRegret_Final": round(float(res.per_period_regret[-1]), 4),
            "OptimalArmProb_Final": round(float(res.optimal_action_prob[-1]), 4),
        })

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    ax = axes[0]
    for res, col, ls in results:
        lw = 2.4 if "Coherent" in res.name else 2.0
        ax.plot(t_axis, res.per_period_regret, label=res.name, color=col, linestyle=ls, linewidth=lw)
    ax.set_title("(a) Per-Customer Revenue Loss ($)")
    ax.set_xlabel("Customer Arrivals (t)")
    ax.set_ylabel("Per-Period Regret ($ / customer)")
    ax.set_xlim(0, T)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    ax = axes[1]
    for res, col, ls in results:
        lw = 2.4 if "Coherent" in res.name else 2.0
        ax.plot(t_axis, res.cumulative_regret, label=res.name, color=col, linestyle=ls, linewidth=lw)
    ax.set_title("(b) Cumulative Revenue Loss ($)")
    ax.set_xlabel("Customer Arrivals (t)")
    ax.set_ylabel("Expected Cumulative Regret ($)")
    ax.set_xlim(0, T)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Extension A (Tutorial Sec. 6.1): Value of Market-Research Demand Prior (5,000 Product Launches)",
        y=1.02,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_pricing_prior_sensitivity.png", bbox_inches="tight")
    plt.close(fig)

    return summary_rows


def exp3b_pricing_nonstationary(seed_seq: np.random.SeedSequence, n_sims: int = 2_000, T: int = 1_500) -> list[dict]:
    """
    Extension B: Peak-Season Demand Shift in Dynamic Pricing (Tutorial Sec. 6.3, Eq. 6.1).
    Prices: p = [$10, $15, $20, $25, $30]
    - Off-Peak (t <= 500): theta = [0.85, 0.70, 0.58, 0.42, 0.22] -> Optimal = $20 ($11.60)
    - Peak     (t >  500): theta = [0.95, 0.88, 0.78, 0.66, 0.58] -> Optimal = $30 ($17.40)
    Compares Stationary TS vs Nonstationary TS (gamma=0.005, 0.01, 0.03) vs 0.10-Greedy.
    """
    summary_rows = []
    prices = np.array([10.0, 15.0, 20.0, 25.0, 30.0])
    K = len(prices)
    theta_off = np.tile(np.array([0.85, 0.70, 0.58, 0.42, 0.22]), (n_sims, 1))
    theta_peak = np.tile(np.array([0.95, 0.88, 0.78, 0.66, 0.58]), (n_sims, 1))
    shift_t = 500

    def demand_schedule(t: int, base: np.ndarray) -> np.ndarray:
        return base if t <= shift_t else theta_peak

    env = VectorizedBernoulliBandit(theta_off, prices=prices, theta_schedule=demand_schedule)
    t_axis = np.arange(1, T + 1)

    agent_specs = [
        (lambda r: BernTS(n_sims, K, r, prices=prices, name="Stationary Pricing TS (γ=0)"), "#2563EB", "-"),
        (lambda r: NonstationaryBernTS(n_sims, K, r, prices=prices, gamma=0.005, name="Nonstationary Pricing TS (γ=0.005)"), "#8B5CF6", ":"),
        (lambda r: NonstationaryBernTS(n_sims, K, r, prices=prices, gamma=0.01, name="Nonstationary Pricing TS (γ=0.01)"), "#DC2626", "-"),
        (lambda r: NonstationaryBernTS(n_sims, K, r, prices=prices, gamma=0.03, name="Nonstationary Pricing TS (γ=0.03)"), "#16A34A", "--"),
        (lambda r: EpsilonGreedy(n_sims, K, r, prices=prices, epsilon=0.10, name="0.10-Greedy Pricing"), "#F59E0B", "-."),
    ]
    sub_seeds = seed_seq.spawn(len(agent_specs))

    results = []
    for (builder, col, ls), ss in zip(agent_specs, sub_seeds):
        rng_i = np.random.default_rng(ss)
        res = run_simulation(env, builder(rng_i), T, rng_i)
        results.append((res, col, ls))
        summary_rows.append({
            "Experiment": "Exp3b_Pricing_PeakSeason_Shift",
            "Algorithm": res.name,
            "Unit": "USD ($)",
            "K": K,
            "T": T,
            "Simulations": n_sims,
            "CumRegret_Final": round(float(res.cumulative_regret[-1]), 2),
            "CumRegret_SD": round(float(res.cumulative_regret_std[-1]), 2),
            "PerPeriodRegret_Final": round(float(res.per_period_regret[-1]), 4),
            "OptimalArmProb_Final": round(float(res.optimal_action_prob[-1]), 4),
        })

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))

    for ax_idx, (metric_attr, ylabel, title) in enumerate([
        ("per_period_regret", "Per-Period Regret ($ / customer)", "(a) Per-Customer Revenue Loss Under Demand Surge"),
        ("cumulative_regret", "Expected Cumulative Regret ($)", "(b) Cumulative Revenue Loss Under Demand Surge"),
    ]):
        ax = axes[ax_idx]
        for res, col, ls in results:
            lw = 2.4 if "Nonstationary" in res.name else 2.0
            ax.plot(t_axis, getattr(res, metric_attr), label=res.name, color=col, linestyle=ls, linewidth=lw)
        ax.axvline(shift_t, color="#334155", linestyle=":", linewidth=1.7, label="Peak Season Starts (t=500)" if ax_idx == 0 else None)
        ax.set_title(title)
        ax.set_xlabel("Customer Arrivals (t)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, T)
        ax.legend(loc="upper right" if ax_idx == 0 else "upper left", frameon=True, framealpha=0.92, fontsize=8.8)

    fig.suptitle(
        r"Extension B (Tutorial Sec. 6.3): Peak-Season Demand Surge — Optimal Price Shifts $\$20 \to \$30$ at $t=500$",
        y=1.02,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_pricing_nonstationary.png", bbox_inches="tight")
    plt.close(fig)

    return summary_rows


def main() -> None:
    t0 = time.perf_counter()
    root_ss = np.random.SeedSequence(4760)
    ss_exp0, ss_exp1, ss_exp2, ss_exp3a, ss_exp3b = root_ss.spawn(5)

    print("Running Exp 0: Posterior Intuition & Probability Matching (Tutorial Fig. 2.2)...")
    exp0_info = exp0_posterior_intuition(ss_exp0)
    print(f"  -> TS selection probs (Fig 2.2): {[round(p, 4) for p in exp0_info['ts_probs_fig2_2']]}")

    all_rows = []

    print("Running Exp 1: Tutorial Ch. 3 Benchmark Reproduction (Fig. 3.1 & 3.2)...")
    all_rows.extend(exp1_ch3_reproduction(ss_exp1, n_sims=10_000, T=1_000))

    print("Running Exp 2: Core Toy Problem - Online Dynamic Pricing (K=5 prices)...")
    all_rows.extend(exp2_dynamic_pricing_main(ss_exp2, n_sims=3_000, T=2_000))

    print("Running Exp 3a: Extension A - Market Research Prior Sensitivity (Sec. 6.1)...")
    all_rows.extend(exp3a_pricing_prior_sensitivity(ss_exp3a, n_sims=5_000, T=1_000))

    print("Running Exp 3b: Extension B - Peak-Season Demand Shift (Sec. 6.3)...")
    all_rows.extend(exp3b_pricing_nonstationary(ss_exp3b, n_sims=2_000, T=1_500))

    df = pd.DataFrame(all_rows)
    csv_path = FIG_DIR / "summary_metrics.csv"
    df.to_csv(csv_path, index=False)

    md_path = FIG_DIR / "experiment_summary.md"
    try:
        md_table = df.to_markdown(index=False)
    except ImportError:
        headers = list(df.columns)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(row[c]) for c in headers) + " |")
        md_table = "\n".join(lines)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# SEEM4760 Project 7: Dynamic Pricing Simulation Results Summary\n\n")
        f.write("- **Random Seed**: `4760`\n")
        f.write(
            f"- **Tutorial Fig. 2.2 Probability Matching Check**: "
            f"`P(Action 1) = {exp0_info['ts_probs_fig2_2'][0]:.4f}`, "
            f"`P(Action 2) = {exp0_info['ts_probs_fig2_2'][1]:.4f}`, "
            f"`P(Action 3) = {exp0_info['ts_probs_fig2_2'][2]:.4f}` "
            f"(Tutorial reports ≈ 0.82, 0.00, 0.18)\n\n"
        )
        f.write("## Quantitative Metrics Table\n\n")
        f.write(md_table)
        f.write("\n")

    elapsed = time.perf_counter() - t0
    print(f"\nAll Dynamic Pricing experiments completed in {elapsed:.2f}s!")
    print(f"Figures saved to: {FIG_DIR}")
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
