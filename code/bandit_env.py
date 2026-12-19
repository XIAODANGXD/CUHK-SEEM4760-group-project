"""
Weighted Bernoulli Multi-Armed Bandit Environments for Online Dynamic Pricing.

Course: SEEM4760/ESTR4512 Stochastic Models for Decision Analytics
Project 7: Thompson Sampling (Toy Problem: Online Dynamic Pricing)
Reference: Russo et al. (2018), "A Tutorial on Thompson Sampling"
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np


@dataclass
class SimulationResult:
    """Container for aggregated Monte Carlo simulation metrics."""
    name: str
    per_period_regret: np.ndarray        # shape (T,)
    cumulative_regret: np.ndarray        # shape (T,)
    cumulative_regret_std: np.ndarray    # shape (T,)
    optimal_action_prob: np.ndarray      # shape (T,)
    action_probs: Optional[np.ndarray]   # shape (T, K) if tracked


class VectorizedBernoulliBandit:
    """
    Vectorized K-armed (Weighted) Bernoulli Bandit across `n_sims` independent runs.

    - Standard Bernoulli Bandit (Tutorial Ch. 3): set `prices=None` (defaults to ones).
    - Online Dynamic Pricing: pass `prices = [p_1, ..., p_K]`.
      When price p_k is offered:
        * Customer buys y_t ~ Bernoulli(theta_{t, k}) in {0, 1}
        * Realized revenue r_t = p_k * y_t
        * Expected revenue = p_k * theta_{t, k}
        * Expected per-period regret = max_j (p_j * theta_{t, j}) - p_k * theta_{t, k}
    """

    def __init__(
        self,
        theta: np.ndarray,
        prices: Optional[np.ndarray] = None,
        theta_schedule: Optional[Callable[[int, np.ndarray], np.ndarray]] = None,
    ) -> None:
        theta = np.asarray(theta, dtype=np.float64)
        if theta.ndim == 1:
            self.n_sims = 1
            self.K = theta.shape[0]
            self.base_theta = theta[None, :]
        elif theta.ndim == 2:
            self.n_sims, self.K = theta.shape
            self.base_theta = theta.copy()
        else:
            raise ValueError("theta must be 1D (K,) or 2D (n_sims, K).")

        if np.any((self.base_theta < 0.0) | (self.base_theta > 1.0)):
            raise ValueError("All Bernoulli purchase/success probabilities must lie in [0, 1].")

        if prices is None:
            self.prices = np.ones(self.K, dtype=np.float64)
        else:
            self.prices = np.asarray(prices, dtype=np.float64)
            if self.prices.shape != (self.K,):
                raise ValueError(f"prices must have shape ({self.K},), got {self.prices.shape}.")
            if np.any(self.prices < 0.0):
                raise ValueError("All prices must be non-negative.")

        self.theta_schedule = theta_schedule

    def get_theta(self, t: int) -> np.ndarray:
        """Return purchase/success probabilities at period t (1-indexed), shape (n_sims, K)."""
        if self.theta_schedule is None:
            return self.base_theta
        theta_t = np.asarray(self.theta_schedule(t, self.base_theta), dtype=np.float64)
        if theta_t.shape != (self.n_sims, self.K):
            raise ValueError(
                f"theta_schedule returned shape {theta_t.shape}, expected ({self.n_sims}, {self.K})."
            )
        if np.any((theta_t < 0.0) | (theta_t > 1.0)):
            raise ValueError("theta_schedule returned probabilities outside [0, 1].")
        return theta_t

    def pull(
        self,
        actions: np.ndarray,
        t: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Offer chosen price/arm across all simulations at period t (1-indexed).

        Returns
        -------
        outcomes : np.ndarray, shape (n_sims,)
            Binary purchase/success indicators y_t in {0.0, 1.0}.
        regrets : np.ndarray, shape (n_sims,)
            Expected per-period revenue regret: max_k (p_k * theta_{t,k}) - p_{x_t} * theta_{t, x_t}.
        is_optimal : np.ndarray, shape (n_sims,)
            Boolean indicator whether selected arm achieves max_k (p_k * theta_{t,k}).
        """
        theta_t = self.get_theta(t)
        expected_revenues = theta_t * self.prices[None, :]
        sim_idx = np.arange(self.n_sims)

        chosen_probs = theta_t[sim_idx, actions]
        chosen_exp_rev = expected_revenues[sim_idx, actions]
        max_exp_rev = np.max(expected_revenues, axis=1)

        outcomes = (rng.random(self.n_sims) < chosen_probs).astype(np.float64)
        regrets = max_exp_rev - chosen_exp_rev
        is_optimal = np.isclose(chosen_exp_rev, max_exp_rev, rtol=0.0, atol=1e-12)
        return outcomes, regrets, is_optimal
