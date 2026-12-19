"""
Vectorized Bandit Algorithms for Beta-Bernoulli & Online Dynamic Pricing Problems.

Implements:
- BernGreedy / PricingGreedy (Tutorial Algorithm 1, extended to p_k * theta_hat_k)
- BernTS / PricingTS (Tutorial Algorithm 2, extended to argmax_k p_k * theta_hat_k)
- EpsilonGreedy (Fixed and Annealing dithering, Tutorial Ch. 2 & Ch. 7)
- ExploreThenCommit (Traditional A/B Price Testing / Explore-Then-Exploit)
- PricingUCB1 (UCB1 with upper confidence bound clamped to [0, 1] and weighted by price p_k)
- NonstationaryBernTS (Discounted Beta-Bernoulli TS, Tutorial Eq. 6.1, Ch. 6.3)
"""

from __future__ import annotations
from typing import Optional, Union
import numpy as np

from bandit_env import SimulationResult, VectorizedBernoulliBandit


def _broadcast_prior(param: Union[float, np.ndarray], n_sims: int, K: int, positive: bool = True) -> np.ndarray:
    arr = np.asarray(param, dtype=np.float64)
    if arr.ndim == 0:
        out = np.full((n_sims, K), float(arr), dtype=np.float64)
    elif arr.ndim == 1 and arr.shape[0] == K:
        out = np.broadcast_to(arr[None, :], (n_sims, K)).copy()
    elif arr.ndim == 2 and arr.shape == (n_sims, K):
        out = arr.copy()
    else:
        raise ValueError(f"Prior parameter shape {arr.shape} incompatible with ({n_sims}, {K}).")
    if positive and np.any(out <= 0.0):
        raise ValueError("Beta prior parameters alpha0 and beta0 must be strictly positive.")
    return out


def _parse_prices(prices: Optional[np.ndarray], K: int) -> np.ndarray:
    if prices is None:
        return np.ones(K, dtype=np.float64)
    arr = np.asarray(prices, dtype=np.float64)
    if arr.shape != (K,):
        raise ValueError(f"prices must have shape ({K},), got {arr.shape}.")
    if np.any(arr < 0.0):
        raise ValueError("All prices must be non-negative.")
    return arr


def _argmax_with_tiebreak(scores: np.ndarray, tie_order: np.ndarray) -> np.ndarray:
    """Vectorized argmax across axis=1 with unbiased per-simulation tie-breaking."""
    return np.argmax(scores + tie_order, axis=1)


class BaseBanditAgent:
    """Base interface for vectorized bandit & dynamic pricing agents."""

    def __init__(
        self,
        name: str,
        n_sims: int,
        K: int,
        rng: np.random.Generator,
        prices: Optional[np.ndarray] = None,
    ) -> None:
        self.name = name
        self.n_sims = n_sims
        self.K = K
        self.rng = rng
        self.prices = _parse_prices(prices, K)
        # Per-simulation random rank order for unbiased tie-breaking (Tutorial p. 15-16)
        self.tie_order = rng.uniform(0.0, 1e-12, size=(n_sims, K))

    def select_action(self, t: int) -> np.ndarray:
        raise NotImplementedError

    def update(self, actions: np.ndarray, outcomes: np.ndarray) -> None:
        raise NotImplementedError


class BernGreedy(BaseBanditAgent):
    """Algorithm 1: Greedy decision rule maximizing p_k * E[theta_k | H_{t-1}]."""

    def __init__(
        self,
        n_sims: int,
        K: int,
        rng: np.random.Generator,
        prices: Optional[np.ndarray] = None,
        alpha0: Union[float, np.ndarray] = 1.0,
        beta0: Union[float, np.ndarray] = 1.0,
        name: str = "Greedy",
    ) -> None:
        super().__init__(name, n_sims, K, rng, prices=prices)
        self.alpha = _broadcast_prior(alpha0, n_sims, K)
        self.beta = _broadcast_prior(beta0, n_sims, K)

    def select_action(self, t: int) -> np.ndarray:
        means = self.alpha / (self.alpha + self.beta)
        expected_rev = means * self.prices[None, :]
        return _argmax_with_tiebreak(expected_rev, self.tie_order)

    def update(self, actions: np.ndarray, outcomes: np.ndarray) -> None:
        idx = np.arange(self.n_sims)
        self.alpha[idx, actions] += outcomes
        self.beta[idx, actions] += 1.0 - outcomes


class BernTS(BaseBanditAgent):
    """Algorithm 2: Thompson Sampling maximizing p_k * theta_hat_k, theta_hat_k ~ Beta(alpha_k, beta_k)."""

    def __init__(
        self,
        n_sims: int,
        K: int,
        rng: np.random.Generator,
        prices: Optional[np.ndarray] = None,
        alpha0: Union[float, np.ndarray] = 1.0,
        beta0: Union[float, np.ndarray] = 1.0,
        name: str = "Thompson Sampling",
    ) -> None:
        super().__init__(name, n_sims, K, rng, prices=prices)
        self.alpha = _broadcast_prior(alpha0, n_sims, K)
        self.beta = _broadcast_prior(beta0, n_sims, K)

    def select_action(self, t: int) -> np.ndarray:
        samples = self.rng.beta(self.alpha, self.beta)
        sampled_rev = samples * self.prices[None, :]
        return _argmax_with_tiebreak(sampled_rev, self.tie_order)

    def update(self, actions: np.ndarray, outcomes: np.ndarray) -> None:
        idx = np.arange(self.n_sims)
        self.alpha[idx, actions] += outcomes
        self.beta[idx, actions] += 1.0 - outcomes


class EpsilonGreedy(BaseBanditAgent):
    """Epsilon-Greedy dithering with Beta-Bernoulli posterior mean estimates."""

    def __init__(
        self,
        n_sims: int,
        K: int,
        rng: np.random.Generator,
        prices: Optional[np.ndarray] = None,
        epsilon: float = 0.1,
        decay_m: Optional[float] = None,
        alpha0: Union[float, np.ndarray] = 1.0,
        beta0: Union[float, np.ndarray] = 1.0,
        name: Optional[str] = None,
    ) -> None:
        if decay_m is None:
            if not (0.0 <= epsilon <= 1.0):
                raise ValueError(f"epsilon must lie in [0, 1], got {epsilon}.")
        elif decay_m <= 0.0:
            raise ValueError(f"decay_m must be strictly positive, got {decay_m}.")
        if name is None:
            name = f"{epsilon:g}-Greedy" if decay_m is None else f"Annealing ε-Greedy (m={decay_m:g})"
        super().__init__(name, n_sims, K, rng, prices=prices)
        self.epsilon = epsilon
        self.decay_m = decay_m
        self.alpha = _broadcast_prior(alpha0, n_sims, K)
        self.beta = _broadcast_prior(beta0, n_sims, K)

    def select_action(self, t: int) -> np.ndarray:
        eps_t = self.epsilon if self.decay_m is None else (self.decay_m / (self.decay_m + t))
        means = self.alpha / (self.alpha + self.beta)
        greedy_actions = _argmax_with_tiebreak(means * self.prices[None, :], self.tie_order)

        explore_mask = self.rng.random(self.n_sims) < eps_t
        random_actions = self.rng.integers(0, self.K, size=self.n_sims)
        return np.where(explore_mask, random_actions, greedy_actions)

    def update(self, actions: np.ndarray, outcomes: np.ndarray) -> None:
        idx = np.arange(self.n_sims)
        self.alpha[idx, actions] += outcomes
        self.beta[idx, actions] += 1.0 - outcomes


class ExploreThenCommit(BaseBanditAgent):
    """
    Traditional A/B Price Testing (Explore-Then-Commit / ETC).
    Tests each price `pulls_per_arm` times in randomized order during the exploration phase,
    then commits permanently to the empirically highest expected-revenue price.
    """

    def __init__(
        self,
        n_sims: int,
        K: int,
        rng: np.random.Generator,
        prices: Optional[np.ndarray] = None,
        pulls_per_arm: int = 60,
        name: Optional[str] = None,
    ) -> None:
        if pulls_per_arm < 0:
            raise ValueError(f"pulls_per_arm must be >= 0, got {pulls_per_arm}.")
        if name is None:
            name = f"A/B Price Test (ETC, m={pulls_per_arm})"
        super().__init__(name, n_sims, K, rng, prices=prices)
        self.pulls_per_arm = pulls_per_arm
        self.explore_end = pulls_per_arm * K
        self.counts = np.zeros((n_sims, K), dtype=np.float64)
        self.sums = np.zeros((n_sims, K), dtype=np.float64)
        self.committed_arm: Optional[np.ndarray] = None
        # Randomized balanced schedule per simulation so each arm gets exactly `pulls_per_arm` trials
        if pulls_per_arm == 0:
            self.explore_schedule = np.empty((n_sims, 0), dtype=np.int64)
        else:
            base_block = np.repeat(np.arange(K, dtype=np.int64), pulls_per_arm)
            self.explore_schedule = rng.permuted(np.tile(base_block, (n_sims, 1)), axis=1)

    def select_action(self, t: int) -> np.ndarray:
        if t <= self.explore_end:
            return self.explore_schedule[:, t - 1]
        if self.committed_arm is None:
            emp_means = self.sums / np.maximum(self.counts, 1.0)
            self.committed_arm = _argmax_with_tiebreak(emp_means * self.prices[None, :], self.tie_order)
        return self.committed_arm

    def update(self, actions: np.ndarray, outcomes: np.ndarray) -> None:
        idx = np.arange(self.n_sims)
        self.counts[idx, actions] += 1.0
        self.sums[idx, actions] += outcomes


class PricingUCB1(BaseBanditAgent):
    """
    Upper Confidence Bound (UCB1) adapted for Dynamic Pricing:
        U_t(k) = p_k * min(1.0, emp_mean_k + c * sqrt(ln(t) / n_k))
    Standard UCB1 sets c = sqrt(2).
    """

    def __init__(
        self,
        n_sims: int,
        K: int,
        rng: np.random.Generator,
        prices: Optional[np.ndarray] = None,
        c: float = float(np.sqrt(2.0)),
        name: str = "UCB1 (c=√2)",
    ) -> None:
        if c < 0.0:
            raise ValueError(f"Exploration coefficient c must be >= 0, got {c}.")
        super().__init__(name, n_sims, K, rng, prices=prices)
        self.c = c
        self.counts = np.zeros((n_sims, K), dtype=np.float64)
        self.sums = np.zeros((n_sims, K), dtype=np.float64)
        self.init_perm = np.argsort(rng.random((n_sims, K)), axis=1)

    def select_action(self, t: int) -> np.ndarray:
        if t <= self.K:
            return self.init_perm[:, t - 1]
        emp_means = self.sums / self.counts
        prob_ucb = np.minimum(1.0, emp_means + self.c * np.sqrt(np.log(t) / self.counts))
        rev_ucb = prob_ucb * self.prices[None, :]
        return _argmax_with_tiebreak(rev_ucb, self.tie_order)

    def update(self, actions: np.ndarray, outcomes: np.ndarray) -> None:
        idx = np.arange(self.n_sims)
        self.counts[idx, actions] += 1.0
        self.sums[idx, actions] += outcomes


class NonstationaryBernTS(BaseBanditAgent):
    """
    Discounted Nonstationary Thompson Sampling (Tutorial Eq. 6.1, Sec. 6.3).
    Applies exponential forgetting factor gamma in [0, 1] at each period:
        (alpha_k, beta_k) <- ((1 - gamma)*alpha_k + gamma*alpha_bar,
                              (1 - gamma)*beta_k  + gamma*beta_bar)
    plus (y_t, 1 - y_t) for the chosen arm x_t.
    """

    def __init__(
        self,
        n_sims: int,
        K: int,
        rng: np.random.Generator,
        prices: Optional[np.ndarray] = None,
        gamma: float = 0.01,
        alpha0: Union[float, np.ndarray] = 1.0,
        beta0: Union[float, np.ndarray] = 1.0,
        alpha_bar: Union[float, np.ndarray] = 1.0,
        beta_bar: Union[float, np.ndarray] = 1.0,
        name: Optional[str] = None,
    ) -> None:
        if not (0.0 <= gamma <= 1.0):
            raise ValueError(f"Forgetting factor gamma must lie in [0, 1], got {gamma}.")
        if name is None:
            name = f"Nonstationary TS (γ={gamma:g})"
        super().__init__(name, n_sims, K, rng, prices=prices)
        self.gamma = gamma
        self.alpha = _broadcast_prior(alpha0, n_sims, K)
        self.beta = _broadcast_prior(beta0, n_sims, K)
        self.alpha_bar = _broadcast_prior(alpha_bar, n_sims, K)
        self.beta_bar = _broadcast_prior(beta_bar, n_sims, K)

    def select_action(self, t: int) -> np.ndarray:
        samples = self.rng.beta(self.alpha, self.beta)
        return _argmax_with_tiebreak(samples * self.prices[None, :], self.tie_order)

    def update(self, actions: np.ndarray, outcomes: np.ndarray) -> None:
        idx = np.arange(self.n_sims)
        self.alpha = (1.0 - self.gamma) * self.alpha + self.gamma * self.alpha_bar
        self.beta = (1.0 - self.gamma) * self.beta + self.gamma * self.beta_bar
        self.alpha[idx, actions] += outcomes
        self.beta[idx, actions] += 1.0 - outcomes


def run_simulation(
    env: VectorizedBernoulliBandit,
    agent: BaseBanditAgent,
    T: int,
    rng: np.random.Generator,
    track_action_probs: bool = False,
) -> SimulationResult:
    """Run a vectorized agent on a vectorized (weighted) Bernoulli bandit for T periods."""
    if T < 1:
        raise ValueError(f"Horizon T must be >= 1, got {T}.")
    if env.n_sims != agent.n_sims:
        raise ValueError(f"Mismatch in n_sims: env={env.n_sims}, agent={agent.n_sims}.")
    if env.K != agent.K:
        raise ValueError(f"Mismatch in number of arms K: env={env.K}, agent={agent.K}.")
    if not np.allclose(env.prices, agent.prices, rtol=0.0, atol=1e-12):
        raise ValueError(f"Environment prices {env.prices} and agent prices {agent.prices} must match.")

    n_sims = env.n_sims
    K = env.K

    per_period_regret = np.zeros(T, dtype=np.float64)
    cum_regret_per_sim = np.zeros(n_sims, dtype=np.float64)
    cumulative_regret = np.zeros(T, dtype=np.float64)
    cumulative_regret_std = np.zeros(T, dtype=np.float64)
    optimal_action_prob = np.zeros(T, dtype=np.float64)
    action_probs = np.zeros((T, K), dtype=np.float64) if track_action_probs else None

    for t in range(1, T + 1):
        actions = agent.select_action(t)
        outcomes, regrets, is_optimal = env.pull(actions, t, rng)
        agent.update(actions, outcomes)

        per_period_regret[t - 1] = np.mean(regrets)
        cum_regret_per_sim += regrets
        cumulative_regret[t - 1] = np.mean(cum_regret_per_sim)
        cumulative_regret_std[t - 1] = np.std(cum_regret_per_sim, ddof=1) if n_sims > 1 else 0.0
        optimal_action_prob[t - 1] = np.mean(is_optimal)

        if track_action_probs and action_probs is not None:
            counts = np.bincount(actions, minlength=K)
            action_probs[t - 1] = counts / n_sims

    return SimulationResult(
        name=agent.name,
        per_period_regret=per_period_regret,
        cumulative_regret=cumulative_regret,
        cumulative_regret_std=cumulative_regret_std,
        optimal_action_prob=optimal_action_prob,
        action_probs=action_probs,
    )
