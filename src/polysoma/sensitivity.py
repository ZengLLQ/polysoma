"""Global sensitivity analysis (Jansen-Sobol, Morris) and bootstrap UQ.

Implements:
1. **Jansen (1999) Saltelli-Sobol variance-based global sensitivity** using
   stratified Latin Hypercube / scrambled pick-freeze matrices to estimate
   first-order (``S1``) and total-effect (``ST``) indices with bootstrap
   95% confidence intervals across kinetic translation parameters.
2. **Morris (1991) Elementary Effects** one-at-a-time trajectory screening
   (``mu*``, ``mu``, ``sigma``) separating linear vs nonlinear/interactive
   effects.
3. **Nonparametric bootstrap confidence intervals** for scalar bioinformatics
   statistics (e.g., frame-0 fraction, TE log2FC, folding yield).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from polysoma.cotrans_folding import simulate_cotrans_folding
from polysoma.tasep import build_rfm_rates, solve_rfm_spectral


@dataclass(frozen=True)
class SobolResult:
    """First-order and total-effect Sobol sensitivity indices with bootstrap CIs."""

    param_names: List[str]
    s1: Dict[str, float]
    st: Dict[str, float]
    s1_ci95: Dict[str, Tuple[float, float]]
    st_ci95: Dict[str, Tuple[float, float]]
    output_mean: float
    output_var: float
    n_base_samples: int
    n_evaluations: int


@dataclass(frozen=True)
class MorrisResult:
    """Morris elementary-effects screening indices (``mu*``, ``mu``, ``sigma``)."""

    param_names: List[str]
    mu: Dict[str, float]
    mu_star: Dict[str, float]
    sigma: Dict[str, float]
    n_trajectories: int


def _lhs_matrix(n_samples: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a stratified Latin Hypercube sample in ``[0, 1]^{n x dim}``."""
    out = np.empty((n_samples, dim), dtype=float)
    for j in range(dim):
        perm = rng.permutation(n_samples)
        u = rng.random(n_samples)
        out[:, j] = (perm + u) / float(n_samples)
    return out


def _scale_samples(
    unit: np.ndarray,
    bounds: Sequence[Tuple[float, float]],
) -> np.ndarray:
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    return lo[None, :] + unit * (hi - lo)[None, :]


def sobol_sensitivity(
    model_fn: Callable[[np.ndarray], float],
    param_names: Sequence[str],
    bounds: Sequence[Tuple[float, float]],
    n_samples: int = 128,
    n_bootstrap: int = 200,
    seed: int = 7,
) -> SobolResult:
    """Estimate Jansen Saltelli-Sobol ``S1`` and ``ST`` sensitivity indices.

    Uses pick-freeze matrices ``A``, ``B``, and ``AB^(i)`` requiring
    ``N * (d + 2)`` model evaluations:

    .. math::

        \\hat{S}_i = 1 - \\frac{\\frac{1}{2N} \\sum (Y_{B} - Y_{AB^{(i)}})^2}{\\mathrm{Var}(Y)},
        \\qquad
        \\hat{S}_{Ti} = \\frac{\\frac{1}{2N} \\sum (Y_A - Y_{AB^{(i)}})^2}{\\mathrm{Var}(Y)}
    """
    dim = len(param_names)
    if dim != len(bounds) or dim < 1:
        raise ValueError("param_names and bounds must have identical nonzero length.")
    rng = np.random.default_rng(seed)

    u_a = _lhs_matrix(n_samples, dim, rng)
    u_b = _lhs_matrix(n_samples, dim, rng)
    mat_a = _scale_samples(u_a, bounds)
    mat_b = _scale_samples(u_b, bounds)

    y_a = np.array([float(model_fn(mat_a[k])) for k in range(n_samples)], dtype=float)
    y_b = np.array([float(model_fn(mat_b[k])) for k in range(n_samples)], dtype=float)

    y_ab = np.empty((dim, n_samples), dtype=float)
    for i in range(dim):
        mat_abi = mat_a.copy()
        mat_abi[:, i] = mat_b[:, i]
        y_ab[i] = np.array([float(model_fn(mat_abi[k])) for k in range(n_samples)], dtype=float)

    y_pool = np.concatenate([y_a, y_b])
    var_y = max(1e-18, float(np.var(y_pool, ddof=1)))
    mean_y = float(np.mean(y_pool))

    s1_map: Dict[str, float] = {}
    st_map: Dict[str, float] = {}
    s1_ci: Dict[str, Tuple[float, float]] = {}
    st_ci: Dict[str, Tuple[float, float]] = {}

    for i, name in enumerate(param_names):
        s1_val = 1.0 - float(np.mean((y_b - y_ab[i]) ** 2)) / (2.0 * var_y)
        st_val = float(np.mean((y_a - y_ab[i]) ** 2)) / (2.0 * var_y)
        s1_map[name] = float(np.clip(s1_val, 0.0, 1.0))
        st_map[name] = float(np.clip(st_val, 0.0, 1.0))

        # Vectorized bootstrap confidence intervals.
        b_s1 = np.empty(n_bootstrap, dtype=float)
        b_st = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n_samples, size=n_samples)
            yb_s = y_b[idx]
            ya_s = y_a[idx]
            yab_s = y_ab[i][idx]
            v_s = max(1e-18, float(np.var(np.concatenate([ya_s, yb_s]), ddof=1)))
            b_s1[b] = np.clip(1.0 - float(np.mean((yb_s - yab_s) ** 2)) / (2.0 * v_s), 0.0, 1.0)
            b_st[b] = np.clip(float(np.mean((ya_s - yab_s) ** 2)) / (2.0 * v_s), 0.0, 1.0)
        s1_ci[name] = (float(np.percentile(b_s1, 2.5)), float(np.percentile(b_s1, 97.5)))
        st_ci[name] = (float(np.percentile(b_st, 2.5)), float(np.percentile(b_st, 97.5)))

    return SobolResult(
        param_names=list(param_names),
        s1=s1_map,
        st=st_map,
        s1_ci95=s1_ci,
        st_ci95=st_ci,
        output_mean=mean_y,
        output_var=var_y,
        n_base_samples=n_samples,
        n_evaluations=n_samples * (dim + 2),
    )


def morris_screening(
    model_fn: Callable[[np.ndarray], float],
    param_names: Sequence[str],
    bounds: Sequence[Tuple[float, float]],
    n_trajectories: int = 12,
    levels: int = 6,
    seed: int = 7,
) -> MorrisResult:
    """Compute Morris elementary effects ``(mu, mu_star, sigma)`` over ``r`` trajectories."""
    dim = len(param_names)
    rng = np.random.default_rng(seed)
    delta = levels / (2.0 * (levels - 1.0))
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)

    effects: List[List[float]] = [[] for _ in range(dim)]
    grid_vals = np.linspace(0.0, 1.0 - delta, max(2, levels // 2))

    for _ in range(n_trajectories):
        u = rng.choice(grid_vals, size=dim).astype(float)
        y_curr = float(model_fn(lo + u * (hi - lo)))
        order = rng.permutation(dim)
        for j in order:
            u_next = u.copy()
            step = delta if u[j] + delta <= 1.0 else -delta
            u_next[j] = np.clip(u[j] + step, 0.0, 1.0)
            y_next = float(model_fn(lo + u_next * (hi - lo)))
            ee = (y_next - y_curr) / max(1e-12, abs(step))
            effects[int(j)].append(ee)
            u = u_next
            y_curr = y_next

    mu_map: Dict[str, float] = {}
    mus_map: Dict[str, float] = {}
    sig_map: Dict[str, float] = {}
    for i, name in enumerate(param_names):
        arr = np.asarray(effects[i], dtype=float)
        mu_map[name] = float(np.mean(arr))
        mus_map[name] = float(np.mean(np.abs(arr)))
        sig_map[name] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    return MorrisResult(
        param_names=list(param_names),
        mu=mu_map,
        mu_star=mus_map,
        sigma=sig_map,
        n_trajectories=n_trajectories,
    )


def bootstrap_ci(
    data: Sequence[float] | np.ndarray,
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 500,
    alpha: float = 0.05,
    seed: int = 7,
) -> Tuple[float, float, float]:
    """Compute nonparametric bootstrap point estimate and ``(lo, hi)`` CI."""
    arr = np.asarray(data, dtype=float)
    point = float(stat_fn(arr))
    if len(arr) < 2:
        return point, point, point
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        sample = arr[rng.integers(0, len(arr), size=len(arr))]
        draws[b] = float(stat_fn(sample))
    lo = float(np.percentile(draws, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(draws, 100.0 * (1.0 - alpha / 2.0)))
    return point, lo, hi


def run_translation_sobol_study(
    n_samples: int = 64,
    seed: int = 7,
) -> SobolResult:
    """Run Sobol UQ on coupled RFM-flux x co-translational folding protein yield."""
    names = ["alpha_init", "beta_term", "trna_scale", "stall_factor", "pause_rescue"]
    bounds = [
        (0.10, 0.85),  # initiation rate
        (0.35, 1.40),  # termination rate
        (0.45, 1.50),  # global tRNA charging multiplier
        (0.10, 1.00),  # severe stall codon multiplier
        (0.15, 1.00),  # inter-domain pause cluster multiplier
    ]

    base_rates = np.full(68, 7.5, dtype=float)

    def _effective_yield(theta: np.ndarray) -> float:
        alpha, beta, trna_s, stall_f, pause_f = theta
        rates = base_rates * trna_s
        rates[28] *= stall_f
        rates[52:56] *= pause_f
        rfm = solve_rfm_spectral(build_rfm_rates(float(alpha), rates, float(beta)))
        # Approximate domain yield scaling cleanly without heavy expm grid overhead.
        fold = simulate_cotrans_folding(rates)
        return float(rfm.flux * fold.overall_native_yield * (1.0 - 0.15 * max(0.0, 0.5 - trna_s)))

    return sobol_sensitivity(
        _effective_yield,
        param_names=names,
        bounds=bounds,
        n_samples=n_samples,
        n_bootstrap=100,
        seed=seed,
    )


def summarize_sobol_ranking(res: SobolResult) -> List[Tuple[str, float, float]]:
    """Return parameters sorted by descending total-effect Sobol index ``ST``."""
    items = [(p, res.s1[p], res.st[p]) for p in res.param_names]
    items.sort(key=lambda x: -x[2])
    return items


def check_sobol_additivity(res: SobolResult) -> float:
    """Return ``1 - sum(S1)`` measuring higher-order parameter interaction share."""
    return float(max(0.0, 1.0 - sum(res.s1.values()))) if math.isfinite(res.output_var) else 0.0
