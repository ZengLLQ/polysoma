"""Stochastic extended-object TASEP simulator via event-driven Gillespie SSA.

Simulates discrete ribosomes of footprint length ``l`` (default 10 codons)
translating an mRNA transcript in continuous time with:
- Steric hard-core exclusion (no two ribosomes may overlap).
- Codon-specific exponential elongation waiting times (rate ``lambda_i``).
- Optional premature abortive drop-off (rate ``k_drop`` per ribosome).
- Explicit **ribosome collision / disome queue detection** when the trailing
  ribosome directly abuts the leading ribosome (gap == ``l`` codons), modeling
  ZAK-alpha / Hel2 ribosome-associated quality control (RQC) triggers.
- Sucrose-gradient **polysome size distribution** (0=free, 1=monosome,
  2=disome, 3=trisome, 4+=heavy polysomes).
- Exact particle-balance conservation verification and batch-means standard
  error of steady-state translation flux.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class GillespieResult:
    """Summary statistics and conservation diagnostics from Gillespie ``l``-TASEP."""

    n_sites: int
    footprint: int
    alpha: float
    beta: float
    total_time: float
    steady_time: float
    n_events: int
    n_initiated: int
    n_terminated: int
    n_dropped: int
    n_initial_ribosomes: int
    n_final_ribosomes: int
    particle_balance_error: int
    flux_mean: float
    flux_se: float
    drop_flux: float
    densities: np.ndarray
    coverage: np.ndarray
    collision_rate_per_site: np.ndarray
    total_collisions: int
    mean_ribosomes: float
    polysome_histogram: Dict[int, float]
    queue_autocorr_lag1: float
    stall_fraction: float


def simulate_gillespie_tasep(
    alpha: float,
    elongation_rates: Sequence[float] | np.ndarray,
    beta: float,
    footprint: int = 10,
    n_steps: int = 80000,
    burn_in_frac: float = 0.25,
    drop_off_rate: float = 0.0,
    n_batches: int = 8,
    seed: int = 7,
    init_positions: Optional[Sequence[int]] = None,
) -> GillespieResult:
    """Run an exact continuous-time Gillespie SSA simulation of ``l``-TASEP.

    Parameters
    ----------
    alpha : float
        Translation initiation rate (ribosomes / s).
    elongation_rates : array-like of float
        Per-codon elongation hop rates ``lambda_i`` (length ``n_sites``).
    beta : float
        Translation termination rate at the stop codon (ribosomes / s).
    footprint : int, default=10
        Ribosome exclusion footprint in codons.
    n_steps : int, default=80000
        Total number of Gillespie reaction firings (burn-in + measurement).
    burn_in_frac : float, default=0.25
        Fraction of initial events discarded before recording observables.
    drop_off_rate : float, default=0.0
        Per-ribosome premature abortive termination rate (1 / s).
    n_batches : int, default=8
        Number of contiguous time batches for flux standard-error estimation.
    seed : int, default=7
        Deterministic PRNG seed.
    init_positions : sequence of int, optional
        Optional strictly increasing initial ribosome head positions.
    """
    rates = np.asarray(elongation_rates, dtype=float)
    n = len(rates)
    ell = int(footprint)
    if ell < 1 or n < ell:
        raise ValueError(f"Invalid geometry: n={n}, footprint={ell}.")
    if alpha <= 0.0 or beta <= 0.0 or np.any(rates <= 0.0):
        raise ValueError("alpha, beta, and elongation_rates must all be > 0.")

    rng = np.random.default_rng(seed)
    # Ordered list of ribosome head positions from 5' (smallest) to 3' (largest).
    positions: List[int] = list(init_positions) if init_positions is not None else []
    n_init_ribo = len(positions)
    for k in range(len(positions) - 1):
        if positions[k + 1] - positions[k] < ell:
            raise ValueError("Initial ribosome positions violate hard-core exclusion.")

    burn_step = int(n_steps * max(0.0, min(0.8, burn_in_frac)))
    time_total = 0.0
    steady_time = 0.0

    # Time-weighted accumulators (strictly post burn-in).
    head_time = np.zeros(n, dtype=float)
    coll_events = np.zeros(n, dtype=int)
    poly_time: Dict[int, float] = {}
    batch_terms = np.zeros(n_batches, dtype=float)
    batch_times = np.zeros(n_batches, dtype=float)
    meas_steps = max(1, n_steps - burn_step)

    n_initiated = 0
    n_terminated = 0
    n_dropped = 0
    n_term_steady = 0
    n_drop_steady = 0
    total_collisions = 0
    blocked_time = 0.0

    # Track ribosome-count series sampled every ~100 steps for autocorrelation.
    sample_stride = max(1, meas_steps // 400)
    count_series: List[float] = []

    for step in range(n_steps):
        n_ribo = len(positions)
        can_init = (n_ribo == 0) or (positions[0] >= ell)
        a_init = alpha if can_init else 0.0

        # Active hop propensities (only unblocked ribosomes can hop!).
        hop_indices: List[int] = []
        hop_rates: List[float] = []
        n_blocked = 0
        for idx in range(n_ribo):
            pos = positions[idx]
            if pos == n - 1:
                continue  # termination handled separately
            next_pos = positions[idx + 1] if idx + 1 < n_ribo else n + ell
            if next_pos - pos > ell:
                hop_indices.append(idx)
                hop_rates.append(float(rates[pos]))
            else:
                n_blocked += 1

        a_hop = float(sum(hop_rates))
        can_term = (n_ribo > 0) and (positions[-1] == n - 1)
        a_term = beta if can_term else 0.0
        a_drop = drop_off_rate * n_ribo if (drop_off_rate > 0.0 and n_ribo > 0) else 0.0
        a_total = a_init + a_hop + a_term + a_drop
        if a_total <= 0.0:
            break

        # Sample exponential waiting time.
        dt = float(-math.log(max(1e-300, 1.0 - rng.random())) / a_total)
        time_total += dt

        if step >= burn_step:
            steady_time += dt
            for pos in positions:
                head_time[pos] += dt
            poly_time[n_ribo] = poly_time.get(n_ribo, 0.0) + dt
            if n_blocked > 0:
                blocked_time += dt
            b_idx = min(n_batches - 1, int(((step - burn_step) * n_batches) / meas_steps))
            batch_times[b_idx] += dt
            if (step - burn_step) % sample_stride == 0:
                count_series.append(float(n_ribo))

        # Select reaction channel.
        u = rng.random() * a_total
        if u < a_init:
            positions.insert(0, 0)
            n_initiated += 1
        elif u < a_init + a_term:
            positions.pop()
            n_terminated += 1
            if step >= burn_step:
                n_term_steady += 1
                b_idx = min(n_batches - 1, int(((step - burn_step) * n_batches) / meas_steps))
                batch_terms[b_idx] += 1.0
        elif u < a_init + a_term + a_drop:
            drop_idx = int(rng.integers(0, n_ribo))
            positions.pop(drop_idx)
            n_dropped += 1
            if step >= burn_step:
                n_drop_steady += 1
        else:
            rem = u - (a_init + a_term + a_drop)
            acc = 0.0
            chosen_idx = hop_indices[-1]
            for h_idx, h_rate in zip(hop_indices, hop_rates):
                acc += h_rate
                if rem <= acc:
                    chosen_idx = h_idx
                    break
            positions[chosen_idx] += 1
            # Check if this advance produced a physical ribosome collision (gap == ell).
            if chosen_idx + 1 < len(positions):
                if positions[chosen_idx + 1] - positions[chosen_idx] == ell:
                    if step >= burn_step:
                        coll_events[positions[chosen_idx]] += 1
                        total_collisions += 1

    # Exact particle-number conservation invariant.
    n_final = len(positions)
    balance_err = (n_init_ribo + n_initiated - n_terminated - n_dropped) - n_final

    safe_t = max(1e-12, steady_time)
    densities = head_time / safe_t
    coverage = np.zeros(n, dtype=float)
    for j in range(n):
        lo = max(0, j - ell + 1)
        coverage[j] = float(np.sum(densities[lo:j + 1]))
    coverage = np.clip(coverage, 0.0, 1.0)

    flux_mean = float(n_term_steady / safe_t)
    drop_flux = float(n_drop_steady / safe_t)
    valid_batches = batch_times > 1e-12
    if np.count_nonzero(valid_batches) >= 2:
        b_rates = batch_terms[valid_batches] / batch_times[valid_batches]
        flux_se = float(np.std(b_rates, ddof=1) / math.sqrt(len(b_rates)))
    else:
        flux_se = 0.0

    # Normalized polysome distribution.
    poly_hist = {k: float(v / safe_t) for k, v in sorted(poly_time.items())}
    mean_ribos = float(sum(k * p for k, p in poly_hist.items()))

    # Lag-1 autocorrelation of instantaneous ribosome count.
    if len(count_series) >= 4:
        arr = np.asarray(count_series, dtype=float)
        arr_c = arr - arr.mean()
        var = float(np.dot(arr_c, arr_c))
        ac1 = float(np.dot(arr_c[:-1], arr_c[1:]) / var) if var > 1e-12 else 0.0
    else:
        ac1 = 0.0

    return GillespieResult(
        n_sites=n,
        footprint=ell,
        alpha=float(alpha),
        beta=float(beta),
        total_time=float(time_total),
        steady_time=float(steady_time),
        n_events=n_steps,
        n_initiated=n_initiated,
        n_terminated=n_terminated,
        n_dropped=n_dropped,
        n_initial_ribosomes=n_init_ribo,
        n_final_ribosomes=n_final,
        particle_balance_error=int(balance_err),
        flux_mean=flux_mean,
        flux_se=flux_se,
        drop_flux=drop_flux,
        densities=densities,
        coverage=coverage,
        collision_rate_per_site=coll_events.astype(float) / safe_t,
        total_collisions=total_collisions,
        mean_ribosomes=mean_ribos,
        polysome_histogram=poly_hist,
        queue_autocorr_lag1=ac1,
        stall_fraction=float(blocked_time / safe_t),
    )
