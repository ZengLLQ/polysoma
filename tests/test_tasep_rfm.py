"""Tests for exact RFM spectral theorem, ODE convergence, and SMZ l-TASEP."""

from __future__ import annotations

import numpy as np
import pytest

from polysoma.tasep import (
    build_rfm_rates,
    compute_tasep_phase_diagram,
    homogeneous_ltasep_mc_flux,
    solve_rfm_newton,
    solve_rfm_ode,
    solve_rfm_spectral,
    solve_smz_tasep,
)


def test_rfm_spectral_matches_newton_and_conservation() -> None:
    rng = np.random.default_rng(42)
    rates = rng.uniform(0.5, 4.5, size=25)
    spec = solve_rfm_spectral(rates)
    x_newt, res_newt, _ = solve_rfm_newton(rates, tol=1e-12)
    assert np.max(np.abs(spec.densities - x_newt)) < 1e-10
    assert res_newt < 1e-11
    assert spec.max_continuity_residual < 1e-11
    assert np.all((spec.densities > 0.0) & (spec.densities < 1.0))


def test_rfm_spectral_matches_radau_ode_endpoint() -> None:
    rates = build_rfm_rates(0.35, np.array([3.2, 2.8, 1.4, 3.0, 2.5, 3.1, 2.9]), 0.85)
    spec = solve_rfm_spectral(rates)
    traj = solve_rfm_ode(rates, t_span=(0.0, 140.0), n_points=60)
    assert np.max(np.abs(traj.densities[-1] - spec.densities)) < 1e-6
    assert abs(traj.flux_out[-1] - spec.flux) < 1e-6
    assert abs(traj.flux_in[-1] - traj.flux_out[-1]) < 1e-6


def test_rfm_hellmann_feynman_sensitivity_and_euler_theorem() -> None:
    rates = np.array([0.4, 2.5, 0.9, 3.2, 1.8, 0.7])
    res = solve_rfm_spectral(rates)
    # Euler homogeneous degree-1 theorem: sum(lambda_k * dJ/dlambda_k) == J.
    assert abs(float(np.sum(res.normalized_elasticity)) - 1.0) < 1e-11
    assert np.all(res.flux_sensitivity > 0.0)

    eps = 1e-6
    for k in range(len(rates)):
        rp = rates.copy()
        rm = rates.copy()
        rp[k] += eps
        rm[k] -= eps
        fd = (solve_rfm_spectral(rp).flux - solve_rfm_spectral(rm).flux) / (2.0 * eps)
        assert abs(fd - res.flux_sensitivity[k]) / abs(fd) < 1e-7


def test_homogeneous_tasep_ld_hd_mc_exact_boundaries() -> None:
    n = 80
    # LD regime: alpha = 0.2 < 0.5, beta = 0.8 => J = alpha*(1 - alpha) = 0.16.
    r_ld = np.full(n + 1, 1.0)
    r_ld[0], r_ld[-1] = 0.2, 0.8
    assert abs(solve_rfm_spectral(r_ld).flux - 0.16) < 2e-3

    # HD regime: alpha = 0.8, beta = 0.2 => J = beta*(1 - beta) = 0.16.
    r_hd = np.full(n + 1, 1.0)
    r_hd[0], r_hd[-1] = 0.8, 0.2
    assert abs(solve_rfm_spectral(r_hd).flux - 0.16) < 2e-3

    # MC regime: alpha = beta = 0.85 => J = 0.25.
    r_mc = np.full(n + 1, 1.0)
    r_mc[0], r_mc[-1] = 0.85, 0.85
    assert abs(solve_rfm_spectral(r_mc).flux - 0.25) < 2e-3


def test_smz_extended_ltasep_mgp_maximal_current() -> None:
    ell = 10
    j_theo = homogeneous_ltasep_mc_flux(footprint=ell, hop_rate=1.0)
    smz = solve_smz_tasep(0.75, np.full(130, 1.0), 0.75, footprint=ell, max_iter=3000)
    assert smz.converged
    assert abs(smz.flux - j_theo) / j_theo < 0.04
    assert smz.phase == "MC"
    assert np.all((smz.coverage >= 0.0) & (smz.coverage <= 1.0))


def test_smz_bottleneck_jamming_and_phase_diagram() -> None:
    rates = np.full(60, 4.0)
    rates[32] = 0.6
    smz = solve_smz_tasep(0.35, rates, 1.2, footprint=10)
    assert smz.max_continuity_residual < 1e-4
    # Density piles up behind codon 32 compared to downstream of codon 32.
    assert np.mean(smz.coverage[12:32]) > np.mean(smz.coverage[38:56])

    pd = compute_tasep_phase_diagram(n_sites=20, footprint=1, grid_size=7)
    assert pd.phase_grid.shape == (7, 7)
    assert "LD" in pd.phase_grid and "HD" in pd.phase_grid and "MC" in pd.phase_grid

    with pytest.raises(ValueError):
        solve_rfm_spectral(np.array([0.5, -1.0, 0.5]))
