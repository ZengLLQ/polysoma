"""Tests for stochastic Gillespie extended-object TASEP simulator."""

from __future__ import annotations

import numpy as np
import pytest

from polysoma.gillespie import simulate_gillespie_tasep
from polysoma.tasep import solve_smz_tasep


def test_gillespie_exact_particle_conservation_and_bounds() -> None:
    rates = np.full(55, 4.0)
    res = simulate_gillespie_tasep(0.25, rates, 0.90, footprint=10, n_steps=30000, seed=5)
    assert res.particle_balance_error == 0
    assert res.n_initiated >= res.n_terminated
    assert np.all((res.coverage >= 0.0) & (res.coverage <= 1.0 + 1e-9))
    assert abs(sum(res.polysome_histogram.values()) - 1.0) < 1e-9


def test_gillespie_matches_smz_mean_field_flux() -> None:
    rates = np.full(60, 4.0)
    rates[28] = 1.8
    smz = solve_smz_tasep(0.26, rates, 0.95, footprint=10, max_iter=2500)
    gil = simulate_gillespie_tasep(0.26, rates, 0.95, footprint=10, n_steps=60000, seed=9)
    rel_err = abs(gil.flux_mean - smz.flux) / smz.flux
    assert rel_err < 0.16


def test_gillespie_stall_amplifies_ribosome_collisions() -> None:
    fast_rates = np.full(60, 5.0)
    stall_rates = np.full(60, 5.0)
    stall_rates[34] = 0.7
    g_fast = simulate_gillespie_tasep(0.35, fast_rates, 1.0, footprint=10, n_steps=35000, seed=3)
    g_stall = simulate_gillespie_tasep(0.35, stall_rates, 1.0, footprint=10, n_steps=35000, seed=3)
    assert g_stall.total_collisions > g_fast.total_collisions
    assert g_stall.stall_fraction > g_fast.stall_fraction


def test_gillespie_dropoff_and_validation() -> None:
    rates = np.full(40, 3.0)
    res = simulate_gillespie_tasep(
        0.30, rates, 0.80, footprint=8, n_steps=25000, drop_off_rate=0.05, seed=21
    )
    assert res.particle_balance_error == 0
    assert res.n_dropped > 0
    assert res.drop_flux > 0.0

    with pytest.raises(ValueError):
        simulate_gillespie_tasep(0.3, rates, 0.8, footprint=8, init_positions=[5, 8])
