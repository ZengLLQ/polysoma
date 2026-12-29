"""Tests for co-translational nascent-chain folding kinetics and SRP recognition."""

from __future__ import annotations

import numpy as np

from polysoma.cotrans_folding import (
    evaluate_pause_rescue,
    simulate_cotrans_folding,
    simulate_srp_recognition,
)


def test_folding_probability_conservation() -> None:
    rates = np.full(100, 7.0)
    res = simulate_cotrans_folding(rates)
    assert res.probability_mass_error < 1e-10
    assert 0.0 <= res.overall_native_yield <= 1.0
    assert 0.0 <= res.overall_misfold_fraction <= 1.0
    for probs in res.state_probs.values():
        row_sums = probs.sum(axis=1)
        assert np.max(np.abs(row_sums - 1.0)) < 1e-10


def test_interdomain_pause_cluster_rescues_native_yield() -> None:
    fast, paused, gain = evaluate_pause_rescue(np.full(100, 9.5), pause_factor=0.14)
    assert gain > 0.01
    assert paused.overall_native_yield > fast.overall_native_yield
    assert paused.overall_misfold_fraction < fast.overall_misfold_fraction


def test_srp_recognition_increases_with_slow_signal_window() -> None:
    fast_r = np.full(80, 10.0)
    slow_r = fast_r.copy()
    slow_r[35:58] = 2.0
    p_fast = simulate_srp_recognition(fast_r)
    p_slow = simulate_srp_recognition(slow_r)
    assert 0.0 < p_fast < p_slow < 1.0
