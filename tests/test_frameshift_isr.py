"""Tests for Integrated Stress Response (ATF4 uORF) and -1 PRF biophysics."""

from __future__ import annotations

from polysoma.frameshift_isr import (
    compute_atf4_reinitiation_rate,
    scan_frameshift_sites,
    score_frameshift_site,
    simulate_isr_atf4,
)


def test_atf4_paradoxical_upregulation_under_low_tc() -> None:
    a_high, h_high = compute_atf4_reinitiation_rate(tc_level=0.85)
    a_low, h_low = compute_atf4_reinitiation_rate(tc_level=0.18)
    # Housekeeping translation falls under stress while ATF4 bypasses uORF2 and rises!
    assert h_low < h_high
    assert a_low > a_high


def test_isr_ode_dynamics_and_adaptation() -> None:
    res = simulate_isr_atf4(stress_window=(2.0, 14.0), stress_strength=2.8)
    assert res.peak_atf4_fold_change > 1.8
    assert res.housekeeping_min_fraction < 0.65
    # After stress ends (t=24h), ATF4 and p-eIF2alpha recover toward baseline.
    assert res.peif2a[-1] < res.peif2a[25]
    assert res.atf4_level[-1] < float(res.atf4_level.max())


def test_prf_canonical_vs_noncanonical_and_collision_boost() -> None:
    seq_canon = "AAACCCUUUAAACGGGACUGCCUGGGCCCUCGAGUCGGCCCAGGCUUGGCCCCUU"
    seq_mut = "AAACCCGUCAGACGGGACUGCCUGGGCCCUCGAGUCGGCCCAGGCUUGGCCCCUU"
    r_canon = score_frameshift_site(seq_canon, slip_pos=6, spacer_length=6, collision_pressure=0.0)
    r_coll = score_frameshift_site(seq_canon, slip_pos=6, spacer_length=6, collision_pressure=0.9)
    r_mut = score_frameshift_site(seq_mut, slip_pos=6, spacer_length=6, collision_pressure=0.0)
    r_bad_sp = score_frameshift_site(
        seq_canon, slip_pos=6, spacer_length=12, collision_pressure=0.0
    )

    assert r_canon.is_canonical_slippery
    assert not r_mut.is_canonical_slippery
    assert r_canon.frameshift_prob > r_mut.frameshift_prob
    assert r_coll.collision_amplified_prob > r_canon.frameshift_prob
    assert r_canon.frameshift_prob > r_bad_sp.frameshift_prob

    hits = scan_frameshift_sites(seq_canon)
    assert len(hits) >= 1 and any(h.heptamer == "UUUAAAC" for h in hits)
