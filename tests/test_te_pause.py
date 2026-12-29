"""Tests for NB-GLM differential TE, Storey q-values, polarity, and pause calling."""

from __future__ import annotations

import numpy as np

from polysoma.io_formats import simulate_riboseq_dataset
from polysoma.periodicity import build_coverage_tracks, calibrate_psite_offsets
from polysoma.translation_efficiency import (
    call_differential_te,
    compute_polarity_score,
    estimate_size_factors,
    estimate_storey_pi0,
)


def test_size_factors_and_storey_pi0() -> None:
    mat = np.array([[100, 200, 100], [50, 100, 50], [80, 160, 80]], dtype=float)
    sf = estimate_size_factors(mat)
    assert abs(sf[1] / sf[0] - 2.0) < 1e-9
    assert abs(float(np.exp(np.mean(np.log(sf)))) - 1.0) < 1e-9

    pvals = [1e-5, 2e-4, 0.01, 0.4, 0.6, 0.75, 0.85, 0.95]
    pi0, qv = estimate_storey_pi0(pvals)
    assert 0.05 <= pi0 <= 1.0
    assert qv[0] < qv[-1]


def test_polarity_score_sign_convention() -> None:
    cov_5p = np.array([10.0, 8.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cov_3p = cov_5p[::-1]
    assert compute_polarity_score(cov_5p, 0, 9) < -0.4
    assert compute_polarity_score(cov_3p, 0, 9) > 0.4
    assert compute_polarity_score(np.zeros(9), 0, 9) == 0.0


def test_differential_te_recovers_isr_and_pause_sites() -> None:
    ds = simulate_riboseq_dataset(n_replicates=3, reads_per_sample=10000, seed=7)
    cal = calibrate_psite_offsets(ds.transcripts, ds.reads)
    tracks = build_coverage_tracks(ds.transcripts, ds.reads, cal.offsets)
    te = call_differential_te(ds, tracks, fdr_threshold=0.05)

    gene_map = {g.gene_symbol: g for g in te.genes}
    atf4 = gene_map["ATF4_SYN"]
    assert atf4.log2fc_te > 1.0
    assert atf4.qvalue_te < 0.05

    stall1 = gene_map["STALL1_SYN"]
    assert stall1.log2fc_te < -0.7

    # Planted stalls should be recovered as significant pause sites.
    sig_genes = {s.gene_symbol for s in te.pause_sites if s.is_significant}
    assert "STALL1_SYN" in sig_genes or "STALL2_SYN" in sig_genes
    assert sum(te.quadrant_counts.values()) == len(te.genes)
