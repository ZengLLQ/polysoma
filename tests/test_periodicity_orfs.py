"""Tests for P-site offset calibration, 3-nt periodicity, and ORF/uORF discovery."""

from __future__ import annotations

import numpy as np

from polysoma.io_formats import simulate_riboseq_dataset
from polysoma.orf_discovery import (
    benjamini_hochberg,
    discover_orfs,
    ribotricer_phase_score,
    score_kozak_context,
)
from polysoma.periodicity import (
    aggregate_codon_coverage,
    build_coverage_tracks,
    calibrate_psite_offsets,
)


def test_psite_offset_recovery_and_periodicity() -> None:
    ds = simulate_riboseq_dataset(n_replicates=3, reads_per_sample=9000, seed=7)
    cal = calibrate_psite_offsets(ds.transcripts, ds.reads)
    # Dominant 28-30 nt RNase I footprints must recover exact planted offsets.
    for ln in (28, 29, 30):
        assert cal.offsets[ln] == ds.true_offsets[ln]
    assert cal.frame_fractions[0] > 0.72
    assert cal.fft_periodicity_ratio > 0.25
    assert cal.rayleigh_r > 0.55
    assert cal.frame_pvalue < 1e-10


def test_coverage_tracks_and_codon_aggregation() -> None:
    ds = simulate_riboseq_dataset(n_replicates=2, reads_per_sample=4000, seed=13)
    cal = calibrate_psite_offsets(ds.transcripts, ds.reads)
    tracks = build_coverage_tracks(ds.transcripts, ds.reads, cal.offsets)
    tx = ds.transcripts[1]
    tr = tracks[tx.transcript_id]
    assert tr.psite_total.shape == (len(tx.sequence),)
    assert tr.asite_total.shape == (len(tx.sequence),)
    codon_cov = aggregate_codon_coverage(tr, tx.cds_start, tx.cds_end)
    assert len(codon_cov) == (tx.cds_end - tx.cds_start) // 3
    assert codon_cov.sum() == tr.psite_total[tx.cds_start:tx.cds_end].sum()


def test_kozak_bh_and_ribotricer_scores() -> None:
    strong = "GCCACCAUGG"
    weak = "UUUUUUAUGU"
    assert score_kozak_context(strong, 6) > score_kozak_context(weak, 6)
    qs = benjamini_hochberg([0.001, 0.02, 0.5, 0.8])
    assert qs[0] <= qs[1] <= qs[2] <= qs[3]
    assert np.all((qs >= 0.0) & (qs <= 1.0))

    perfect_mat = np.array([[10.0, 0.0, 0.0], [5.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    uniform_mat = np.array([[5.0, 5.0, 5.0], [4.0, 4.0, 4.0]])
    assert abs(ribotricer_phase_score(perfect_mat) - 1.0) < 1e-12
    assert ribotricer_phase_score(uniform_mat) < 0.65


def test_discover_orfs_recovers_canonical_and_uorfs() -> None:
    ds = simulate_riboseq_dataset(n_replicates=3, reads_per_sample=10000, seed=7)
    cal = calibrate_psite_offsets(ds.transcripts, ds.reads)
    tracks = build_coverage_tracks(ds.transcripts, ds.reads, cal.offsets)
    orfs = discover_orfs(ds.transcripts, tracks, fdr_threshold=0.05)

    canonical_called = [o for o in orfs if o.is_translated and o.orf_type == "canonical"]
    uorfs_called = [o for o in orfs if o.is_translated and o.orf_type == "uORF"]
    lncrna_called = [o for o in orfs if o.is_translated and o.orf_type == "lncrna_orf"]
    assert len(canonical_called) >= 12
    assert len(uorfs_called) >= 1
    # Unphased lncRNA decoys should not produce widespread false calls.
    assert len(lncrna_called) == 0
