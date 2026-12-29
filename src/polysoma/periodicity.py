"""Ribo-seq P-site offset calibration, 3-nt periodicity, and coverage tracks.

Infers read-length-stratified 5'-to-P-site offsets using metagene start-codon
deconvolution (combining frame-entropy minimization with canonical -12 nt prior
tie-breaking), quantifies 3-nt reading-frame periodicity via discrete Fourier
spectral coherence, Rayleigh circular phase concentration, and chi-square frame
uniformity tests, and builds nucleotide-resolution P-site and A-site coverage
arrays across every transcript.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from polysoma.genetics import TranscriptRecord
from polysoma.io_formats import RiboRead


@dataclass(frozen=True)
class CoverageTrack:
    """Nucleotide-resolution P-site and A-site ribosome coverage for one transcript."""

    transcript_id: str
    psite_total: np.ndarray
    asite_total: np.ndarray
    psite_by_condition: Dict[str, np.ndarray]
    asite_by_condition: Dict[str, np.ndarray]


@dataclass(frozen=True)
class CalibrationResult:
    """P-site calibration offsets and global 3-nt periodicity diagnostics."""

    offsets: Dict[int, int]
    read_length_counts: Dict[int, int]
    metagene_start: Dict[int, np.ndarray]
    metagene_stop: Dict[int, np.ndarray]
    metagene_window: Tuple[int, int]
    frame_counts: Tuple[int, int, int]
    frame_fractions: Tuple[float, float, float]
    fft_periodicity_ratio: float
    rayleigh_r: float
    rayleigh_mean_angle_rad: float
    frame_chi2: float
    frame_pvalue: float
    per_length_entropy: Dict[int, float]


def _shannon_entropy(counts: np.ndarray) -> float:
    """Compute base-2 Shannon entropy (bits) of a non-negative count vector."""
    total = float(counts.sum())
    if total <= 0.0:
        return math.log2(len(counts))
    probs = counts / total
    nonzero = probs[probs > 0.0]
    return float(-np.sum(nonzero * np.log2(nonzero)))


def calibrate_psite_offsets(
    transcripts: Sequence[TranscriptRecord],
    reads: Sequence[RiboRead],
    length_range: Tuple[int, int] = (26, 32),
    window: Tuple[int, int] = (-25, 45),
    candidate_offsets: Tuple[int, int] = (8, 17),
) -> CalibrationResult:
    """Infer length-specific P-site offsets and compute global 3-nt periodicity.

    For each footprint length ``L``, constructs the metagene 5'-end profile
    ``M_L[d]`` at relative positions ``d = pos_5p - cds_start``. The optimal
    offset ``delta_L`` maximizes the sharp step-onset score (post-start frame-0
    reads minus pre-start background) while minimizing in-frame Shannon entropy.
    """
    tx_map = {tx.transcript_id: tx for tx in transcripts if tx.has_cds}
    w_lo, w_hi = window
    span = w_hi - w_lo + 1
    lengths = list(range(length_range[0], length_range[1] + 1))

    meta_5p_start: Dict[int, np.ndarray] = {ln: np.zeros(span, dtype=float) for ln in lengths}
    meta_5p_stop: Dict[int, np.ndarray] = {ln: np.zeros(span, dtype=float) for ln in lengths}
    len_counts: Dict[int, int] = {ln: 0 for ln in lengths}

    for rd in reads:
        tx = tx_map.get(rd.transcript_id)
        if tx is None or rd.length not in meta_5p_start:
            continue
        len_counts[rd.length] += 1
        d_start = rd.pos_5p - tx.cds_start
        if w_lo <= d_start <= w_hi:
            meta_5p_start[rd.length][d_start - w_lo] += 1.0
        d_stop = rd.pos_5p - (tx.cds_end - 3)
        if w_lo <= d_stop <= w_hi:
            meta_5p_stop[rd.length][d_stop - w_lo] += 1.0

    offsets: Dict[int, int] = {}
    per_length_entropy: Dict[int, float] = {}
    off_lo, off_hi = candidate_offsets

    for ln in lengths:
        prof = meta_5p_start[ln]
        if prof.sum() < 15.0:
            # Canonical fallback centered near 12 nt for 29-30 nt footprints.
            offsets[ln] = max(off_lo, min(off_hi, int(round(12 + 0.5 * (ln - 29)))))
            per_length_entropy[ln] = math.log2(3.0)
            continue

        best_score = -1e18
        best_off = 12
        best_ent = math.log2(3.0)
        for off in range(off_lo, off_hi + 1):
            # Map relative 5' coordinate d -> relative P-site d_p = d + off.
            pre_sum = 0.0
            f0 = f1 = f2 = 0.0
            start_peak = 0.0
            for idx in range(span):
                d_p = (w_lo + idx) + off
                cnt = prof[idx]
                if cnt <= 0.0:
                    continue
                if -15 <= d_p < 0:
                    pre_sum += cnt
                elif 0 <= d_p < 33:
                    if d_p == 0:
                        start_peak += cnt
                    rem = d_p % 3
                    if rem == 0:
                        f0 += cnt
                    elif rem == 1:
                        f1 += cnt
                    else:
                        f2 += cnt
            frame_vec = np.array([f0, f1, f2], dtype=float)
            total_post = float(frame_vec.sum())
            if total_post <= 0.0:
                continue
            ent = _shannon_entropy(frame_vec)
            # Step-onset likelihood favors frame-0 enrichment strictly at d_p >= 0
            # with sharp start-codon alignment and weak prior around 12 nt.
            onset_ratio = (f0 - 0.5 * (f1 + f2)) / max(1.0, total_post)
            boundary_contrast = (start_peak + 0.35 * f0 - 1.4 * pre_sum) / max(
                1.0, total_post + pre_sum
            )
            prior_pen = 0.008 * ((off - (12.0 + 0.5 * (ln - 29.0))) ** 2)
            score = 1.6 * onset_ratio + 1.1 * boundary_contrast - 0.35 * ent - prior_pen
            if score > best_score:
                best_score = score
                best_off = off
                best_ent = ent
        offsets[ln] = best_off
        per_length_entropy[ln] = best_ent

    # Shift metagene profiles into calibrated P-site coordinates.
    meta_psite_start: Dict[int, np.ndarray] = {ln: np.zeros(span, dtype=float) for ln in lengths}
    meta_psite_stop: Dict[int, np.ndarray] = {ln: np.zeros(span, dtype=float) for ln in lengths}
    frame_counts = np.zeros(3, dtype=int)

    for rd in reads:
        tx = tx_map.get(rd.transcript_id)
        if tx is None or rd.length not in offsets:
            continue
        psite = rd.pos_5p + offsets[rd.length]
        dp_start = psite - tx.cds_start
        if w_lo <= dp_start <= w_hi:
            meta_psite_start[rd.length][dp_start - w_lo] += 1.0
        dp_stop = psite - (tx.cds_end - 3)
        if w_lo <= dp_stop <= w_hi:
            meta_psite_stop[rd.length][dp_stop - w_lo] += 1.0
        if tx.cds_start <= psite < tx.cds_end:
            frame_counts[(psite - tx.cds_start) % 3] += 1

    total_frames = max(1, int(frame_counts.sum()))
    frame_fracs = (
        float(frame_counts[0] / total_frames),
        float(frame_counts[1] / total_frames),
        float(frame_counts[2] / total_frames),
    )

    # Combined post-start profile for FFT 3-nt spectral coherence ratio.
    agg_start = np.sum(np.vstack(list(meta_psite_start.values())), axis=0)
    post_mask = (np.arange(w_lo, w_hi + 1) >= 0) & (np.arange(w_lo, w_hi + 1) < 39)
    post_sig = agg_start[post_mask]
    post_centered = post_sig - post_sig.mean()
    power = np.abs(np.fft.rfft(post_centered)) ** 2
    freqs = np.fft.rfftfreq(len(post_centered), d=1.0)
    if len(power) > 1 and float(power[1:].sum()) > 0.0:
        idx_3nt = int(np.argmin(np.abs(freqs - (1.0 / 3.0))))
        fft_ratio = float(power[idx_3nt] / power[1:].sum())
    else:
        fft_ratio = 0.0

    # Rayleigh circular vector over phase angles theta_k = 2*pi*k/3.
    angles = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0])
    vx = float(np.sum(frame_counts * np.cos(angles)))
    vy = float(np.sum(frame_counts * np.sin(angles)))
    rayleigh_r = float(math.hypot(vx, vy) / total_frames)
    mean_angle = float(math.atan2(vy, vx))

    expected = np.full(3, total_frames / 3.0, dtype=float)
    chi2_res = stats.chisquare(f_obs=frame_counts.astype(float), f_exp=expected)

    return CalibrationResult(
        offsets=offsets,
        read_length_counts=len_counts,
        metagene_start=meta_psite_start,
        metagene_stop=meta_psite_stop,
        metagene_window=window,
        frame_counts=(int(frame_counts[0]), int(frame_counts[1]), int(frame_counts[2])),
        frame_fractions=frame_fracs,
        fft_periodicity_ratio=fft_ratio,
        rayleigh_r=rayleigh_r,
        rayleigh_mean_angle_rad=mean_angle,
        frame_chi2=float(chi2_res.statistic),
        frame_pvalue=float(chi2_res.pvalue),
        per_length_entropy=per_length_entropy,
    )


def build_coverage_tracks(
    transcripts: Sequence[TranscriptRecord],
    reads: Sequence[RiboRead],
    offsets: Mapping[int, int],
    asite_shift: int = 3,
    default_offset: Optional[int] = None,
) -> Dict[str, CoverageTrack]:
    """Construct P-site and A-site nucleotide coverage tracks for all transcripts."""
    conditions = sorted({rd.condition for rd in reads}) or ["control"]
    tracks: Dict[str, CoverageTrack] = {}
    for tx in transcripts:
        n = len(tx.sequence)
        tracks[tx.transcript_id] = CoverageTrack(
            transcript_id=tx.transcript_id,
            psite_total=np.zeros(n, dtype=float),
            asite_total=np.zeros(n, dtype=float),
            psite_by_condition={c: np.zeros(n, dtype=float) for c in conditions},
            asite_by_condition={c: np.zeros(n, dtype=float) for c in conditions},
        )

    for rd in reads:
        tr = tracks.get(rd.transcript_id)
        if tr is None:
            continue
        off = offsets.get(rd.length, default_offset)
        if off is None:
            continue
        psite = rd.pos_5p + off
        asite = psite + asite_shift
        n = len(tr.psite_total)
        if 0 <= psite < n:
            tr.psite_total[psite] += 1.0
            tr.psite_by_condition[rd.condition][psite] += 1.0
        if 0 <= asite < n:
            tr.asite_total[asite] += 1.0
            tr.asite_by_condition[rd.condition][asite] += 1.0
    return tracks


def aggregate_codon_coverage(track: CoverageTrack, start: int, end: int) -> np.ndarray:
    """Aggregate in-frame P-site coverage into per-codon sums over ``[start, end)``."""
    span = max(0, end - start)
    n_codons = span // 3
    if n_codons == 0:
        return np.zeros(0, dtype=float)
    trimmed = track.psite_total[start:start + 3 * n_codons]
    return trimmed.reshape(n_codons, 3).sum(axis=1)
