"""Active ORF, uORF, dORF, and lncRNA translation discovery from P-site tracks.

Enumerates canonical (``AUG``) and near-cognate (``CUG``, ``GUG``, ``UUG``,
``ACG``) open reading frames, scores Kozak initiation context with a vertebrate
position-weight matrix, evaluates 3-nt translation periodicity using both a
paired codon-level Wilcoxon signed-rank test (RiboTISH-style), Ribotricer phase
cosine similarity, Poisson frame-0 likelihood-ratio test, start/stop step
enrichment, and Benjamini-Hochberg FDR control, then classifies every called
ORF against the annotated CDS coordinate frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy import stats

from polysoma.genetics import NEAR_COGNATE_STARTS, STOP_CODONS, TranscriptRecord, translate_rna
from polysoma.periodicity import CoverageTrack

# Log-odds Kozak matrix across positions [-6, -5, -4, -3, -2, -1, +4] around AUG.
_KOZAK_WEIGHTS: Dict[int, Dict[str, float]] = {
    -6: {"G": 0.45, "C": 0.05, "A": -0.15, "U": -0.35},
    -5: {"C": 0.35, "G": 0.15, "A": -0.20, "U": -0.30},
    -4: {"C": 0.55, "A": 0.05, "G": -0.20, "U": -0.40},
    -3: {"A": 0.90, "G": 0.80, "C": -0.75, "U": -0.95},
    -2: {"C": 0.35, "A": 0.15, "G": -0.20, "U": -0.30},
    -1: {"C": 0.60, "A": 0.05, "G": -0.25, "U": -0.40},
    4: {"G": 0.85, "A": 0.10, "C": -0.45, "U": -0.50},
}


@dataclass(frozen=True)
class ORFCandidate:
    """Scored candidate or validated actively translated open reading frame."""

    transcript_id: str
    gene_symbol: str
    start: int
    end: int
    start_codon: str
    orf_type: str
    length_aa: int
    kozak_score: float
    frame_counts: Tuple[float, float, float]
    frame0_fraction: float
    phase_score: float
    start_enrichment: float
    rpf_total: float
    rpf_per_codon: float
    wilcoxon_pvalue: float
    poisson_lrt_pvalue: float
    combined_pvalue: float
    qvalue: float
    is_translated: bool
    peptide_preview: str


def score_kozak_context(sequence: str, start_pos: int) -> float:
    """Compute a normalized Kozak initiation context score in ``[0, 1]``."""
    raw = 0.0
    max_raw = 0.0
    min_raw = 0.0
    for rel, table in _KOZAK_WEIGHTS.items():
        pos = start_pos + (rel - 1 if rel > 0 else rel)
        max_raw += max(table.values())
        min_raw += min(table.values())
        if 0 <= pos < len(sequence):
            raw += table.get(sequence[pos], 0.0)
    return float((raw - min_raw) / max(1e-9, max_raw - min_raw))


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving input order."""
    m = len(pvalues)
    if m == 0:
        return np.zeros(0, dtype=float)
    p_arr = np.clip(np.asarray(pvalues, dtype=float), 0.0, 1.0)
    order = np.argsort(p_arr)
    ranked = p_arr[order]
    q_ranked = np.empty(m, dtype=float)
    running = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * (m / float(i + 1))
        running = min(running, val)
        q_ranked[i] = min(1.0, running)
    out = np.empty(m, dtype=float)
    out[order] = q_ranked
    return out


def ribotricer_phase_score(frame_matrix: np.ndarray) -> float:
    """Compute Ribotricer cosine-like phase score over ``(n_codons, 3)`` matrix."""
    if frame_matrix.size == 0:
        return 0.0
    active = frame_matrix[frame_matrix.sum(axis=1) > 0.0]
    if len(active) == 0:
        return 0.0
    norms = np.linalg.norm(active, axis=1)
    cos_vals = np.where(norms > 0.0, active[:, 0] / norms, 0.0)
    return float(np.mean(cos_vals))


def _classify_orf(tx: TranscriptRecord, start: int, end: int) -> str:
    """Classify an ORF relative to the transcript's annotated main CDS."""
    if not tx.has_cds:
        return "lncrna_orf"
    if start == tx.cds_start and end == tx.cds_end:
        return "canonical"
    if end <= tx.cds_start:
        return "uORF"
    if start < tx.cds_start < end:
        return "ouORF"
    if start >= tx.cds_end:
        return "dORF"
    if start > tx.cds_start and end == tx.cds_end and (start - tx.cds_start) % 3 == 0:
        return "N-trunc"
    if start < tx.cds_start and end == tx.cds_end and (tx.cds_start - start) % 3 == 0:
        return "N-ext"
    return "internal"


def _enumerate_candidates(
    tx: TranscriptRecord,
    allow_near_cognate: bool = True,
    min_codons_uorf: int = 5,
    min_codons_other: int = 12,
    max_per_transcript: int = 6,
    track: CoverageTrack | None = None,
) -> List[Tuple[int, int, str]]:
    """Enumerate top candidate ORFs on a transcript (always including annotated CDS)."""
    seq = tx.sequence
    n = len(seq)
    valid_starts = {"AUG"} | (set(NEAR_COGNATE_STARTS) if allow_near_cognate else set())
    found: Dict[Tuple[int, int], Tuple[str, float]] = {}

    if tx.has_cds:
        sc = seq[tx.cds_start:tx.cds_start + 3]
        found[(tx.cds_start, tx.cds_end)] = (sc, 1e9)

    for frame in range(3):
        open_starts: List[Tuple[int, str]] = []
        for pos in range(frame, n - 2, 3):
            codon = seq[pos:pos + 3]
            if codon in valid_starts:
                open_starts.append((pos, codon))
            elif codon in STOP_CODONS and open_starts:
                end = pos + 3
                # Keep the best-supported/earliest start codon per stop codon.
                chosen_start, chosen_codon = open_starts[0]
                for st_pos, st_cod in open_starts:
                    if st_cod == "AUG":
                        chosen_start, chosen_codon = st_pos, st_cod
                        break
                span_codons = (end - chosen_start) // 3
                min_req = min_codons_uorf if (tx.has_cds and end <= tx.cds_start) else (
                    min_codons_other
                )
                if span_codons >= min_req:
                    key = (chosen_start, end)
                    if key not in found:
                        reads = float(track.psite_total[chosen_start:end].sum()) if track else 0.0
                        # Prefer AUG + strong coverage + upstream regulatory position.
                        bonus = 20.0 if chosen_codon == "AUG" else 0.0
                        if tx.has_cds and end <= tx.cds_start:
                            bonus += 10.0
                        found[key] = (chosen_codon, reads + bonus)
                open_starts.clear()

    ranked = sorted(found.items(), key=lambda item: item[1][1], reverse=True)
    return [(k[0], k[1], v[0]) for k, v in ranked[:max_per_transcript]]


def _score_single_orf(
    tx: TranscriptRecord,
    track: CoverageTrack,
    start: int,
    end: int,
    start_codon: str,
) -> ORFCandidate:
    """Compute periodicity statistics and significance tests for one ORF."""
    span = end - start
    n_codons = span // 3
    seg = track.psite_total[start:start + 3 * n_codons]
    mat = seg.reshape(n_codons, 3)
    f_sums = mat.sum(axis=0)
    f0, f1, f2 = float(f_sums[0]), float(f_sums[1]), float(f_sums[2])
    total = f0 + f1 + f2
    f0_frac = f0 / max(1.0, total)
    phase = ribotricer_phase_score(mat)

    # Start-codon onset enrichment vs interior mean.
    interior_mean = float(np.mean(mat[1:, 0])) if n_codons > 1 else 0.0
    start_enrich = float((mat[0, 0] + 0.5) / (interior_mean + 0.5))

    # Paired codon-level Wilcoxon signed-rank test: frame0 > 0.5*(frame1 + frame2).
    diff = mat[:, 0] - 0.5 * (mat[:, 1] + mat[:, 2])
    if np.count_nonzero(diff) >= 3:
        w_res = stats.wilcoxon(diff, alternative="greater", zero_method="wilcox")
        p_wilcox = float(w_res.pvalue)
    else:
        p_wilcox = 1.0

    # Poisson frame-0 likelihood ratio test vs uniform (1/3, 1/3, 1/3).
    if total >= 1.0:
        lam_null = total / 3.0
        ll_null = sum(f * math.log(max(1e-12, lam_null)) for f in (f0, f1, f2))
        ll_alt = sum(f * math.log(max(1e-12, f)) for f in (f0, f1, f2) if f > 0.0)
        # One-sided constraint: reject only if frame 0 exceeds uniform expectation.
        if f0 > lam_null:
            lrt = max(0.0, 2.0 * (ll_alt - ll_null))
            p_lrt = float(stats.chi2.sf(lrt, df=2))
        else:
            p_lrt = 1.0
    else:
        p_lrt = 1.0

    # Fisher's method combining Wilcoxon and Poisson LRT (clamped away from 0).
    p_comb_stat = -2.0 * (math.log(max(1e-300, p_wilcox)) + math.log(max(1e-300, p_lrt)))
    p_comb = float(stats.chi2.sf(p_comb_stat, df=4))

    pep = translate_rna(tx.sequence[start:end], stop_at_first=True)
    orf_type = _classify_orf(tx, start, end)
    kozak = score_kozak_context(tx.sequence, start)

    return ORFCandidate(
        transcript_id=tx.transcript_id,
        gene_symbol=tx.gene_symbol,
        start=start,
        end=end,
        start_codon=start_codon,
        orf_type=orf_type,
        length_aa=max(0, n_codons - 1),
        kozak_score=kozak,
        frame_counts=(f0, f1, f2),
        frame0_fraction=f0_frac,
        phase_score=phase,
        start_enrichment=start_enrich,
        rpf_total=total,
        rpf_per_codon=total / max(1.0, float(n_codons)),
        wilcoxon_pvalue=p_wilcox,
        poisson_lrt_pvalue=p_lrt,
        combined_pvalue=p_comb,
        qvalue=1.0,
        is_translated=False,
        peptide_preview=pep[:16],
    )


def discover_orfs(
    transcripts: Sequence[TranscriptRecord],
    tracks: Mapping[str, CoverageTrack],
    fdr_threshold: float = 0.05,
    min_rpf_total: float = 12.0,
    min_phase_score: float = 0.55,
    allow_near_cognate: bool = True,
) -> List[ORFCandidate]:
    """Discover and statistically validate actively translated ORFs transcriptome-wide."""
    raw_candidates: List[ORFCandidate] = []
    for tx in transcripts:
        track = tracks.get(tx.transcript_id)
        if track is None:
            continue
        spans = _enumerate_candidates(
            tx, allow_near_cognate=allow_near_cognate, track=track
        )
        for st, en, sc in spans:
            raw_candidates.append(_score_single_orf(tx, track, st, en, sc))

    qvals = benjamini_hochberg([c.combined_pvalue for c in raw_candidates])
    final: List[ORFCandidate] = []
    for cand, qv in zip(raw_candidates, qvals):
        f0, f1, f2 = cand.frame_counts
        is_aug = cand.start_codon == "AUG"
        phase_req = min_phase_score if is_aug else max(min_phase_score, 0.65)
        rpf_req = min_rpf_total if is_aug else max(min_rpf_total, 26.0)
        translated = bool(
            qv <= fdr_threshold
            and cand.rpf_total >= rpf_req
            and cand.phase_score >= phase_req
            and cand.frame0_fraction >= 0.45
            and f0 > max(f1, f2)
        )
        final.append(
            ORFCandidate(
                transcript_id=cand.transcript_id,
                gene_symbol=cand.gene_symbol,
                start=cand.start,
                end=cand.end,
                start_codon=cand.start_codon,
                orf_type=cand.orf_type,
                length_aa=cand.length_aa,
                kozak_score=cand.kozak_score,
                frame_counts=cand.frame_counts,
                frame0_fraction=cand.frame0_fraction,
                phase_score=cand.phase_score,
                start_enrichment=cand.start_enrichment,
                rpf_total=cand.rpf_total,
                rpf_per_codon=cand.rpf_per_codon,
                wilcoxon_pvalue=cand.wilcoxon_pvalue,
                poisson_lrt_pvalue=cand.poisson_lrt_pvalue,
                combined_pvalue=cand.combined_pvalue,
                qvalue=float(qv),
                is_translated=translated,
                peptide_preview=cand.peptide_preview,
            )
        )
    final.sort(key=lambda c: (not c.is_translated, c.qvalue, -c.rpf_total))
    return final
