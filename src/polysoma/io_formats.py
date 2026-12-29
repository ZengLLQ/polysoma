"""Sequence/annotation I/O, JSON/CSV serialization, and Ribo-seq simulation.

Provides dependency-free FASTA and GFF3 parsers/writers, deterministic JSON/CSV
telemetry exporters, and a physically grounded ribosome profiling + paired
RNA-seq simulator driven directly by codon-level elongation dwell times,
read-length-dependent RNase I footprinting offsets, 3-nt phasing noise, stall
spikes, uORF occupancy, and Negative Binomial biological replicate dispersion.
"""

from __future__ import annotations

import csv
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from polysoma.genetics import (
    TranscriptRecord,
    codon_elongation_rates,
    generate_synthetic_transcriptome,
    normalize_rna,
)

# Ground-truth P-site offsets per footprint length (typical RNase I profile).
TRUE_PSITE_OFFSETS: Dict[int, int] = {
    26: 10,
    27: 11,
    28: 12,
    29: 12,
    30: 12,
    31: 13,
    32: 14,
}


@dataclass(frozen=True)
class RiboRead:
    """Single mapped ribosome-protected fragment (RPF) read.

    Attributes
    ----------
    transcript_id : str
        Identifier of the mapped transcript.
    pos_5p : int
        Zero-based coordinate of the fragment's 5' end along the transcript.
    length : int
        Footprint length in nucleotides (typically 26-32 nt).
    sample : str
        Sample identifier (e.g., ``"ctrl_1"``, ``"stress_2"``).
    condition : str
        Experimental condition label (``"control"`` or ``"stress"``).
    """

    transcript_id: str
    pos_5p: int
    length: int
    sample: str
    condition: str


@dataclass(frozen=True)
class RiboDataset:
    """Paired transcriptome, Ribo-seq footprint reads, and gene-level count tables."""

    transcripts: List[TranscriptRecord]
    reads: List[RiboRead]
    samples: List[str]
    conditions: Dict[str, str]
    rna_counts: Dict[str, np.ndarray]
    ribo_counts: Dict[str, np.ndarray]
    true_offsets: Dict[int, int]
    true_log2fc_te: Dict[str, float]
    true_log2fc_rna: Dict[str, float]
    true_stalls: Dict[str, int]


def write_fasta(records: Sequence[TranscriptRecord], path: str | Path, width: int = 80) -> None:
    """Write transcripts to a plain or gzipped FASTA file."""
    target = Path(path)
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "wt", encoding="ascii") as handle:
        for rec in records:
            handle.write(f">{rec.transcript_id} gene={rec.gene_symbol} cat={rec.category}\n")
            for i in range(0, len(rec.sequence), width):
                handle.write(rec.sequence[i:i + width] + "\n")


def read_fasta(path: str | Path) -> Dict[str, str]:
    """Read a plain or gzipped FASTA file into an ordered ``{id: rna_seq}`` dict."""
    target = Path(path)
    opener = gzip.open if target.suffix == ".gz" else open
    seqs: Dict[str, List[str]] = {}
    current: Optional[str] = None
    with opener(target, "rt", encoding="ascii") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                current = line[1:].split()[0]
                seqs[current] = []
            elif current is not None:
                seqs[current].append(line)
    return {k: normalize_rna("".join(v)) for k, v in seqs.items()}


def write_gff3(records: Sequence[TranscriptRecord], path: str | Path) -> None:
    """Write transcript CDS/UTR coordinates in minimal GFF3 format."""
    target = Path(path)
    with open(target, "w", encoding="ascii", newline="\n") as handle:
        handle.write("##gff-version 3\n")
        for rec in records:
            n = len(rec.sequence)
            handle.write(
                f"{rec.transcript_id}\tpolysoma\ttranscript\t1\t{n}\t.\t+\t.\t"
                f"ID={rec.transcript_id};Name={rec.gene_symbol};biotype={rec.category}\n"
            )
            if rec.has_cds:
                handle.write(
                    f"{rec.transcript_id}\tpolysoma\tCDS\t{rec.cds_start + 1}\t{rec.cds_end}"
                    f"\t.\t+\t0\tParent={rec.transcript_id}\n"
                )


def read_gff3_cds(path: str | Path) -> Dict[str, Tuple[int, int]]:
    """Parse 0-based ``(cds_start, cds_end)`` spans from a GFF3 file."""
    spans: Dict[str, Tuple[int, int]] = {}
    with open(path, "r", encoding="ascii") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] != "CDS":
                continue
            seqid = parts[0]
            start = int(parts[3]) - 1
            end = int(parts[4])
            spans[seqid] = (start, end)
    return spans


def export_json(payload: Mapping[str, Any], path: str | Path) -> None:
    """Export structured results to ASCII-safe formatted JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="ascii") as handle:
        json.dump(
            payload,
            handle,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            default=_json_default,
        )
        handle.write("\n")


def export_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """Export tabular records to an ASCII CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        target.write_text("", encoding="ascii")
        return
    fieldnames = list(rows[0].keys())
    with open(target, "w", encoding="ascii", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _json_default(obj: Any) -> Any:
    """Convert NumPy scalars/arrays cleanly for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)


def _sample_nb(mu: float, dispersion: float, rng: np.random.Generator) -> int:
    """Sample a Negative Binomial count with mean ``mu`` and dispersion ``alpha``."""
    mu = max(1e-6, float(mu))
    if dispersion <= 1e-8:
        return int(rng.poisson(mu))
    r = 1.0 / dispersion
    lam = rng.gamma(shape=r, scale=mu / r)
    return int(rng.poisson(lam))


def simulate_riboseq_dataset(
    transcripts: Optional[Sequence[TranscriptRecord]] = None,
    n_replicates: int = 3,
    reads_per_sample: int = 12000,
    seed: int = 7,
    phasing_purity: float = 0.88,
    stall_boost: float = 6.5,
    dispersion: float = 0.04,
) -> RiboDataset:
    """Simulate a paired Ribo-seq + RNA-seq experiment with planted ground truth.

    Plants realistic:
    - Length-dependent P-site offsets matching :data:`TRUE_PSITE_OFFSETS`.
    - Active uORF translation on ``uorf_bearing`` and ``isr_target`` loci.
    - Strong single-codon stall spikes on ``stalled`` transcripts (amplified in
      the ``stress`` condition).
    - Differential translation efficiency (TE-only, mRNA-only, homodirectional,
      and translational buffering) across replicates.
    """
    rng = np.random.default_rng(seed)
    tx_list = (
        list(generate_synthetic_transcriptome(n_genes=24, seed=seed))
        if transcripts is None
        else list(transcripts)
    )

    samples = [f"ctrl_{i + 1}" for i in range(n_replicates)] + [
        f"stress_{i + 1}" for i in range(n_replicates)
    ]
    conditions = {s: ("control" if s.startswith("ctrl_") else "stress") for s in samples}
    length_choices = np.array([26, 27, 28, 29, 30, 31, 32])
    length_probs = np.array([0.05, 0.11, 0.24, 0.30, 0.18, 0.08, 0.04])

    true_log2fc_te: Dict[str, float] = {}
    true_log2fc_rna: Dict[str, float] = {}
    true_stalls: Dict[str, int] = {}

    for idx, tx in enumerate(tx_list):
        if tx.category == "isr_target":
            true_log2fc_rna[tx.transcript_id] = 0.4
            true_log2fc_te[tx.transcript_id] = 2.1
        elif tx.category == "stalled":
            true_log2fc_rna[tx.transcript_id] = 0.0
            true_log2fc_te[tx.transcript_id] = -1.6
            stall_meta = tx.metadata.get("planted_stall_codon")
            if isinstance(stall_meta, (int, float, str)):
                true_stalls[tx.transcript_id] = int(stall_meta)
        elif idx % 7 == 2 and tx.has_cds:
            # Translational buffering: RNA rises, TE drops to hold protein steady.
            true_log2fc_rna[tx.transcript_id] = 1.6
            true_log2fc_te[tx.transcript_id] = -1.5
        elif idx % 7 == 3 and tx.has_cds:
            # Pure mRNA-driven fold change (TE unchanged).
            true_log2fc_rna[tx.transcript_id] = 1.8
            true_log2fc_te[tx.transcript_id] = 0.0
        elif idx % 7 == 4 and tx.has_cds:
            # Homodirectional synergistic upregulation.
            true_log2fc_rna[tx.transcript_id] = 1.3
            true_log2fc_te[tx.transcript_id] = 1.4
        elif idx % 7 == 5 and tx.has_cds:
            # Pure TE-only translational repression.
            true_log2fc_rna[tx.transcript_id] = 0.0
            true_log2fc_te[tx.transcript_id] = -1.7
        else:
            true_log2fc_rna[tx.transcript_id] = float(rng.normal(0.0, 0.08))
            true_log2fc_te[tx.transcript_id] = float(rng.normal(0.0, 0.08))

    rna_counts: Dict[str, np.ndarray] = {}
    ribo_counts: Dict[str, np.ndarray] = {}
    reads: List[RiboRead] = []

    for tx in tx_list:
        n_s = len(samples)
        r_arr = np.zeros(n_s, dtype=int)
        f_arr = np.zeros(n_s, dtype=int)
        for s_idx, s_name in enumerate(samples):
            cond = conditions[s_name]
            is_stress = 1.0 if cond == "stress" else 0.0
            rna_fc = 2.0 ** (is_stress * true_log2fc_rna[tx.transcript_id])
            te_fc = 2.0 ** (is_stress * true_log2fc_te[tx.transcript_id])
            mu_rna = max(25.0, tx.mrna_abundance * 6.0 * rna_fc)
            base_te = 0.65 * (tx.initiation_rate / 0.25) if tx.has_cds else 0.05
            mu_ribo = max(8.0, mu_rna * base_te * te_fc)
            r_arr[s_idx] = _sample_nb(mu_rna, dispersion, rng)
            f_arr[s_idx] = _sample_nb(mu_ribo, dispersion, rng)
        rna_counts[tx.transcript_id] = r_arr
        ribo_counts[tx.transcript_id] = f_arr

    # Generate nucleotide-resolution footprint reads proportional to sample counts.
    for s_idx, s_name in enumerate(samples):
        cond = conditions[s_name]
        is_stress = cond == "stress"
        weights = np.array([float(ribo_counts[tx.transcript_id][s_idx]) for tx in tx_list])
        probs = weights / max(1.0, weights.sum())
        alloc = rng.multinomial(reads_per_sample, probs)

        for tx, n_reads in zip(tx_list, alloc):
            if n_reads <= 0:
                continue
            if not tx.has_cds:
                # Non-coding RNA: sparse unphased background fragments.
                max_p = max(1, len(tx.sequence) - 32)
                for p5 in rng.integers(0, max_p, size=n_reads):
                    ln = int(rng.choice(length_choices, p=length_probs))
                    reads.append(RiboRead(tx.transcript_id, int(p5), ln, s_name, cond))
                continue

            rates = codon_elongation_rates(tx.cds_sequence)
            dwell = 1.0 / np.clip(rates, 0.05, 50.0)
            # Mild 5' initiation ramp.
            ramp_len = min(15, len(dwell))
            dwell[:ramp_len] *= np.linspace(1.5, 1.0, ramp_len)
            if tx.transcript_id in true_stalls:
                st = min(len(dwell) - 2, true_stalls[tx.transcript_id])
                boost = stall_boost * (1.8 if is_stress else 0.7)
                dwell[st] *= boost
                if st > 10:
                    # Traffic queue shoulder behind stalled ribosome.
                    dwell[st - 10] *= 1.0 + 0.45 * boost
            # Exclude stop codon from elongation sampling except small termination peak.
            dwell[-1] *= 1.6
            codon_probs = dwell / dwell.sum()

            uorf_span = tx.metadata.get("uorf_span")
            uorf_frac = 0.0
            if isinstance(uorf_span, tuple):
                uorf_frac = 0.24 if (tx.category == "isr_target" and not is_stress) else 0.14
                if tx.category == "isr_target" and is_stress:
                    uorf_frac = 0.09

            n_uorf = int(round(n_reads * uorf_frac))
            n_cds = n_reads - n_uorf

            if n_cds > 0:
                chosen_codons = rng.choice(len(dwell), size=n_cds, p=codon_probs)
                lengths = rng.choice(length_choices, size=n_cds, p=length_probs)
                jitter_draws = rng.random(n_cds)
                for c_idx, ln_val, jd in zip(chosen_codons, lengths, jitter_draws):
                    ln = int(ln_val)
                    offset = TRUE_PSITE_OFFSETS[ln]
                    if jd < phasing_purity:
                        frame_shift = 0
                    elif jd < phasing_purity + 0.5 * (1.0 - phasing_purity):
                        frame_shift = 1
                    else:
                        frame_shift = 2
                    psite = tx.cds_start + 3 * int(c_idx) + frame_shift
                    pos_5p = psite - offset
                    if 0 <= pos_5p <= len(tx.sequence) - ln:
                        reads.append(RiboRead(tx.transcript_id, pos_5p, ln, s_name, cond))

            if n_uorf > 0 and isinstance(uorf_span, tuple):
                u_start, u_end = int(uorf_span[0]), int(uorf_span[1])
                n_u_codons = max(1, (u_end - u_start) // 3)
                u_codons = rng.integers(0, n_u_codons, size=n_uorf)
                lengths = rng.choice(length_choices, size=n_uorf, p=length_probs)
                for c_idx, ln_val in zip(u_codons, lengths):
                    ln = int(ln_val)
                    offset = TRUE_PSITE_OFFSETS[ln]
                    jitter = 0 if rng.random() < phasing_purity else int(rng.choice([1, 2]))
                    pos_5p = u_start + 3 * int(c_idx) + jitter - offset
                    if 0 <= pos_5p <= len(tx.sequence) - ln:
                        reads.append(RiboRead(tx.transcript_id, pos_5p, ln, s_name, cond))

    return RiboDataset(
        transcripts=tx_list,
        reads=reads,
        samples=samples,
        conditions=conditions,
        rna_counts=rna_counts,
        ribo_counts=ribo_counts,
        true_offsets=dict(TRUE_PSITE_OFFSETS),
        true_log2fc_te=true_log2fc_te,
        true_log2fc_rna=true_log2fc_rna,
        true_stalls=true_stalls,
    )
