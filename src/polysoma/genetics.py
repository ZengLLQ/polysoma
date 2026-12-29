"""Codon genetics, wobble pairing matrices, and bias estimators.

Implements standard genetic-code utilities, synonymous degeneracy tables,
Wright's Effective Number of Codons (ENC), Relative Synonymous Codon Usage
(RSCU), Sharp-Li Codon Adaptation Index (CAI), dos Reis tRNA Adaptation Index
(tAI) with Crick wobble affinity penalties, Codon Stabilization Coefficients
(CSC), Coleman dicodon Codon-Pair Scores (CPS), and a deterministic synthetic
transcriptome generator spanning canonical CDS, uORF, dORF, and lncRNA loci.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Standard RNA genetic code (64 codons -> single-letter amino acid, '*' stop).
GENETIC_CODE: Dict[str, str] = {
    "UUU": "F", "UUC": "F", "UUA": "L", "UUG": "L",
    "CUU": "L", "CUC": "L", "CUA": "L", "CUG": "L",
    "AUU": "I", "AUC": "I", "AUA": "I", "AUG": "M",
    "GUU": "V", "GUC": "V", "GUA": "V", "GUG": "V",
    "UCU": "S", "UCC": "S", "UCA": "S", "UCG": "S",
    "CCU": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACU": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCU": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "UAU": "Y", "UAC": "Y", "UAA": "*", "UAG": "*",
    "CAU": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAU": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAU": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "UGU": "C", "UGC": "C", "UGA": "*", "UGG": "W",
    "CGU": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGU": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGU": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

ALL_CODONS: Tuple[str, ...] = tuple(sorted(GENETIC_CODE.keys()))
SENSE_CODONS: Tuple[str, ...] = tuple(c for c in ALL_CODONS if GENETIC_CODE[c] != "*")
STOP_CODONS: Tuple[str, ...] = ("UAA", "UAG", "UGA")
NEAR_COGNATE_STARTS: Tuple[str, ...] = ("CUG", "GUG", "UUG", "ACG")

AA_TO_CODONS: Dict[str, Tuple[str, ...]] = {}
for _codon, _aa in GENETIC_CODE.items():
    AA_TO_CODONS.setdefault(_aa, ())
    AA_TO_CODONS[_aa] = AA_TO_CODONS[_aa] + (_codon,)
for _aa in list(AA_TO_CODONS.keys()):
    AA_TO_CODONS[_aa] = tuple(sorted(AA_TO_CODONS[_aa]))

_COMPLEMENT_RNA = str.maketrans("ACGU", "UGCA")

# Representative human cytoplasmic tRNA gene copy numbers (GtRNAdb-inspired).
HUMAN_TRNA_COPY_NUMBERS: Dict[str, int] = {
    "UUU": 0, "UUC": 10, "UUA": 7, "UUG": 6,
    "CUU": 10, "CUC": 0, "CUA": 3, "CUG": 10,
    "AUU": 14, "AUC": 3, "AUA": 5, "AUG": 20,
    "GUU": 11, "GUC": 0, "GUA": 5, "GUG": 15,
    "UCU": 11, "UCC": 0, "UCA": 5, "UCG": 4,
    "CCU": 10, "CCC": 0, "CCA": 7, "CCG": 4,
    "ACU": 10, "ACC": 0, "ACA": 6, "ACG": 6,
    "GCU": 22, "GCC": 0, "GCA": 9, "GCG": 4,
    "UAU": 1, "UAC": 14, "CAU": 0, "CAC": 11,
    "CAA": 11, "CAG": 21, "AAU": 0, "AAC": 15,
    "AAA": 16, "AAG": 17, "GAU": 0, "GAC": 16,
    "GAA": 12, "GAG": 14, "UGU": 0, "UGC": 19,
    "UGG": 9, "CGU": 7, "CGC": 0, "CGA": 6,
    "CGG": 5, "AGU": 0, "AGC": 8, "AGA": 6,
    "AGG": 6, "GGU": 0, "GGC": 15, "GGA": 9,
    "GGG": 7,
}

# Reference relative adaptiveness weights (w_c in (0, 1]) resembling human HEGs.
HUMAN_REFERENCE_WEIGHTS: Dict[str, float] = {
    "UUU": 0.62, "UUC": 1.00, "UUA": 0.19, "UUG": 0.34,
    "CUU": 0.35, "CUC": 0.56, "CUA": 0.18, "CUG": 1.00,
    "AUU": 0.58, "AUC": 1.00, "AUA": 0.28, "AUG": 1.00,
    "GUU": 0.42, "GUC": 0.55, "GUA": 0.23, "GUG": 1.00,
    "UCU": 0.68, "UCC": 0.94, "UCA": 0.46, "UCG": 0.24,
    "AGU": 0.52, "AGC": 1.00, "CCU": 0.85, "CCC": 1.00,
    "CCA": 0.78, "CCG": 0.34, "ACU": 0.64, "ACC": 1.00,
    "ACA": 0.68, "ACG": 0.36, "GCU": 0.76, "GCC": 1.00,
    "GCA": 0.60, "GCG": 0.31, "UAU": 0.66, "UAC": 1.00,
    "CAU": 0.58, "CAC": 1.00, "CAA": 0.38, "CAG": 1.00,
    "AAU": 0.71, "AAC": 1.00, "AAA": 0.69, "AAG": 1.00,
    "GAU": 0.74, "GAC": 1.00, "GAA": 0.66, "GAG": 1.00,
    "UGU": 0.68, "UGC": 1.00, "UGG": 1.00,
    "CGU": 0.40, "CGC": 0.92, "CGA": 0.34, "CGG": 0.88,
    "AGA": 0.96, "AGG": 1.00,
    "GGU": 0.50, "GGC": 1.00, "GGA": 0.74, "GGG": 0.71,
}

# Representative mRNA Codon Stabilization Coefficients (Presnyak et al. style).
HUMAN_CSC_TABLE: Dict[str, float] = {
    "UUU": -0.06, "UUC": 0.12, "UUA": -0.18, "UUG": -0.05,
    "CUU": -0.04, "CUC": 0.08, "CUA": -0.14, "CUG": 0.16,
    "AUU": -0.03, "AUC": 0.15, "AUA": -0.17, "AUG": 0.05,
    "GUU": -0.04, "GUC": 0.09, "GUA": -0.16, "GUG": 0.15,
    "UCU": -0.05, "UCC": 0.10, "UCA": -0.09, "UCG": -0.02,
    "AGU": -0.07, "AGC": 0.09, "CCU": -0.03, "CCC": 0.09,
    "CCA": -0.06, "CCG": 0.02, "ACU": -0.04, "ACC": 0.13,
    "ACA": -0.08, "ACG": 0.03, "GCU": 0.04, "GCC": 0.16,
    "GCA": -0.05, "GCG": 0.05, "UAU": -0.07, "UAC": 0.11,
    "CAU": -0.06, "CAC": 0.09, "CAA": -0.10, "CAG": 0.12,
    "AAU": -0.09, "AAC": 0.10, "AAA": -0.08, "AAG": 0.12,
    "GAU": -0.02, "GAC": 0.14, "GAA": -0.06, "GAG": 0.11,
    "UGU": -0.08, "UGC": 0.08, "UGG": 0.03,
    "CGU": 0.02, "CGC": 0.11, "CGA": -0.15, "CGG": 0.06,
    "AGA": -0.07, "AGG": -0.02,
    "GGU": 0.04, "GGC": 0.15, "GGA": -0.05, "GGG": 0.06,
}

# dos Reis et al. (2004) eukaryotic wobble penalty matrix s_ij (0 = perfect match).
WOBBLE_PENALTIES_EUK: Dict[Tuple[str, str], float] = {
    ("A", "U"): 0.00, ("G", "C"): 0.00, ("C", "G"): 0.00, ("U", "A"): 0.00,
    ("G", "U"): 0.41, ("U", "G"): 0.68, ("I", "C"): 0.28, ("I", "A"): 0.9999,
    ("I", "U"): 0.00,
}

# Simplified eukaryotic baseline codon elongation rates (codons / s).
BASE_ELONGATION_RATES: Dict[str, float] = {
    c: float(2.5 + 11.5 * HUMAN_REFERENCE_WEIGHTS[c]) for c in SENSE_CODONS
}
# Known slow stalling codons (e.g., CGA/AGA/UUA/CUA/AUA).
BASE_ELONGATION_RATES["CGA"] = 1.6
BASE_ELONGATION_RATES["UUA"] = 2.1
BASE_ELONGATION_RATES["CUA"] = 2.2
BASE_ELONGATION_RATES["AUA"] = 2.4
BASE_ELONGATION_RATES["CCG"] = 2.8


@dataclass(frozen=True)
class TranscriptRecord:
    """Annotated mRNA or lncRNA transcript with UTR and CDS coordinates.

    Attributes
    ----------
    transcript_id : str
        Unique transcript identifier (e.g., ``"ENST0001_ACTB"``).
    gene_symbol : str
        Human-readable gene symbol.
    sequence : str
        Full RNA sequence in uppercase ``A/C/G/U``.
    cds_start : int
        Zero-based inclusive start coordinate of annotated main CDS, or ``-1``
        for non-coding transcripts.
    cds_end : int
        Zero-based exclusive end coordinate of annotated main CDS (includes
        stop codon), or ``-1`` for non-coding transcripts.
    category : str
        Biotype tag (``"protein_coding"``, ``"isr_target"``, ``"stalled"``,
        ``"uorf_bearing"``, or ``"lncrna"``).
    mrna_abundance : float
        Relative intracellular mRNA copy number / TPM-scaled weight.
    initiation_rate : float
        Basal translation initiation rate alpha (ribosomes / s).
    termination_rate : float
        Basal translation termination rate beta (ribosomes / s).
    metadata : dict
        Optional annotation payload (e.g., true planted uORF coordinates).
    """

    transcript_id: str
    gene_symbol: str
    sequence: str
    cds_start: int
    cds_end: int
    category: str = "protein_coding"
    mrna_abundance: float = 100.0
    initiation_rate: float = 0.25
    termination_rate: float = 0.90
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def has_cds(self) -> bool:
        """Return True if an annotated CDS span is present."""
        return self.cds_start >= 0 and self.cds_end > self.cds_start

    @property
    def cds_sequence(self) -> str:
        """Return the RNA sequence of the annotated CDS."""
        if not self.has_cds:
            return ""
        return self.sequence[self.cds_start:self.cds_end]

    @property
    def cds_codons(self) -> List[str]:
        """Return the list of in-frame codons inside the annotated CDS."""
        return split_codons(self.cds_sequence)

    @property
    def utr5(self) -> str:
        """Return the 5'-UTR RNA sequence."""
        if not self.has_cds:
            return self.sequence
        return self.sequence[:self.cds_start]

    @property
    def utr3(self) -> str:
        """Return the 3'-UTR RNA sequence."""
        if not self.has_cds:
            return ""
        return self.sequence[self.cds_end:]


@dataclass(frozen=True)
class CodonMetrics:
    """Comprehensive codon-usage and nucleotide-composition summary."""

    n_codons: int
    gc_content: float
    gc3_content: float
    uridine_fraction: float
    cpg_obs_exp: float
    upa_obs_exp: float
    cai: float
    tai: float
    enc: float
    mean_csc: float
    mean_cps: float
    mean_elongation_rate: float


def normalize_rna(sequence: str) -> str:
    """Normalize a DNA or RNA sequence into uppercase ``A/C/G/U``.

    Parameters
    ----------
    sequence : str
        Input nucleotide sequence. Whitespace is stripped.

    Returns
    -------
    str
        Validated uppercase RNA sequence.

    Raises
    ------
    ValueError
        If any character outside ``{A, C, G, T, U}`` is encountered.
    """
    cleaned = "".join(sequence.split()).upper().replace("T", "U")
    invalid = sorted(set(cleaned) - {"A", "C", "G", "U"})
    if invalid:
        raise ValueError(f"Invalid nucleotide symbols encountered: {invalid}")
    return cleaned


def reverse_complement_rna(sequence: str) -> str:
    """Compute the reverse complement of an RNA sequence."""
    return normalize_rna(sequence).translate(_COMPLEMENT_RNA)[::-1]


def split_codons(rna_seq: str, drop_trailing_partial: bool = True) -> List[str]:
    """Split an RNA sequence into consecutive in-frame triplets."""
    seq = normalize_rna(rna_seq)
    usable = (len(seq) // 3) * 3 if drop_trailing_partial else len(seq)
    return [seq[i:i + 3] for i in range(0, usable, 3) if i + 3 <= len(seq)]


def translate_rna(rna_seq: str, stop_at_first: bool = False) -> str:
    """Translate an RNA coding sequence into single-letter amino acids.

    Parameters
    ----------
    rna_seq : str
        RNA sequence (length should be a multiple of 3; trailing partial bases
        are ignored).
    stop_at_first : bool, default=False
        If True, halt translation immediately upon encountering the first stop
        codon (excluding ``'*'``).

    Returns
    -------
    str
        Translated amino-acid string.
    """
    codons = split_codons(rna_seq)
    aas: List[str] = []
    for codon in codons:
        aa = GENETIC_CODE[codon]
        if aa == "*" and stop_at_first:
            break
        aas.append(aa)
    return "".join(aas)


def verify_amino_acid_identity(seq_a: str, seq_b: str) -> bool:
    """Verify two CDS RNA sequences encode the exact same amino-acid chain."""
    return translate_rna(seq_a) == translate_rna(seq_b)


def compute_tai_weights(
    trna_copies: Optional[Mapping[str, int]] = None,
    s_penalties: Optional[Mapping[Tuple[str, str], float]] = None,
) -> Dict[str, float]:
    """Compute dos Reis et al. (2004) tAI relative adaptiveness weights ``w_c``.

    For each sense codon ``c`` with third nucleotide ``b3``, its absolute
    adaptiveness is:

    .. math::

        W_c = \\sum_{t \\text{ matching } c} (1 - s_{t_1, b_3}) \\, \\mathrm{tGCN}_t

    Normalized by ``max(W_c)`` with missing zero-weight codons replaced by the
    geometric mean of nonzero weights.
    """
    copies = HUMAN_TRNA_COPY_NUMBERS if trna_copies is None else trna_copies
    s_map = WOBBLE_PENALTIES_EUK if s_penalties is None else s_penalties
    w_abs: Dict[str, float] = {}
    purines = {"A", "G"}

    for codon in SENSE_CODONS:
        prefix = codon[:2]
        b3 = codon[2]
        total = 0.0
        for ac_codon in SENSE_CODONS:
            if ac_codon[:2] != prefix:
                continue
            gcn = float(copies.get(ac_codon, 0))
            if gcn <= 0.0:
                continue
            # Anticodon wobble base (5' of anticodon) pairs with codon b3.
            wobble_base = ac_codon[2].translate(_COMPLEMENT_RNA)
            # Eukaryotic A34->I34 editing for INN decoding families (4/3-box).
            if wobble_base == "A" and prefix not in {"AU", "UU", "UA", "CA", "AA", "GA", "UG"}:
                eff_base = "I"
            else:
                eff_base = wobble_base
            penalty = s_map.get((eff_base, b3), 1.0)
            # Disallow unsupported purine-purine non-inosine mismatches.
            if eff_base in purines and b3 in purines and (eff_base, b3) not in s_map:
                penalty = 1.0
            total += max(0.0, 1.0 - penalty) * gcn
        w_abs[codon] = total

    max_w = max(w_abs.values()) if w_abs else 1.0
    if max_w <= 0.0:
        return {c: 1.0 for c in SENSE_CODONS}
    rel = {c: v / max_w for c, v in w_abs.items()}
    nonzero = [v for v in rel.values() if v > 1e-12]
    gmean = math.exp(sum(math.log(v) for v in nonzero) / len(nonzero)) if nonzero else 0.5
    return {c: (v if v > 1e-12 else gmean) for c, v in rel.items()}


TAI_WEIGHTS_HUMAN: Dict[str, float] = compute_tai_weights()


def compute_rscu(rna_seq: str) -> Dict[str, float]:
    """Compute Relative Synonymous Codon Usage (RSCU) for every sense codon."""
    codons = [c for c in split_codons(rna_seq) if GENETIC_CODE[c] != "*"]
    counts: Dict[str, int] = {c: 0 for c in SENSE_CODONS}
    for c in codons:
        counts[c] += 1
    rscu: Dict[str, float] = {}
    for aa, syn_codons in AA_TO_CODONS.items():
        if aa == "*":
            continue
        k = len(syn_codons)
        total = sum(counts[c] for c in syn_codons)
        if total == 0:
            for c in syn_codons:
                rscu[c] = 1.0
        else:
            for c in syn_codons:
                rscu[c] = (k * counts[c]) / float(total)
    return rscu


def compute_cai(
    rna_seq: str,
    weights: Optional[Mapping[str, float]] = None,
) -> float:
    """Compute Sharp & Li (1987) Codon Adaptation Index (geometric mean)."""
    ref = HUMAN_REFERENCE_WEIGHTS if weights is None else weights
    codons = [
        c for c in split_codons(rna_seq)
        if GENETIC_CODE[c] != "*" and len(AA_TO_CODONS[GENETIC_CODE[c]]) > 1
    ]
    if not codons:
        return 1.0
    log_sum = sum(math.log(max(1e-6, float(ref.get(c, 0.5)))) for c in codons)
    return float(math.exp(log_sum / len(codons)))


def compute_tai(
    rna_seq: str,
    weights: Optional[Mapping[str, float]] = None,
) -> float:
    """Compute the tRNA Adaptation Index (tAI) geometric mean over sense codons."""
    ref = TAI_WEIGHTS_HUMAN if weights is None else weights
    codons = [c for c in split_codons(rna_seq) if GENETIC_CODE[c] != "*"]
    if not codons:
        return 1.0
    log_sum = sum(math.log(max(1e-6, float(ref.get(c, 0.5)))) for c in codons)
    return float(math.exp(log_sum / len(codons)))


def compute_enc(rna_seq: str) -> float:
    """Compute Wright's (1990) Effective Number of Codons ``N_c in [20, 61]``."""
    codons = [c for c in split_codons(rna_seq) if GENETIC_CODE[c] != "*"]
    counts: Dict[str, int] = {c: 0 for c in SENSE_CODONS}
    for c in codons:
        counts[c] += 1

    f_by_k: Dict[int, List[float]] = {2: [], 3: [], 4: [], 6: []}
    for aa, syn_codons in AA_TO_CODONS.items():
        if aa == "*":
            continue
        k = len(syn_codons)
        if k == 1:
            continue
        n = sum(counts[c] for c in syn_codons)
        if n <= 1:
            continue
        p_sq = sum((counts[c] / float(n)) ** 2 for c in syn_codons)
        f_hat = (n * p_sq - 1.0) / (n - 1.0)
        f_by_k[k].append(max(1.0 / k, min(1.0, f_hat)))

    def _safe_mean(vals: Sequence[float], k_deg: int) -> float:
        return float(np.mean(vals)) if vals else (1.0 / k_deg)

    f2 = _safe_mean(f_by_k[2], 2)
    f4 = _safe_mean(f_by_k[4], 4)
    f6 = _safe_mean(f_by_k[6], 6)
    f3 = float(np.mean(f_by_k[3])) if f_by_k[3] else 0.5 * (f2 + f4)

    nc = 2.0 + 9.0 / f2 + 1.0 / f3 + 5.0 / f4 + 3.0 / f6
    return float(max(20.0, min(61.0, nc)))


def build_default_cps_table() -> Dict[Tuple[str, str], float]:
    """Construct a physically grounded Coleman-style dicodon CPS matrix.

    Positive values favor efficient adjacent codon pairs; negative values
    penalize known inhibitory dicodon pairings (such as ``CG``-bridging pairs
    and dual-proline/arginine wobble stacks).
    """
    cps: Dict[Tuple[str, str], float] = {}
    for c1 in SENSE_CODONS:
        for c2 in SENSE_CODONS:
            score = 0.0
            if c1[2] == "C" and c2[0] == "G":
                score -= 0.35
            if c1[2] == "U" and c2[0] == "A":
                score -= 0.22
            if c1 in {"CGA", "CGG"} and c2 in {"CGA", "CCG", "CGG"}:
                score -= 0.55
            if c1 in {"CCG", "CCU"} and c2 in {"CCG", "CCU"}:
                score -= 0.20
            w1 = HUMAN_REFERENCE_WEIGHTS[c1]
            w2 = HUMAN_REFERENCE_WEIGHTS[c2]
            score += 0.25 * (w1 * w2 - 0.5)
            cps[(c1, c2)] = float(score)
    return cps


DEFAULT_CPS_TABLE: Dict[Tuple[str, str], float] = build_default_cps_table()


def compute_dicodon_cps(
    rna_seq: str,
    cps_table: Optional[Mapping[Tuple[str, str], float]] = None,
) -> float:
    """Compute the mean Coleman Codon-Pair Score (CPS) over adjacent sense pairs."""
    table = DEFAULT_CPS_TABLE if cps_table is None else cps_table
    codons = [c for c in split_codons(rna_seq) if GENETIC_CODE[c] != "*"]
    if len(codons) < 2:
        return 0.0
    scores = [table.get((codons[i], codons[i + 1]), 0.0) for i in range(len(codons) - 1)]
    return float(np.mean(scores))


def compute_dinucleotide_ratio(rna_seq: str, dinuc: str) -> float:
    """Compute observed/expected dinucleotide odds ratio (e.g., ``'CG'``, ``'UA'``)."""
    seq = normalize_rna(rna_seq)
    if len(seq) < 2:
        return 1.0
    norm_di = normalize_rna(dinuc)
    a, b = norm_di[0], norm_di[1]
    n = float(len(seq))
    p_a = seq.count(a) / n
    p_b = seq.count(b) / n
    expected = p_a * p_b * (n - 1.0)
    if expected <= 1e-9:
        return 0.0
    obs = sum(1 for i in range(len(seq) - 1) if seq[i] == a and seq[i + 1] == b)
    return float(obs / expected)


def codon_elongation_rates(
    rna_seq: str,
    trna_scale: Optional[Mapping[str, float]] = None,
    stall_positions: Optional[Mapping[int, float]] = None,
) -> np.ndarray:
    """Map coding-sequence sense codons to elongation rates ``lambda_i`` (codons/s)."""
    codons = [c for c in split_codons(rna_seq) if GENETIC_CODE[c] != "*"]
    rates = np.empty(len(codons), dtype=float)
    for idx, codon in enumerate(codons):
        base = BASE_ELONGATION_RATES[codon]
        if trna_scale is not None:
            base *= float(trna_scale.get(codon, 1.0))
        if stall_positions is not None and idx in stall_positions:
            base *= float(stall_positions[idx])
        rates[idx] = max(0.05, base)
    return rates


def compute_codon_metrics(rna_seq: str) -> CodonMetrics:
    """Compute the full panel of codon bias and compositional metrics."""
    seq = normalize_rna(rna_seq)
    codons = [c for c in split_codons(seq) if GENETIC_CODE[c] != "*"]
    n_codons = len(codons)
    if n_codons == 0:
        return CodonMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 61.0, 0.0, 0.0, 0.0)
    cds_clean = "".join(codons)
    gc = (cds_clean.count("G") + cds_clean.count("C")) / float(len(cds_clean))
    gc3 = sum(1 for c in codons if c[2] in {"G", "C"}) / float(n_codons)
    u_frac = cds_clean.count("U") / float(len(cds_clean))
    cpg = compute_dinucleotide_ratio(cds_clean, "CG")
    upa = compute_dinucleotide_ratio(cds_clean, "UA")
    cai = compute_cai(cds_clean)
    tai = compute_tai(cds_clean)
    enc = compute_enc(cds_clean)
    csc = float(np.mean([HUMAN_CSC_TABLE[c] for c in codons]))
    cps = compute_dicodon_cps(cds_clean)
    rates = codon_elongation_rates(cds_clean)
    return CodonMetrics(
        n_codons=n_codons,
        gc_content=float(gc),
        gc3_content=float(gc3),
        uridine_fraction=float(u_frac),
        cpg_obs_exp=cpg,
        upa_obs_exp=upa,
        cai=cai,
        tai=tai,
        enc=enc,
        mean_csc=csc,
        mean_cps=cps,
        mean_elongation_rate=float(np.mean(rates)),
    )


def _sample_codon(aa: str, rng: np.random.Generator, optimality: float) -> str:
    """Sample a synonymous codon biased by ``optimality in [0, 1]``."""
    syns = AA_TO_CODONS[aa]
    if len(syns) == 1:
        return syns[0]
    raw = np.array([HUMAN_REFERENCE_WEIGHTS[c] for c in syns], dtype=float)
    exponent = 4.0 * (optimality - 0.5)
    weights = np.power(np.clip(raw, 1e-3, 1.0), exponent)
    probs = weights / weights.sum()
    return str(rng.choice(syns, p=probs))


def _random_utr(length: int, rng: np.random.Generator, gc_prob: float = 0.52) -> str:
    """Generate a random UTR avoiding accidental in-frame AUG triplets."""
    p_gc = gc_prob / 2.0
    p_au = (1.0 - gc_prob) / 2.0
    bases = np.array(["A", "C", "G", "U"])
    probs = np.array([p_au, p_gc, p_gc, p_au])
    chars = list(rng.choice(bases, size=length, p=probs))
    for i in range(0, max(0, length - 2)):
        if chars[i] == "A" and chars[i + 1] == "U" and chars[i + 2] == "G":
            chars[i + 1] = "C"
    return "".join(chars)


def _make_cds(
    aa_length: int,
    rng: np.random.Generator,
    optimality: float,
    stall_idx: Optional[int] = None,
) -> str:
    """Create a synthetic CDS starting with AUG and ending with UAA/UAG/UGA."""
    aa_pool = list("ACDEFGHIKLMNPQRSTVWY")
    aas = [str(rng.choice(aa_pool)) for _ in range(aa_length - 2)]
    codons = ["AUG"]
    for i, aa in enumerate(aas):
        if stall_idx is not None and i + 1 == stall_idx:
            codons.append("CGA")
        else:
            codons.append(_sample_codon(aa, rng, optimality))
    codons.append(str(rng.choice(STOP_CODONS)))
    return "".join(codons)


def generate_synthetic_transcriptome(
    n_genes: int = 24,
    seed: int = 7,
) -> List[TranscriptRecord]:
    """Generate a realistic benchmark transcriptome with diverse regulatory archetypes.

    Includes high-expression housekeeping genes, uORF-bearing ISR regulators
    (e.g., ``ATF4_SYN``), slow-codon stalled transcripts, a dual-coding ``-1 PRF``
    candidate, a buffered transcript, and non-coding ``lncRNA`` decoys.
    """
    rng = np.random.default_rng(seed)
    records: List[TranscriptRecord] = []

    archetypes = [
        ("ATF4_SYN", "isr_target", 96, 0.58, 120.0, 0.14, 0.90, True, None),
        ("GAPDH_SYN", "protein_coding", 90, 0.92, 340.0, 0.42, 1.10, False, None),
        ("ACTB_SYN", "protein_coding", 84, 0.88, 280.0, 0.36, 1.05, False, None),
        ("STALL1_SYN", "stalled", 88, 0.65, 110.0, 0.28, 0.90, False, 42),
        ("STALL2_SYN", "stalled", 82, 0.55, 95.0, 0.26, 0.85, False, 35),
        ("UORF1_SYN", "uorf_bearing", 86, 0.72, 130.0, 0.20, 0.95, True, None),
        ("LNCRNA1", "lncrna", 0, 0.45, 70.0, 0.02, 0.90, False, None),
        ("LNCRNA2", "lncrna", 0, 0.45, 60.0, 0.02, 0.90, False, None),
    ]

    for idx in range(n_genes):
        if idx < len(archetypes):
            sym, cat, cds_aa, opt, abund, alpha, beta, add_uorf, stall = archetypes[idx]
        else:
            sym = f"GENE{idx + 1:02d}"
            cat = "uorf_bearing" if idx % 6 == 0 else (
                "stalled" if idx % 5 == 0 else "protein_coding"
            )
            cds_aa = int(rng.integers(60, 115))
            opt = float(rng.uniform(0.35, 0.92))
            abund = float(np.exp(rng.uniform(math.log(40.0), math.log(260.0))))
            alpha = float(rng.uniform(0.10, 0.38))
            beta = float(rng.uniform(0.70, 1.25))
            add_uorf = cat == "uorf_bearing"
            stall = int(cds_aa // 2) if cat == "stalled" else None

        tid = f"TX{idx + 1:04d}_{sym}"
        if cat == "lncrna":
            seq = _random_utr(260, rng, gc_prob=0.48)
            records.append(
                TranscriptRecord(
                    transcript_id=tid,
                    gene_symbol=sym,
                    sequence=seq,
                    cds_start=-1,
                    cds_end=-1,
                    category=cat,
                    mrna_abundance=abund,
                    initiation_rate=alpha,
                    termination_rate=beta,
                )
            )
            continue

        utr5_len = int(rng.integers(60, 96)) if not add_uorf else 120
        utr5_list = list(_random_utr(utr5_len, rng))
        meta: Dict[str, object] = {}
        if add_uorf:
            # Plant a well-defined upstream ORF inside the 5'-UTR.
            u_start = 18
            u_codons = ["AUG"] + [_sample_codon(aa, rng, 0.6) for aa in "KLVAGD"] + ["UGA"]
            u_seq = "".join(u_codons)
            utr5_list[u_start:u_start + len(u_seq)] = list(u_seq)
            # Strong Kozak flanking motif around uORF start.
            utr5_list[u_start - 3] = "A"
            utr5_list[u_start + 3] = "G"
            meta["uorf_span"] = (u_start, u_start + len(u_seq))
        # Ensure strong Kozak context at the main AUG.
        utr5_list[-3:] = list("ACC")
        utr5 = "".join(utr5_list)
        cds = _make_cds(cds_aa, rng, opt, stall_idx=stall)
        # Guarantee strong +4G after AUG for realistic scanning recognition.
        utr3 = _random_utr(int(rng.integers(48, 72)), rng)
        if stall is not None:
            meta["planted_stall_codon"] = stall
        seq = utr5 + cds + utr3
        records.append(
            TranscriptRecord(
                transcript_id=tid,
                gene_symbol=sym,
                sequence=seq,
                cds_start=len(utr5),
                cds_end=len(utr5) + len(cds),
                category=cat,
                mrna_abundance=abund,
                initiation_rate=alpha,
                termination_rate=beta,
                metadata=meta,
            )
        )
    return records
