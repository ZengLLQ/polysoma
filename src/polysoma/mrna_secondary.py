"""mRNA secondary structure folding via Turner-like MFE and McCaskill DP.

Implements a self-contained dynamic programming RNA secondary-structure engine
with:
1. Minimum Free Energy (``dG_37`` in kcal/mol) folding with Watson-Crick + GU
   wobble pairing, nearest-neighbor helix stacking bonuses, hairpin/bulge/
   internal-loop initiation penalties, and exact traceback to dot-bracket
   notation.
2. Numerically stabilized log-sum-exp **McCaskill inside-outside partition
   function** yielding exact base-pair probabilities ``P_ij in [0, 1]``
   (satisfying ``sum_j P_ij <= 1``) and per-nucleotide pairing entropy.
3. 5'-UTR / start-codon unfolding energy ``dG_unfold[-30, +30]`` predicting
   relative translation initiation rate ``alpha``, plus sliding-window CDS
   structural barrier profiling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

# Temperature scale RT at 37 C (kcal/mol).
RT_37C: float = 0.61632

# Nearest-neighbor stacking energies (kcal/mol) for canonical/GU stacked pairs.
_STACK_ENERGY: Dict[Tuple[str, str], float] = {
    ("GC", "CG"): -3.3, ("CG", "GC"): -2.4, ("GC", "GC"): -2.9, ("CG", "CG"): -2.9,
    ("AU", "UA"): -1.1, ("UA", "AU"): -1.3, ("AU", "AU"): -0.9, ("UA", "UA"): -0.9,
    ("GC", "AU"): -2.1, ("AU", "GC"): -2.2, ("CG", "AU"): -2.1, ("AU", "CG"): -2.4,
    ("GC", "UA"): -2.2, ("UA", "GC"): -2.4, ("CG", "UA"): -2.1, ("UA", "CG"): -2.1,
    ("GU", "CG"): -2.5, ("CG", "GU"): -1.4, ("GU", "GC"): -2.1, ("GC", "GU"): -1.5,
    ("GU", "AU"): -1.3, ("AU", "GU"): -0.6, ("GU", "UA"): -1.0, ("UA", "GU"): -1.0,
    ("UG", "CG"): -1.4, ("CG", "UG"): -2.1, ("UG", "GC"): -1.5, ("GC", "UG"): -2.5,
    ("UG", "AU"): -1.0, ("AU", "UG"): -1.3, ("UG", "UA"): -0.6, ("UA", "UG"): -1.0,
    ("GU", "GU"): -0.5, ("UG", "UG"): -0.5,
}

_VALID_PAIRS = {("A", "U"), ("U", "A"), ("G", "C"), ("C", "G"), ("G", "U"), ("U", "G")}
_INF = 1e9


@dataclass(frozen=True)
class RNAFoldResult:
    """Minimum free energy secondary structure and thermodynamic diagnostics."""

    sequence: str
    structure: str
    mfe_kcal_mol: float
    mfe_per_nt: float
    n_base_pairs: int
    pairs: List[Tuple[int, int]]


@dataclass(frozen=True)
class PartitionResult:
    """McCaskill partition function and base-pair probability matrix."""

    sequence: str
    log_z: float
    ensemble_dg: float
    pair_probs: np.ndarray
    unpaired_probs: np.ndarray
    positional_entropy: np.ndarray
    max_row_sum: float


def _can_pair(a: str, b: str) -> bool:
    return (a, b) in _VALID_PAIRS


def _stack_dg(seq: str, i: int, j: int) -> float:
    """Energy of closing pair ``(i, j)`` directly stacked over ``(i+1, j-1)``."""
    outer = seq[i] + seq[j]
    inner = seq[i + 1] + seq[j - 1]
    return _STACK_ENERGY.get((outer, inner), -1.1)


def _hairpin_dg(length: int) -> float:
    """Turner-like hairpin loop initiation penalty (kcal/mol)."""
    if length < 3:
        return _INF
    lookup = {3: 5.4, 4: 5.6, 5: 5.7, 6: 5.4, 7: 6.0, 8: 5.5, 9: 6.4}
    if length in lookup:
        return lookup[length]
    return float(6.4 + 1.08 * math.log(length / 9.0))


def _bulge_internal_dg(size: int) -> float:
    """Approximate bulge / internal loop penalty (kcal/mol)."""
    if size <= 0:
        return 0.0
    if size == 1:
        return 2.2
    if size == 2:
        return 2.8
    return float(2.8 + 1.05 * math.log(size / 2.0))


def _pair_bonus(a: str, b: str) -> float:
    """Base-pair closing energy inside non-stacked contexts (kcal/mol)."""
    if (a, b) in {("G", "C"), ("C", "G")}:
        return -1.45
    if (a, b) in {("A", "U"), ("U", "A")}:
        return -0.75
    return -0.45


def fold_rna_mfe(sequence: str, min_loop: int = 3) -> RNAFoldResult:
    """Fold an RNA segment to its minimum free energy structure (``O(N^3)`` DP).

    Uses coupled ``W[i, j]`` (optimal energy of substring ``[i, j]``) and
    ``V[i, j]`` (optimal energy given ``i`` pairs with ``j``) recurrences with
    stacking, hairpin, bulge/internal loop, and multibranch terms.
    """
    seq = "".join(sequence.split()).upper().replace("T", "U")
    n = len(seq)
    if n == 0:
        return RNAFoldResult("", "", 0.0, 0.0, 0, [])

    W = np.zeros((n, n), dtype=float)
    V = np.full((n, n), _INF, dtype=float)
    # Traceback codes: W -> 0=skip j, 1=pair(i,j), 2+k=split at k
    # V -> -1=hairpin, -2=stack, >=0 -> split or packed internal loop
    tb_w = np.zeros((n, n), dtype=int)
    tb_v: Dict[Tuple[int, int], Tuple[str, int, int]] = {}

    for span in range(min_loop + 1, n):
        for i in range(n - span):
            j = i + span
            if _can_pair(seq[i], seq[j]):
                # Option 1: Hairpin loop.
                best_v = _hairpin_dg(j - i - 1) + 0.4 * _pair_bonus(seq[i], seq[j])
                best_choice = ("hp", -1, -1)

                # Option 2: Direct helix stack.
                if j - i - 2 >= min_loop and V[i + 1, j - 1] < _INF / 2:
                    e_stack = V[i + 1, j - 1] + _stack_dg(seq, i, j)
                    if e_stack < best_v:
                        best_v = e_stack
                        best_choice = ("st", i + 1, j - 1)

                # Option 3: Small bulge / internal loop (total unpaired <= 6).
                max_ip = min(i + 4, j - min_loop - 1)
                for ip in range(i + 1, max_ip + 1):
                    min_jp = max(ip + min_loop + 1, j - 4)
                    for jp in range(min_jp, j):
                        if ip == i + 1 and jp == j - 1:
                            continue
                        if V[ip, jp] < _INF / 2:
                            loop_sz = (ip - i - 1) + (j - jp - 1)
                            e_int = (
                                V[ip, jp]
                                + _bulge_internal_dg(loop_sz)
                                + _pair_bonus(seq[i], seq[j])
                            )
                            if e_int < best_v:
                                best_v = e_int
                                best_choice = ("in", ip, jp)

                # Option 4: Multibranch bifurcation.
                if j - i >= 2 * min_loop + 4:
                    split_slice = W[i + 1, i + 1:j - 1] + W[i + 2:j, j - 1]
                    k_rel = int(np.argmin(split_slice))
                    k_best = i + 1 + k_rel
                    e_mb = float(split_slice[k_rel]) + 3.4 + 0.4 * _pair_bonus(seq[i], seq[j])
                    if e_mb < best_v:
                        best_v = e_mb
                        best_choice = ("mb", k_best, -1)

                V[i, j] = best_v
                tb_v[(i, j)] = best_choice

            # Compute W[i, j] over unpaired j, paired (i, j), or bifurcation.
            best_w = W[i, j - 1]
            choice_w = 0
            if V[i, j] < best_w:
                best_w = V[i, j]
                choice_w = -1
            if j > i + 1:
                bif = W[i, i:j] + W[i + 1:j + 1, j]
                k_rel = int(np.argmin(bif))
                if float(bif[k_rel]) < best_w - 1e-12:
                    best_w = float(bif[k_rel])
                    choice_w = i + k_rel + 1
            W[i, j] = best_w
            tb_w[i, j] = choice_w

    # Exact traceback to dot-bracket pairs.
    pairs: List[Tuple[int, int]] = []
    stack: List[Tuple[str, int, int]] = [("W", 0, n - 1)]
    while stack:
        mode, i, j = stack.pop()
        if i >= j:
            continue
        if mode == "W":
            ch = int(tb_w[i, j])
            if ch == 0:
                stack.append(("W", i, j - 1))
            elif ch == -1:
                stack.append(("V", i, j))
            else:
                k = ch - 1
                stack.append(("W", k + 1, j))
                stack.append(("W", i, k))
        else:
            kind, a, b = tb_v.get((i, j), ("hp", -1, -1))
            pairs.append((i, j))
            if kind in {"st", "in"}:
                stack.append(("V", a, b))
            elif kind == "mb":
                stack.append(("W", a + 1, j - 1))
                stack.append(("W", i + 1, a))

    pairs.sort()
    chars = ["."] * n
    for i, j in pairs:
        chars[i] = "("
        chars[j] = ")"
    mfe = float(min(0.0, W[0, n - 1]))
    return RNAFoldResult(
        sequence=seq,
        structure="".join(chars),
        mfe_kcal_mol=mfe,
        mfe_per_nt=mfe / float(n),
        n_base_pairs=len(pairs),
        pairs=pairs,
    )


def _logsumexp_pair(a: float, b: float) -> float:
    """Numerically exact log(exp(a) + exp(b)) handling -inf sentinels."""
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        return b + math.log1p(math.exp(a - b))
    return a + math.log1p(math.exp(b - a))


def _logsumexp_vec(arr: np.ndarray) -> float:
    """Log-sum-exp over a 1D array handling all -inf safely."""
    m = float(np.max(arr))
    if not math.isfinite(m):
        return -math.inf
    return float(m + math.log(float(np.sum(np.exp(arr - m)))))


def mccaskill_partition(
    sequence: str,
    min_loop: int = 3,
    kt: float = RT_37C,
) -> PartitionResult:
    """Compute exact log-space McCaskill inside-outside base-pair probabilities.

    Uses an unambiguous Nussinov-Turner weighted grammar so that every valid
    secondary structure is counted **exactly once** inside ``Q[0, n-1]`` —
    guaranteeing ``0 <= P_ij <= 1`` and exact row-sum bound ``sum_j P_ij <= 1``.
    """
    seq = "".join(sequence.split()).upper().replace("T", "U")
    n = len(seq)
    if n == 0:
        empty = np.zeros((0, 0), dtype=float)
        return PartitionResult("", 0.0, 0.0, empty, np.zeros(0), np.zeros(0), 0.0)

    log_q = np.full((n, n), -math.inf, dtype=float)
    log_qb = np.full((n, n), -math.inf, dtype=float)
    # Initialize empty/unpaired diagonal & sub-diagonal intervals: Z = 1 => log Z = 0.
    for i in range(n):
        log_q[i, i] = 0.0
        if i + 1 < n:
            log_q[i + 1, i] = 0.0
        for d in range(1, min_loop + 1):
            if i + d < n:
                log_q[i, i + d] = 0.0

    # Precompute pair Boltzmann log-weights.
    pair_lw = np.full((n, n), -math.inf, dtype=float)
    for i in range(n):
        for j in range(i + min_loop + 1, n):
            if _can_pair(seq[i], seq[j]):
                # Include mild GC/AU closing weight + base stacking context penalty.
                e = _pair_bonus(seq[i], seq[j])
                if i + 1 < j - 1 and _can_pair(seq[i + 1], seq[j - 1]):
                    e += 0.45 * _stack_dg(seq, i, j)
                pair_lw[i, j] = -e / kt

    # Inside pass: unambiguous decomposition anchored at base j.
    # Q(i, j) = Q(i, j-1) + sum_{k in [i, j-min_loop-1]} Q(i, k-1) * Qb(k, j)
    for span in range(min_loop + 1, n):
        for i in range(n - span):
            j = i + span
            if math.isfinite(pair_lw[i, j]):
                inner = log_q[i + 1, j - 1]
                log_qb[i, j] = pair_lw[i, j] + inner
            acc = log_q[i, j - 1]
            for k in range(i, j - min_loop):
                if math.isfinite(log_qb[k, j]):
                    left = 0.0 if k == i else log_q[i, k - 1]
                    acc = _logsumexp_pair(acc, left + log_qb[k, j])
            log_q[i, j] = acc

    log_z = float(log_q[0, n - 1])

    # Outside pass: Q_out(i, j) counts all valid exterior structures enclosing pair (i, j).
    log_qout = np.full((n, n), -math.inf, dtype=float)
    for span in range(n - 1, min_loop, -1):
        for i in range(n - span):
            j = i + span
            if not math.isfinite(log_qb[i, j]):
                continue
            # Term 1: (i, j) is outermost pair inside [0, n-1].
            left_ext = 0.0 if i == 0 else log_q[0, i - 1]
            right_ext = 0.0 if j == n - 1 else log_q[j + 1, n - 1]
            acc = left_ext + right_ext
            # Term 2: (i, j) directly enclosed by an outer pair (p, q) with p < i, q > j.
            for p in range(0, i):
                for q in range(j + 1, n):
                    if math.isfinite(log_qout[p, q]) and math.isfinite(pair_lw[p, q]):
                        left_in = 0.0 if p + 1 == i else log_q[p + 1, i - 1]
                        right_in = 0.0 if j + 1 == q else log_q[j + 1, q - 1]
                        acc = _logsumexp_pair(
                            acc,
                            log_qout[p, q] + pair_lw[p, q] + left_in + right_in,
                        )
            log_qout[i, j] = acc

    pair_probs = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + min_loop + 1, n):
            if math.isfinite(log_qb[i, j]) and math.isfinite(log_qout[i, j]):
                val = math.exp(min(0.0, log_qb[i, j] + log_qout[i, j] - log_z))
                pair_probs[i, j] = val
                pair_probs[j, i] = val

    row_sums = pair_probs.sum(axis=1)
    max_row = float(np.max(row_sums)) if n > 0 else 0.0
    unpaired = np.clip(1.0 - row_sums, 0.0, 1.0)
    ent = np.zeros(n, dtype=float)
    for i in range(n):
        ps = pair_probs[i]
        nz = ps[ps > 1e-15]
        e_i = float(-np.sum(nz * np.log(nz)))
        if unpaired[i] > 1e-15:
            e_i -= float(unpaired[i] * math.log(unpaired[i]))
        ent[i] = max(0.0, e_i)

    return PartitionResult(
        sequence=seq,
        log_z=log_z,
        ensemble_dg=float(-kt * log_z),
        pair_probs=pair_probs,
        unpaired_probs=unpaired,
        positional_entropy=ent,
        max_row_sum=max_row,
    )


def window_accessibility_profile(
    sequence: str,
    window: int = 48,
    step: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute sliding-window local MFE energies across a transcript or CDS."""
    seq = "".join(sequence.split()).upper().replace("T", "U")
    n = len(seq)
    if n < window:
        res = fold_rna_mfe(seq)
        return np.array([n // 2], dtype=int), np.array([res.mfe_kcal_mol], dtype=float)
    centers: List[int] = []
    energies: List[float] = []
    for start in range(0, n - window + 1, step):
        sub = seq[start:start + window]
        centers.append(start + window // 2)
        energies.append(fold_rna_mfe(sub).mfe_kcal_mol)
    return np.asarray(centers, dtype=int), np.asarray(energies, dtype=float)


def predict_initiation_from_utr(
    full_sequence: str,
    cds_start: int,
    flank_5p: int = 30,
    flank_3p: int = 24,
    alpha_max: float = 0.55,
    kt_eff: float = 4.2,
) -> Tuple[float, float]:
    """Predict translation initiation rate ``alpha`` from AUG-region unfolding dG."""
    lo = max(0, cds_start - flank_5p)
    hi = min(len(full_sequence), cds_start + flank_3p)
    res = fold_rna_mfe(full_sequence[lo:hi])
    dg_unfold = max(0.0, -res.mfe_kcal_mol)
    alpha = float(alpha_max * math.exp(-dg_unfold / max(0.5, kt_eff)))
    return float(max(0.02, alpha)), float(res.mfe_kcal_mol)
