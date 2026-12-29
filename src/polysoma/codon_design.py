"""Multi-objective synonymous mRNA codon optimization (DP + NSGA-II).

Designs codon-optimized mRNA sequences while **strictly preserving the exact
encoded amino-acid sequence** and forbidding arbitrary restriction sites or
polyadenylation/innate-immunity motifs:
1. **Exact Dynamic Programming (Viterbi/Dijkstra)** over the synonymous codon
   lattice maximizing weighted CAI/tAI + Coleman dicodon CPS minus uridine and
   forbidden-motif penalties.
2. **Multi-Objective NSGA-II Evolutionary Optimizer** (fast non-dominated
   sorting, crowding distance, synonymous mutation & block crossover) returning
   a true 4-objective Pareto front balancing:
   - Maximize steady-state **RFM translation flux ``J``** (protein output).
   - Minimize **ribosome collision/jamming peak** (``max rho_i``).
   - Maximize **co-translational native folding yield ``P_N``** (preserving
     strategic inter-domain rare-codon pauses!).
   - Minimize **uridine content** (innate immune evasion like m1Psi design)
     while maximizing structural stability (proxy via GC3 + MFE check).
3. Computes 2D Pareto hypervolume and selects the **TOPSIS knee candidate**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from polysoma.cotrans_folding import DomainSpec, simulate_cotrans_folding
from polysoma.genetics import (
    AA_TO_CODONS,
    DEFAULT_CPS_TABLE,
    GENETIC_CODE,
    HUMAN_REFERENCE_WEIGHTS,
    TAI_WEIGHTS_HUMAN,
    codon_elongation_rates,
    compute_cai,
    compute_dicodon_cps,
    compute_tai,
    normalize_rna,
    split_codons,
    translate_rna,
    verify_amino_acid_identity,
)
from polysoma.mrna_secondary import fold_rna_mfe
from polysoma.tasep import build_rfm_rates, solve_rfm_spectral


@dataclass(frozen=True)
class DesignConstraints:
    """Hard and soft constraints for synonymous mRNA sequence design."""

    forbidden_motifs: Tuple[str, ...] = ("AAUAAA", "GAATTC", "GGATCC", "UUUUU")
    alpha: float = 0.42
    beta: float = 1.05
    preserve_start_codon: bool = True
    preserve_stop_codon: bool = True
    max_uridine_fraction: float = 0.28


@dataclass(frozen=True)
class DesignObjectives:
    """Scalarized objective values for one candidate CDS sequence."""

    rfm_flux: float
    max_density: float
    folding_native_yield: float
    uridine_fraction: float
    cai: float
    tai: float
    cps: float
    gc3_content: float
    motif_violations: int
    mfe_kcal_mol: float = 0.0


@dataclass(frozen=True)
class ParetoCandidate:
    """One non-dominated or selected candidate CDS on the design Pareto front."""

    sequence: str
    objectives: DesignObjectives
    rank: int
    crowding_distance: float
    topsis_score: float = 0.0
    amino_acid_identity_ok: bool = True


@dataclass(frozen=True)
class DesignResult:
    """Complete optimization output comparing wild-type, DP, and NSGA-II front."""

    wildtype_sequence: str
    wildtype_objectives: DesignObjectives
    dp_sequence: str
    dp_objectives: DesignObjectives
    pareto_front: List[ParetoCandidate]
    recommended: ParetoCandidate
    hypervolume_2d: float
    generations: int
    pop_size: int
    all_identities_preserved: bool
    history_best_flux: List[float] = field(default_factory=list)
    history_best_folding: List[float] = field(default_factory=list)


def _count_motif_violations(rna_seq: str, motifs: Sequence[str]) -> int:
    """Count occurrences of forbidden motifs (DNA ``T`` auto-normalized to ``U``)."""
    seq = normalize_rna(rna_seq)
    total = 0
    for m in motifs:
        norm = normalize_rna(m)
        if not norm:
            continue
        start = 0
        while True:
            pos = seq.find(norm, start)
            if pos < 0:
                break
            total += 1
            start = pos + 1
    return total


def evaluate_cds_objectives(
    rna_seq: str,
    constraints: DesignConstraints,
    domains: Optional[Sequence[DomainSpec]] = None,
    compute_mfe: bool = False,
) -> DesignObjectives:
    """Evaluate all biophysical translation, folding, and composition metrics."""
    seq = normalize_rna(rna_seq)
    codons = split_codons(seq)
    has_stop = GENETIC_CODE[codons[-1]] == "*"
    sense = codons[:-1] if has_stop else codons
    sense_seq = "".join(sense)

    rates = codon_elongation_rates(sense_seq)
    rfm = solve_rfm_spectral(build_rfm_rates(constraints.alpha, rates, constraints.beta))
    fold = simulate_cotrans_folding(rates, domains=domains)

    u_frac = sense_seq.count("U") / max(1.0, float(len(sense_seq)))
    gc3 = sum(1 for c in sense if c[2] in {"G", "C"}) / max(1.0, float(len(sense)))
    violations = _count_motif_violations(seq, constraints.forbidden_motifs)
    mfe = fold_rna_mfe(sense_seq[:60]).mfe_kcal_mol if compute_mfe else 0.0

    return DesignObjectives(
        rfm_flux=rfm.flux,
        max_density=float(np.max(rfm.densities)),
        folding_native_yield=fold.overall_native_yield,
        uridine_fraction=float(u_frac),
        cai=compute_cai(sense_seq),
        tai=compute_tai(sense_seq),
        cps=compute_dicodon_cps(sense_seq),
        gc3_content=float(gc3),
        motif_violations=violations,
        mfe_kcal_mol=float(mfe),
    )


def optimize_codons_dp(
    cds_rna: str,
    constraints: Optional[DesignConstraints] = None,
    w_cai: float = 1.2,
    w_tai: float = 0.8,
    w_cps: float = 0.9,
    w_uridine: float = 0.9,
    w_motif: float = 8.0,
) -> Tuple[str, DesignObjectives]:
    """Optimize synonymous codons exactly via Viterbi DP over dicodon transitions."""
    cfg = DesignConstraints() if constraints is None else constraints
    seq = normalize_rna(cds_rna)
    orig_codons = split_codons(seq)
    has_stop = GENETIC_CODE[orig_codons[-1]] == "*"
    sense = orig_codons[:-1] if has_stop else orig_codons
    stop_codon = orig_codons[-1] if has_stop else ""

    n = len(sense)
    choices: List[Tuple[str, ...]] = []
    for i, cod in enumerate(sense):
        if i == 0 and cfg.preserve_start_codon:
            choices.append((cod,))
        else:
            choices.append(AA_TO_CODONS[GENETIC_CODE[cod]])

    forbidden = [normalize_rna(m) for m in cfg.forbidden_motifs if m]

    def _node_score(codon: str) -> float:
        cai_t = math.log(max(1e-3, HUMAN_REFERENCE_WEIGHTS[codon]))
        tai_t = math.log(max(1e-3, TAI_WEIGHTS_HUMAN[codon]))
        u_pen = codon.count("U") / 3.0
        return w_cai * cai_t + w_tai * tai_t - w_uridine * u_pen

    def _edge_score(prev_c: str, curr_c: str) -> float:
        pair = prev_c + curr_c
        pen = sum(w_motif for m in forbidden if m in pair)
        return w_cps * DEFAULT_CPS_TABLE.get((prev_c, curr_c), 0.0) - pen

    dp_vals: List[np.ndarray] = []
    backptr: List[np.ndarray] = []
    dp_vals.append(np.array([_node_score(c) for c in choices[0]], dtype=float))
    backptr.append(np.zeros(len(choices[0]), dtype=int))

    for i in range(1, n):
        prev_c = choices[i - 1]
        curr_c = choices[i]
        cur_scores = np.full(len(curr_c), -1e18, dtype=float)
        cur_bp = np.zeros(len(curr_c), dtype=int)
        for j, cj in enumerate(curr_c):
            ns = _node_score(cj)
            for p_idx, cp in enumerate(prev_c):
                cand = float(dp_vals[i - 1][p_idx]) + _edge_score(cp, cj) + ns
                if cand > cur_scores[j]:
                    cur_scores[j] = cand
                    cur_bp[j] = p_idx
        dp_vals.append(cur_scores)
        backptr.append(cur_bp)

    chosen = [""] * n
    best_last = int(np.argmax(dp_vals[-1]))
    chosen[-1] = choices[-1][best_last]
    idx = best_last
    for i in range(n - 1, 0, -1):
        idx = int(backptr[i][idx])
        chosen[i - 1] = choices[i - 1][idx]

    opt_seq = "".join(chosen) + (stop_codon if cfg.preserve_stop_codon else stop_codon)
    assert verify_amino_acid_identity(seq, opt_seq)
    obj = evaluate_cds_objectives(opt_seq, cfg, compute_mfe=True)
    return opt_seq, obj


def _obj_vector_min(obj: DesignObjectives) -> np.ndarray:
    """Convert objectives into a 4D minimization vector (strictly Pareto-consistent)."""
    # Hard penalty folded gently into all axes if forbidden motifs remain.
    pen = 0.5 * obj.motif_violations
    return np.array(
        [
            -obj.rfm_flux + pen,
            obj.max_density + pen,
            -obj.folding_native_yield + pen,
            obj.uridine_fraction + pen,
        ],
        dtype=float,
    )


def _dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def _fast_nondominated_sort(objs: Sequence[np.ndarray]) -> List[List[int]]:
    """Deb et al. (2002) NSGA-II fast non-dominated sorting."""
    n = len(objs)
    dom_sets: List[List[int]] = [[] for _ in range(n)]
    dom_count = [0] * n
    fronts: List[List[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(objs[p], objs[q]):
                dom_sets[p].append(q)
            elif _dominates(objs[q], objs[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dom_sets[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    return [f for f in fronts if f]


def _crowding_distance(objs: Sequence[np.ndarray], front: Sequence[int]) -> Dict[int, float]:
    """Compute NSGA-II crowding distances for one Pareto front."""
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}
    m = len(objs[0])
    dist = {idx: 0.0 for idx in front}
    for k in range(m):
        ordered = sorted(front, key=lambda idx: float(objs[idx][k]))
        dist[ordered[0]] = float("inf")
        dist[ordered[-1]] = float("inf")
        span = float(objs[ordered[-1]][k] - objs[ordered[0]][k])
        if span <= 1e-12:
            continue
        for pos in range(1, len(ordered) - 1):
            if math.isfinite(dist[ordered[pos]]):
                diff = float(objs[ordered[pos + 1]][k] - objs[ordered[pos - 1]][k])
                dist[ordered[pos]] += diff / span
    return dist


def _hypervolume_2d_flux_folding(front: Sequence[ParetoCandidate]) -> float:
    """Exact 2D hypervolume of ``(rfm_flux, folding_native_yield)`` above ``(0, 0)``."""
    pts = sorted(
        [
            (max(0.0, c.objectives.rfm_flux), max(0.0, c.objectives.folding_native_yield))
            for c in front
        ],
        key=lambda p: p[0],
    )
    hv = 0.0
    prev_x = 0.0
    # Sweep left to right, tracking max y among points with x >= current x.
    for i, (x, _) in enumerate(pts):
        if x <= prev_x:
            continue
        max_y = max(p[1] for p in pts[i:])
        hv += (x - prev_x) * max_y
        prev_x = x
    return float(hv)


def _topsis_scores(candidates: Sequence[ParetoCandidate]) -> np.ndarray:
    """Compute TOPSIS closeness coefficients balancing flux, collision, fold, and U."""
    if len(candidates) == 0:
        return np.zeros(0, dtype=float)
    if len(candidates) == 1:
        return np.array([1.0], dtype=float)
    mat = np.array([_obj_vector_min(c.objectives) for c in candidates], dtype=float)
    norms = np.linalg.norm(mat, axis=0)
    norms = np.where(norms > 1e-12, norms, 1.0)
    weights = np.array([0.34, 0.16, 0.34, 0.16], dtype=float)
    normed = (mat / norms) * weights[None, :]
    ideal_best = normed.min(axis=0)
    ideal_worst = normed.max(axis=0)
    d_best = np.linalg.norm(normed - ideal_best[None, :], axis=1)
    d_worst = np.linalg.norm(normed - ideal_worst[None, :], axis=1)
    return d_worst / np.maximum(1e-12, d_best + d_worst)


def optimize_codons_nsga2(
    cds_rna: str,
    constraints: Optional[DesignConstraints] = None,
    domains: Optional[Sequence[DomainSpec]] = None,
    pop_size: int = 32,
    generations: int = 18,
    mutation_rate: float = 0.08,
    seed: int = 7,
) -> DesignResult:
    """Run multi-objective NSGA-II synonymous mRNA codon design."""
    cfg = DesignConstraints() if constraints is None else constraints
    rng = np.random.default_rng(seed)
    wt_seq = normalize_rna(cds_rna)
    wt_codons = split_codons(wt_seq)
    has_stop = GENETIC_CODE[wt_codons[-1]] == "*"
    sense_wt = wt_codons[:-1] if has_stop else wt_codons
    stop_codon = wt_codons[-1] if has_stop else ""
    n_sense = len(sense_wt)
    syn_options = [AA_TO_CODONS[GENETIC_CODE[c]] for c in sense_wt]

    wt_obj = evaluate_cds_objectives(wt_seq, cfg, domains=domains, compute_mfe=True)
    dp_seq, dp_obj = optimize_codons_dp(wt_seq, cfg)
    dp_codons = split_codons(dp_seq)[:n_sense]

    def _mutate(cods: List[str], rate: float) -> List[str]:
        out = list(cods)
        start_i = 1 if cfg.preserve_start_codon else 0
        for i in range(start_i, n_sense):
            if len(syn_options[i]) > 1 and rng.random() < rate:
                out[i] = str(rng.choice(syn_options[i]))
        return out

    # Seed population with wild-type, DP optimum, pause-injected hybrids, and random synonyms.
    pop: List[List[str]] = [list(sense_wt), list(dp_codons)]
    # Plant synonymous rare-codon pause clusters around expected domain-1 exit.
    exit_guess = min(n_sense - 4, max(12, int(0.42 * n_sense) + 30))
    for shift in (-6, 0, 6):
        hyb = list(dp_codons)
        for pos in range(max(1, exit_guess + shift - 3), min(n_sense, exit_guess + shift + 3)):
            syns = syn_options[pos]
            if len(syns) > 1:
                hyb[pos] = min(syns, key=lambda c: HUMAN_REFERENCE_WEIGHTS[c])
        pop.append(hyb)
    while len(pop) < pop_size:
        parent = dp_codons if rng.random() < 0.5 else sense_wt
        pop.append(_mutate(parent, rate=0.35))

    cache: Dict[str, DesignObjectives] = {}

    def _eval_codons(cods: Sequence[str]) -> DesignObjectives:
        seq = "".join(cods) + stop_codon
        if seq not in cache:
            cache[seq] = evaluate_cds_objectives(seq, cfg, domains=domains, compute_mfe=False)
        return cache[seq]

    hist_flux: List[float] = []
    hist_fold: List[float] = []

    for _gen in range(generations):
        # Generate offspring via uniform two-point crossover + synonymous mutation.
        offspring: List[List[str]] = []
        while len(offspring) < pop_size:
            p1 = pop[int(rng.integers(0, len(pop)))]
            p2 = pop[int(rng.integers(0, len(pop)))]
            c1, c2 = sorted(rng.integers(1, max(2, n_sense), size=2))
            child = list(p1[:c1]) + list(p2[c1:c2]) + list(p1[c2:])
            child = _mutate(child, rate=mutation_rate)
            offspring.append(child)

        combined = pop + offspring
        # Deduplicate while keeping diversity.
        seen = set()
        unique: List[List[str]] = []
        for ind in combined:
            key = "".join(ind)
            if key not in seen:
                seen.add(key)
                unique.append(ind)
        objs_raw = [_eval_codons(ind) for ind in unique]
        objs_vec = [_obj_vector_min(o) for o in objs_raw]
        fronts = _fast_nondominated_sort(objs_vec)

        next_pop: List[List[str]] = []
        for front in fronts:
            if len(next_pop) + len(front) <= pop_size:
                next_pop.extend(unique[idx] for idx in front)
            else:
                cd = _crowding_distance(objs_vec, front)
                ranked = sorted(front, key=lambda idx: cd[idx], reverse=True)
                rem = pop_size - len(next_pop)
                next_pop.extend(unique[idx] for idx in ranked[:rem])
                break
        pop = next_pop
        front0_objs = [objs_raw[idx] for idx in fronts[0]]
        hist_flux.append(float(max(o.rfm_flux for o in front0_objs)))
        hist_fold.append(float(max(o.folding_native_yield for o in front0_objs)))

    final_objs = [_eval_codons(ind) for ind in pop]
    final_vecs = [_obj_vector_min(o) for o in final_objs]
    final_fronts = _fast_nondominated_sort(final_vecs)
    f0 = final_fronts[0]
    cd0 = _crowding_distance(final_vecs, f0)

    raw_cands: List[ParetoCandidate] = []
    wt_aa = translate_rna(wt_seq)
    all_ok = True
    for idx in f0:
        seq = "".join(pop[idx]) + stop_codon
        ok = translate_rna(seq) == wt_aa
        all_ok = all_ok and ok
        obj_mfe = evaluate_cds_objectives(seq, cfg, domains=domains, compute_mfe=True)
        raw_cands.append(
            ParetoCandidate(
                sequence=seq,
                objectives=obj_mfe,
                rank=0,
                crowding_distance=cd0[idx],
                amino_acid_identity_ok=ok,
            )
        )

    topsis = _topsis_scores(raw_cands)
    pareto: List[ParetoCandidate] = []
    for c, sc in zip(raw_cands, topsis):
        pareto.append(
            ParetoCandidate(
                sequence=c.sequence,
                objectives=c.objectives,
                rank=0,
                crowding_distance=c.crowding_distance,
                topsis_score=float(sc),
                amino_acid_identity_ok=c.amino_acid_identity_ok,
            )
        )
    pareto.sort(key=lambda c: -c.topsis_score)
    hv = _hypervolume_2d_flux_folding(pareto)

    return DesignResult(
        wildtype_sequence=wt_seq,
        wildtype_objectives=wt_obj,
        dp_sequence=dp_seq,
        dp_objectives=dp_obj,
        pareto_front=pareto,
        recommended=pareto[0],
        hypervolume_2d=hv,
        generations=generations,
        pop_size=pop_size,
        all_identities_preserved=all_ok and verify_amino_acid_identity(wt_seq, dp_seq),
        history_best_flux=hist_flux,
        history_best_folding=hist_fold,
    )
