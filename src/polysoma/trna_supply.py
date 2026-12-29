"""Finite intracellular aminoacyl-tRNA supply-demand and starvation kinetics.

Models the coupled nonlinear dynamics of all 61 sense-codon tRNA isoacceptor
charging pools under amino-acid starvation or aminoacyl-tRNA synthetase (aaRS)
inhibition (e.g., halofuginone targeting ProRS). Demonstrates the classic
Elf-Nilsson-Tenson-Ehrenberg (2003) *ultrasensitive selective charging* effect
where synonymous isoacceptors decoding rare vs abundant codons diverge sharply
in charged fraction during amino-acid limitation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate

from polysoma.genetics import (
    AA_TO_CODONS,
    GENETIC_CODE,
    HUMAN_TRNA_COPY_NUMBERS,
    SENSE_CODONS,
    TranscriptRecord,
    split_codons,
)


@dataclass(frozen=True)
class TRNASimResult:
    """Time-resolved aminoacyl-tRNA charging and synonymous codon rate shifts."""

    times: np.ndarray
    codons: List[str]
    amino_acids: Dict[str, str]
    charged_fraction: np.ndarray
    total_pool: np.ndarray
    mass_conservation_error: float
    codon_rate_fold_change: Dict[str, float]
    uncharged_total_curve: np.ndarray
    gcn2_activation_index: np.ndarray
    starved_aa: str
    stress_factor: float
    most_depleted_codons: List[Tuple[str, str, float]]


def _build_default_trna_pools() -> Tuple[List[str], np.ndarray, Dict[str, int]]:
    """Build representative nonzero sense-codon tRNA isoacceptor pool sizes."""
    codons = [c for c in SENSE_CODONS]
    pools = np.array(
        [max(2.0, float(HUMAN_TRNA_COPY_NUMBERS.get(c, 0) * 1.8 + 3.0)) for c in codons],
        dtype=float,
    )
    index = {c: i for i, c in enumerate(codons)}
    return codons, pools, index


def compute_transcriptome_demand(
    transcripts: Sequence[TranscriptRecord],
    codons: Sequence[str],
    scaling: float = 0.015,
) -> np.ndarray:
    """Compute abundance-weighted codon decoding demand across a transcriptome."""
    idx_map = {c: i for i, c in enumerate(codons)}
    demand = np.zeros(len(codons), dtype=float)
    for tx in transcripts:
        if not tx.has_cds:
            continue
        w = tx.mrna_abundance * tx.initiation_rate
        for c in split_codons(tx.cds_sequence):
            if c in idx_map:
                demand[idx_map[c]] += w
    return np.maximum(0.05, demand * scaling)


def simulate_trna_starvation(
    transcripts: Sequence[TranscriptRecord],
    starved_aa: str = "R",
    stress_factor: float = 0.08,
    t_span: Tuple[float, float] = (0.0, 40.0),
    n_points: int = 81,
    stress_onset: float = 5.0,
    aa_km: float = 0.25,
    vmax_charge_scale: float = 2.6,
    custom_demand: Optional[Mapping[str, float]] = None,
) -> TRNASimResult:
    """Simulate coupled tRNA charging/deacylation ODEs under amino-acid stress.

    For each isoacceptor ``t`` of total intracellular concentration ``T_t`` with
    charged fraction ``y_t in [0, 1]``:

    .. math::

        T_t \\frac{dy_t}{dt} =
            V_{\\max,t} \\frac{[AA_a(t)]}{K_m + [AA_a(t)]} (1 - y_t)
            - d_t \\frac{y_t}{K_d + y_t}

    where charging is shared across all isoacceptors of amino acid ``a``
    competing for the depleted intracellular pool while decoding demand ``d_t``
    is weighted by transcriptome mRNA abundance and initiation flux.

    Total tRNA mass ``T_t * (y_t + (1 - y_t)) = T_t`` is conserved identically.
    """
    starved_aa = starved_aa.upper()
    if starved_aa not in AA_TO_CODONS or starved_aa == "*":
        raise ValueError(f"Unknown amino acid code: {starved_aa!r}")

    codons, pools, idx_map = _build_default_trna_pools()
    n_c = len(codons)
    if custom_demand is None:
        demand = compute_transcriptome_demand(transcripts, codons)
    else:
        demand = np.array([max(0.05, float(custom_demand.get(c, 0.2))) for c in codons])

    aa_map = {c: GENETIC_CODE[c] for c in codons}
    # Steady-state charging enzyme V_max proportional to pool size & basal demand.
    vmax = vmax_charge_scale * demand + 0.8 * pools
    k_decode = 0.14  # Michaelis constant for ternary-complex recruitment

    def _aa_level(aa: str, t: float) -> float:
        if aa != starved_aa or t < stress_onset:
            return 1.0
        # Smooth exponential drop to stress_factor.
        return float(stress_factor + (1.0 - stress_factor) * np.exp(-0.7 * (t - stress_onset)))

    def rhs(t: float, state: np.ndarray) -> np.ndarray:
        # State stores charged tRNA concentration c_t = T_t * y_t and
        # uncharged concentration u_t = T_t * (1 - y_t) explicitly to verify mass conservation.
        c = np.clip(state[:n_c], 0.0, pools)
        u = np.clip(state[n_c:], 0.0, pools)
        y = c / pools
        dc = np.empty(n_c, dtype=float)
        # Competition penalty among isoacceptors sharing a depleted amino acid.
        aa_uncharged: Dict[str, float] = {}
        for i, cod in enumerate(codons):
            aa = aa_map[cod]
            aa_uncharged[aa] = aa_uncharged.get(aa, 0.0) + u[i]
        for i, cod in enumerate(codons):
            aa = aa_map[cod]
            aa_conc = _aa_level(aa, t)
            # Charging velocity shares limited aaRS catalytic capacity across u_t.
            denom_share = 1.0 + 0.03 * aa_uncharged[aa]
            v_charge = (
                vmax[i]
                * (aa_conc / (aa_km + aa_conc))
                * (u[i] / (0.15 * pools[i] + u[i]))
                / denom_share
            )
            # Decoding consumption saturates smoothly as y -> 0.
            v_decode = demand[i] * (y[i] / (k_decode + y[i]))
            dc[i] = v_charge - v_decode
        return np.concatenate([dc, -dc])

    # Initialize near balanced basal charging (~0.88).
    c0 = 0.88 * pools
    u0 = pools - c0
    y0 = np.concatenate([c0, u0])
    t_eval = np.linspace(t_span[0], t_span[1], n_points)

    sol = integrate.solve_ivp(
        fun=rhs,
        t_span=t_span,
        y0=y0,
        method="BDF",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"tRNA starvation ODE failed: {sol.message}")

    c_mat = np.clip(sol.y[:n_c, :].T, 0.0, pools)
    u_mat = np.clip(sol.y[n_c:, :].T, 0.0, pools)
    mass_err = float(np.max(np.abs((c_mat + u_mat) - pools[None, :])))
    frac_mat = c_mat / pools[None, :]

    # Uncharged total curve and sigmoidal GCN2 kinase activation proxy.
    uncharged_total = u_mat.sum(axis=1) / float(pools.sum())
    gcn2 = 1.0 / (1.0 + np.exp(-18.0 * (uncharged_total - 0.22)))

    # Fold change in effective elongation rate comparing pre-stress vs final state.
    pre_idx = int(np.searchsorted(sol.t, max(t_span[0], stress_onset - 0.5)))
    pre_idx = min(max(0, pre_idx), len(sol.t) - 1)
    fold_change = {
        codons[i]: float(max(0.02, frac_mat[-1, i]) / max(0.02, frac_mat[pre_idx, i]))
        for i in range(n_c)
    }

    ranked = sorted(
        [(codons[i], aa_map[codons[i]], float(frac_mat[-1, i])) for i in range(n_c)],
        key=lambda item: item[2],
    )

    return TRNASimResult(
        times=sol.t,
        codons=codons,
        amino_acids=aa_map,
        charged_fraction=frac_mat,
        total_pool=pools,
        mass_conservation_error=mass_err,
        codon_rate_fold_change=fold_change,
        uncharged_total_curve=uncharged_total,
        gcn2_activation_index=gcn2,
        starved_aa=starved_aa,
        stress_factor=float(stress_factor),
        most_depleted_codons=ranked[:8],
    )
