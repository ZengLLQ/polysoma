"""Integrated Stress Response (ATF4 uORF reinitiation) and -1 PRF biophysics.

Implements:
1. **ATF4-style 2-uORF Delayed Reinitiation Model**: computes ternary-complex
   (``TC = eIF2-GTP-Met-tRNA_i``) rebinding probability along inter-uORF
   scanning distance ``d_12`` and integrates the coupled stiff ODE circuit
   (``p-eIF2a``, ``TC``, ``ATF4``, ``GADD34``, ``CHOP``, and housekeeping
   protein output) exhibiting paradoxical stress-induced ATF4 upregulation
   with GADD34 negative-feedback adaptation.
2. **-1 Programmed Ribosomal Frameshifting (-1 PRF) Energy Model**: scans RNA
   transcripts for ``X XXY YYZ`` slippery heptamers, computes nearest-neighbor
   codon-anticodon duplex destabilization ``ddG_slip`` between 0-frame and
   -1-frame pairings, spacer-length mechanical spring elasticity, downstream
   pseudoknot/hairpin unfolding barrier ``dG_PK``, and collision-modulated
   kinetic partitioning efficiency ``P_{-1}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import integrate

from polysoma.mrna_secondary import fold_rna_mfe

# Turner-inspired RNA:RNA / codon-anticodon mismatch penalties (kcal/mol).
_PAIR_FREE_ENERGY: Dict[Tuple[str, str], float] = {
    ("A", "U"): -1.8, ("U", "A"): -1.8,
    ("G", "C"): -2.9, ("C", "G"): -2.9,
    ("G", "U"): -1.1, ("U", "G"): -1.1,
}
_COMPLEMENT = {"A": "U", "U": "A", "G": "C", "C": "G"}


@dataclass(frozen=True)
class ISRResult:
    """Time-course simulation of the eIF2alpha-ATF4-GADD34 Integrated Stress Response."""

    times: np.ndarray
    peif2a: np.ndarray
    tc_level: np.ndarray
    atf4_level: np.ndarray
    gadd34_level: np.ndarray
    chop_level: np.ndarray
    housekeeping_rate: np.ndarray
    atf4_te_ratio: np.ndarray
    peak_atf4_fold_change: float
    housekeeping_min_fraction: float
    tc_scan_grid: np.ndarray
    atf4_vs_tc_gain: np.ndarray
    stress_window: Tuple[float, float]


@dataclass(frozen=True)
class PRFResult:
    """Biophysical -1 Programmed Ribosomal Frameshifting prediction for one locus."""

    site_position: int
    heptamer: str
    spacer_length: int
    pseudoknot_dg: float
    ddg_slip: float
    spacer_penalty: float
    effective_barrier_dg: float
    frameshift_prob: float
    collision_amplified_prob: float
    is_canonical_slippery: bool
    dual_coding_ratio: float


def compute_atf4_reinitiation_rate(
    tc_level: float,
    d_uorf1_uorf2: float = 87.0,
    d_uorf2_main: float = 160.0,
    v_scan: float = 10.0,
    k_rebind_base: float = 0.22,
    p_uorf1_init: float = 0.90,
    p_resume_scan: float = 0.65,
    p_uorf2_capture: float = 0.92,
) -> Tuple[float, float]:
    """Compute relative ATF4 main-ORF initiation vs housekeeping initiation.

    In the canonical Hinnebusch/Vattem-Wek delayed-reinitiation mechanism:
    - Under abundant TC (basal state), scanning ribosomes rebind TC rapidly
      inside ``tau_12 = d_12 / v_scan``, translate inhibitory ``uORF2``, and
      dissociate before reaching ``AUG_ATF4``.
    - Under stress (low TC), rebinding during ``tau_12`` fails, so ribosomes
      bypass ``uORF2`` and instead rebind TC during the longer ``tau_2m``
      segment to initiate at the main ``ATF4`` ORF!
    """
    tc = max(1e-4, float(tc_level))
    k_reb = k_rebind_base * tc
    tau_12 = d_uorf1_uorf2 / max(1e-3, v_scan)
    tau_2m = d_uorf2_main / max(1e-3, v_scan)

    # Probability of rebinding TC before uORF2.
    p_reb_before_2 = 1.0 - math.exp(-k_reb * tau_12)
    # Probability of bypassing uORF2 uncharged and rebinding before main AUG.
    p_bypass_2 = 1.0 - p_reb_before_2 * p_uorf2_capture
    p_reb_before_main = 1.0 - math.exp(-k_reb * tau_2m)
    # Leaky scanning fraction escaping uORF1 directly.
    p_leaky_1 = (1.0 - p_uorf1_init) * (tc / (0.25 + tc))
    atf4_init = p_uorf1_init * p_resume_scan * p_bypass_2 * p_reb_before_main + p_leaky_1
    hk_init = tc / (0.25 + tc)
    return float(atf4_init), float(hk_init)


def simulate_isr_atf4(
    t_span: Tuple[float, float] = (0.0, 24.0),
    stress_window: Tuple[float, float] = (2.0, 14.0),
    stress_strength: float = 2.6,
    n_points: int = 121,
) -> ISRResult:
    """Integrate the stiff PERK/GCN2-eIF2alpha-ATF4-GADD34/CHOP feedback circuit."""
    t_on, t_off = stress_window
    basal_atf4_init, basal_hk = compute_atf4_reinitiation_rate(0.85)
    basal_te_ref = basal_atf4_init / max(1e-9, basal_hk)

    def _stress_signal(t: float) -> float:
        if t < t_on:
            return 0.0
        if t <= t_off:
            return float(stress_strength * (1.0 - math.exp(-2.0 * (t - t_on))))
        return float(stress_strength * math.exp(-0.9 * (t - t_off)))

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        peif, tc, atf4, gadd34, chop = np.maximum(0.0, y)
        s = _stress_signal(t)
        # eIF2alpha phosphorylation driven by PERK/GCN2, dephosphorylated by GADD34.
        k_phos = 0.08 + 1.6 * s
        k_dephos = 0.35 + 1.25 * gadd34
        d_peif = k_phos * (1.0 - peif) - k_dephos * peif
        # Free ternary complex (TC) is sequestered as p-eIF2alpha inhibits eIF2B.
        tc_target = max(0.05, 0.92 * (1.0 - 0.94 * peif) ** 1.65)
        d_tc = 2.4 * (tc_target - tc)
        # ATF4 synthesis follows the 2-uORF delayed-reinitiation curve.
        atf4_init, _ = compute_atf4_reinitiation_rate(tc)
        d_atf4 = 4.2 * (atf4_init / max(1e-6, basal_atf4_init)) - 0.85 * atf4
        # GADD34 (negative feedback phosphatase) and CHOP (pro-apoptotic branch).
        d_gadd34 = 0.55 * (atf4 ** 1.6) / (2.5 + atf4 ** 1.6) - 0.28 * gadd34
        d_chop = 0.45 * (atf4 ** 2.0) / (3.8 + atf4 ** 2.0) - 0.22 * chop
        return np.array([d_peif, d_tc, d_atf4, d_gadd34, d_chop], dtype=float)

    # Approximate basal steady state before stress onset.
    y0 = np.array([0.12, 0.78, 1.0, 0.12, 0.08], dtype=float)
    t_eval = np.linspace(t_span[0], t_span[1], n_points)
    sol = integrate.solve_ivp(
        fun=rhs,
        t_span=t_span,
        y0=y0,
        method="Radau",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"ISR ODE integration failed: {sol.message}")

    peif_c = np.clip(sol.y[0], 0.0, 1.0)
    tc_c = np.clip(sol.y[1], 0.0, 1.0)
    atf4_c = np.maximum(0.0, sol.y[2])
    gadd34_c = np.maximum(0.0, sol.y[3])
    chop_c = np.maximum(0.0, sol.y[4])

    hk_rate = np.zeros(len(sol.t), dtype=float)
    te_ratio = np.zeros(len(sol.t), dtype=float)
    for i, tc_val in enumerate(tc_c):
        a_init, h_init = compute_atf4_reinitiation_rate(float(tc_val))
        hk_rate[i] = h_init / max(1e-9, basal_hk)
        te_ratio[i] = (a_init / max(1e-9, h_init)) / max(1e-9, basal_te_ref)

    tc_grid = np.linspace(0.05, 0.95, 25)
    gain_grid = np.array(
        [
            compute_atf4_reinitiation_rate(float(tv))[0] / max(1e-9, basal_atf4_init)
            for tv in tc_grid
        ],
        dtype=float,
    )

    return ISRResult(
        times=sol.t,
        peif2a=peif_c,
        tc_level=tc_c,
        atf4_level=atf4_c,
        gadd34_level=gadd34_c,
        chop_level=chop_c,
        housekeeping_rate=hk_rate,
        atf4_te_ratio=te_ratio,
        peak_atf4_fold_change=float(np.max(atf4_c) / max(1e-9, atf4_c[0])),
        housekeeping_min_fraction=float(np.min(hk_rate)),
        tc_scan_grid=tc_grid,
        atf4_vs_tc_gain=gain_grid,
        stress_window=stress_window,
    )


def _is_slippery_heptamer(heptamer: str) -> bool:
    """Check canonical ``X XXY YYZ`` slippery-site pattern (e.g., ``U UUA AAC``)."""
    if len(heptamer) != 7:
        return False
    x0, x1, x2 = heptamer[0], heptamer[1], heptamer[2]
    y0, y1, y2 = heptamer[3], heptamer[4], heptamer[5]
    z = heptamer[6]
    # Classic eukaryotic viral rule: X=X=X, Y=Y=Y, Z in {A, C, U}.
    return (x0 == x1 == x2) and (y0 == y1 == y2) and (z in {"A", "C", "U"})


def _duplex_energy(codon_a: str, codon_b_template: str) -> float:
    """Estimate energy of pairing 0- or -1-frame codon against 0-frame anticodon."""
    energy = 0.0
    for idx in range(3):
        ac_base = _COMPLEMENT[codon_b_template[idx]]
        c_base = codon_a[idx]
        if (c_base, ac_base) in _PAIR_FREE_ENERGY:
            pen = 1.0 if idx < 2 else 0.75
            energy += _PAIR_FREE_ENERGY[(c_base, ac_base)] * pen
        else:
            # Non-pairing mismatch penalty (stronger at 1st/2nd positions).
            energy += 2.2 if idx < 2 else 0.85
    return float(energy)


def score_frameshift_site(
    rna_seq: str,
    slip_pos: Optional[int] = None,
    spacer_length: int = 6,
    downstream_window: int = 48,
    collision_pressure: float = 0.0,
    kt_eff: float = 1.6,
) -> PRFResult:
    """Score a ``-1`` programmed ribosomal frameshifting (PRF) site biophysically.

    Combines:
    - Slippery-site duplex free-energy shift ``ddG_slip = dG_{-1} - dG_0``.
    - Spacer-length mechanical spring penalty (optimal 6-7 nt between heptamer
      end and downstream RNA secondary structure base).
    - Downstream hairpin/pseudoknot folding stability ``dG_PK`` via MFE folding.
    - Kinetic partitioning probability modulated by trailing-ribosome collision
      force (``collision_pressure in [0, 1]``).
    """
    seq = rna_seq.upper().replace("T", "U")
    if slip_pos is None:
        slip_pos = 0
        for i in range(0, max(0, len(seq) - 18)):
            if _is_slippery_heptamer(seq[i:i + 7]):
                slip_pos = i
                break

    hept = seq[slip_pos:slip_pos + 7]
    if len(hept) < 7:
        raise ValueError("RNA sequence too short to contain a 7-nt slippery site.")
    canonical = _is_slippery_heptamer(hept)

    # Frame 0 codons sitting in P- and A-sites: hept[1:4], hept[4:7].
    p0, a0 = hept[1:4], hept[4:7]
    # After -1 nt slip: hept[0:3], hept[3:6] paired to the same tRNA anticodons.
    pm1, am1 = hept[0:3], hept[3:6]
    dg_0 = _duplex_energy(p0, p0) + _duplex_energy(a0, a0)
    dg_m1 = _duplex_energy(pm1, p0) + _duplex_energy(am1, a0)
    ddg_slip = float(dg_m1 - dg_0)

    # Fold downstream pseudoknot/hairpin region starting after spacer.
    pk_start = min(len(seq), slip_pos + 7 + spacer_length)
    pk_seq = seq[pk_start:pk_start + downstream_window]
    if len(pk_seq) >= 12:
        pk_res = fold_rna_mfe(pk_seq)
        # Pseudoknot stabilization bonus for GC-rich stems.
        gc_frac = (pk_seq.count("G") + pk_seq.count("C")) / float(len(pk_seq))
        pk_bonus = 4.5 if (gc_frac > 0.55 and pk_res.mfe_kcal_mol < -6.0) else 0.0
        pk_dg = float(pk_res.mfe_kcal_mol - pk_bonus)
    else:
        pk_dg = 0.0

    # Elastic spacer penalty minimized at spacer_length = 6.5 nt.
    spacer_pen = float(0.42 * ((spacer_length - 6.5) ** 2))
    # Mechanical work supplied by downstream barrier favors -1 slip transition state.
    slip_bonus = -0.34 * pk_dg  # positive when pk_dg < 0
    non_canon_pen = 0.0 if canonical else 3.8
    # Effective free-energy difference dG* (lower => more frameshifting).
    dg_eff = float(ddg_slip + spacer_pen + non_canon_pen - slip_bonus + 0.6)
    p_base = float(1.0 / (1.0 + math.exp(max(-30.0, min(30.0, dg_eff / max(0.2, kt_eff))))))

    # Trailing ribosome collision reduces effective barrier via forward thrust.
    coll = max(0.0, min(1.0, float(collision_pressure)))
    dg_coll = dg_eff - 1.35 * coll
    p_coll = float(1.0 / (1.0 + math.exp(max(-30.0, min(30.0, dg_coll / max(0.2, kt_eff))))))

    return PRFResult(
        site_position=slip_pos,
        heptamer=hept,
        spacer_length=spacer_length,
        pseudoknot_dg=pk_dg,
        ddg_slip=ddg_slip,
        spacer_penalty=spacer_pen,
        effective_barrier_dg=dg_eff,
        frameshift_prob=p_base,
        collision_amplified_prob=p_coll,
        is_canonical_slippery=canonical,
        dual_coding_ratio=float(p_base / max(1e-9, 1.0 - p_base)),
    )


def scan_frameshift_sites(
    rna_seq: str,
    spacer_length: int = 6,
    downstream_window: int = 48,
) -> List[PRFResult]:
    """Scan a full transcript and score all canonical ``X XXY YYZ`` motifs."""
    seq = rna_seq.upper().replace("T", "U")
    hits: List[PRFResult] = []
    for i in range(0, max(0, len(seq) - 24)):
        if _is_slippery_heptamer(seq[i:i + 7]):
            hits.append(
                score_frameshift_site(
                    seq,
                    slip_pos=i,
                    spacer_length=spacer_length,
                    downstream_window=downstream_window,
                )
            )
    hits.sort(key=lambda h: -h.frameshift_prob)
    return hits
