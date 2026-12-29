"""Co-translational nascent-chain folding kinetics and SRP pausing model.

Models sequential domain folding along a translating ribosome using codon-level
dwell times ``tau_i = 1 / v_i`` (from the RFM/TASEP solver) and a 4-state
Markov master equation per protein domain (``U`` unfolded, ``I`` intermediate,
``M`` misfolded kinetic trap, ``N`` native folded) integrated exactly via
matrix exponentiation (``scipy.linalg.expm``) at every codon step.

Key biophysical features:
- **Ribosomal exit tunnel delay** (default 30 aa): a domain begins folding
  only once its C-terminal boundary emerges from the peptide tunnel.
- **Plaxco-Simons-Baker Relative Contact Order (RCO)** scaling of folding rates.
- **Synonymous pause-cluster rescue**: compares native yield ``P_N`` between
  rapidly translated optimal sequences (kinetic trap accumulation) and
  sequences retaining a strategic rare-codon pause cluster after domain exit.
- **SRP (Signal Recognition Particle) recognition probability** at hydrophobic
  signal/transmembrane segments gated by local translation slowdown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg


@dataclass(frozen=True)
class DomainSpec:
    """Structural domain specification for co-translational folding kinetics."""

    name: str
    start_aa: int
    end_aa: int
    rco: float = 0.14
    k_ui_base: float = 2.6
    k_in_base: float = 1.9
    k_im_trap: float = 0.72
    k_rescue: float = 0.08
    has_signal_peptide: bool = False


@dataclass(frozen=True)
class FoldingResult:
    """Nascent-chain folding state trajectory and native-yield summary."""

    n_codons: int
    tunnel_length: int
    domains: List[DomainSpec]
    state_probs: Dict[str, np.ndarray]  # domain -> (n_codons, 4) [U, I, M, N]
    mean_native_curve: np.ndarray
    mean_misfold_curve: np.ndarray
    domain_native_yield: Dict[str, float]
    domain_misfold_fraction: Dict[str, float]
    overall_native_yield: float
    overall_misfold_fraction: float
    srp_probability: float
    probability_mass_error: float


def default_multidomain_spec(n_codons: int) -> List[DomainSpec]:
    """Create a realistic two-domain + linker architecture spanning ``n_codons``."""
    d1_end = max(16, int(0.32 * n_codons))
    d2_start = min(n_codons - 15, d1_end + max(5, int(0.08 * n_codons)))
    d2_end = max(d2_start + 10, n_codons - 4)
    return [
        DomainSpec(
            name="Domain_N",
            start_aa=0,
            end_aa=d1_end,
            rco=0.13,
            k_ui_base=3.0,
            k_in_base=2.2,
            k_im_trap=1.25,
            k_rescue=0.04,
            has_signal_peptide=True,
        ),
        DomainSpec(
            name="Domain_C",
            start_aa=d2_start,
            end_aa=d2_end,
            rco=0.19,
            k_ui_base=2.1,
            k_in_base=1.5,
            k_im_trap=1.15,
            k_rescue=0.04,
        ),
    ]


def _folding_generator(
    k_ui: float,
    k_in: float,
    k_im: float,
    k_rescue: float,
    k_unfold: float = 0.08,
) -> np.ndarray:
    """Build column-stochastic 4x4 CTMC generator matrix for ``[U, I, M, N]``."""
    Q = np.zeros((4, 4), dtype=float)
    # Transitions: U(0)->I(1), I(1)->N(3), I(1)->M(2), M(2)->I(1), I(1)->U(0), N(3)->I(1)
    Q[1, 0] = k_ui
    Q[0, 0] = -k_ui

    Q[0, 1] = k_unfold
    Q[2, 1] = k_im
    Q[3, 1] = k_in
    Q[1, 1] = -(k_unfold + k_im + k_in)

    Q[1, 2] = k_rescue
    Q[2, 2] = -k_rescue

    # Native state is stabilized relative to intermediate.
    k_ni = 0.03 * k_in
    Q[1, 3] = k_ni
    Q[3, 3] = -k_ni
    return Q


def simulate_cotrans_folding(
    elongation_rates: Sequence[float] | np.ndarray,
    domains: Optional[Sequence[DomainSpec]] = None,
    tunnel_length: int = 30,
    post_release_time: float = 1.6,
) -> FoldingResult:
    """Simulate sequential co-translational folding via exact matrix exponentials.

    When nascent-chain length ``L`` crosses ``domain.end_aa + tunnel_length``,
    the domain emerges cleanly from the ribosome exit tunnel and folds with
    Plaxco-Simons-Baker RCO-scaled rates while avoiding inter-domain
    entanglement/misfolding traps (which intensify if downstream domains
    emerge before the upstream domain achieves native state ``N``!).
    """
    rates = np.clip(np.asarray(elongation_rates, dtype=float), 0.05, 50.0)
    n = len(rates)
    dom_list = list(default_multidomain_spec(n) if domains is None else domains)
    dwell = 1.0 / rates

    state_probs: Dict[str, np.ndarray] = {}
    max_mass_err = 0.0
    for d in dom_list:
        probs = np.zeros((n, 4), dtype=float)
        p = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        exit_aa = min(n - 1, d.end_aa + tunnel_length)
        # Plaxco-Simons-Baker ln(k_f) ~ -a * RCO penalty.
        rco_factor = math.exp(-7.5 * (d.rco - 0.12))
        for pos in range(n):
            dt = float(dwell[pos])
            if pos < max(0, exit_aa - 12):
                # Buried inside exit tunnel: no tertiary folding yet.
                pass
            elif pos < exit_aa:
                # Partial emergence: weak intermediate formation only, high misfold risk if fast.
                k_ui = 0.45 * d.k_ui_base * rco_factor
                k_in = 0.18 * d.k_in_base * rco_factor
                k_im = 0.55 * d.k_im_trap
                Q = _folding_generator(k_ui, k_in, k_im, d.k_rescue)
                p = linalg.expm(Q * dt) @ p
            else:
                # Fully emerged domain folds into native state: solo folding is
                # low-trap (0.18x), while premature emergence of the downstream
                # domain induces severe inter-domain hydrophobic entanglement (3.8x).
                crowding = 0.18
                for other in dom_list:
                    if other.name != d.name and other.start_aa > d.end_aa:
                        other_exit = min(n - 1, other.end_aa + tunnel_length)
                        if pos >= other_exit - 8:
                            crowding = 3.8
                            break
                k_ui = d.k_ui_base * rco_factor
                k_in = d.k_in_base * rco_factor
                k_im = d.k_im_trap * crowding * (1.0 - 0.5 * p[3])
                Q = _folding_generator(k_ui, k_in, k_im, d.k_rescue)
                p = linalg.expm(Q * dt) @ p
            p = np.maximum(0.0, p)
            mass_err = abs(float(p.sum()) - 1.0)
            max_mass_err = max(max_mass_err, mass_err)
            if p.sum() > 0.0:
                p /= p.sum()
            probs[pos] = p

        # Post-termination release: un-folded upstream domains risk cytosolic aggregation
        # when Domain_C is present simultaneously; already-native domains remain protected.
        if post_release_time > 0.0:
            other_present = any(other.start_aa > d.end_aa for other in dom_list)
            trap_mult = 2.8 if other_present else 0.18
            Q_rel = _folding_generator(
                d.k_ui_base * rco_factor,
                d.k_in_base * rco_factor,
                d.k_im_trap * trap_mult * (1.0 - 0.5 * probs[-1, 3]),
                d.k_rescue,
            )
            p_end = linalg.expm(Q_rel * post_release_time) @ probs[-1]
            p_end = np.maximum(0.0, p_end)
            p_end /= max(1e-15, float(p_end.sum()))
            probs[-1] = p_end
        state_probs[d.name] = probs

    dom_native = {d.name: float(state_probs[d.name][-1, 3]) for d in dom_list}
    dom_misfold = {d.name: float(state_probs[d.name][-1, 2]) for d in dom_list}
    stack = np.stack([state_probs[d.name] for d in dom_list], axis=0)
    mean_native = stack[:, :, 3].mean(axis=0)
    mean_misfold = stack[:, :, 2].mean(axis=0)
    overall_native = float(np.prod(list(dom_native.values())))
    overall_misfold = float(1.0 - np.prod([1.0 - v for v in dom_misfold.values()]))

    srp_prob = simulate_srp_recognition(rates)
    return FoldingResult(
        n_codons=n,
        tunnel_length=tunnel_length,
        domains=dom_list,
        state_probs=state_probs,
        mean_native_curve=mean_native,
        mean_misfold_curve=mean_misfold,
        domain_native_yield=dom_native,
        domain_misfold_fraction=dom_misfold,
        overall_native_yield=overall_native,
        overall_misfold_fraction=overall_misfold,
        srp_probability=srp_prob,
        probability_mass_error=max_mass_err,
    )


def simulate_srp_recognition(
    elongation_rates: Sequence[float] | np.ndarray,
    signal_window: Tuple[int, int] = (35, 58),
    k_srp_bind: float = 0.85,
) -> float:
    """Compute SRP co-translational targeting probability across the exposure window.

    A slow elongation cluster downstream of the signal peptide (codons ~35-58)
    prolongs nascent-chain residence at the ribosome exit tunnel, increasing
    ``P_SRP = 1 - exp(-k_SRP * tau_window)``.
    """
    rates = np.clip(np.asarray(elongation_rates, dtype=float), 0.05, 50.0)
    lo = max(0, min(len(rates) - 1, signal_window[0]))
    hi = max(lo + 1, min(len(rates), signal_window[1]))
    tau_window = float(np.sum(1.0 / rates[lo:hi]))
    return float(1.0 - math.exp(-k_srp_bind * tau_window))


def evaluate_pause_rescue(
    fast_rates: Sequence[float] | np.ndarray,
    pause_center: Optional[int] = None,
    pause_width: int = 8,
    pause_factor: float = 0.10,
    domains: Optional[Sequence[DomainSpec]] = None,
    tunnel_length: int = 30,
) -> Tuple[FoldingResult, FoldingResult, float]:
    """Compare fast uniform translation vs synonymous inter-domain pause rescue."""
    base = np.asarray(fast_rates, dtype=float).copy()
    doms = default_multidomain_spec(len(base)) if domains is None else list(domains)
    d1_exit = min(len(base) - pause_width - 1, doms[0].end_aa + tunnel_length)
    if pause_center is None:
        pause_center = min(len(base) - pause_width - 1, d1_exit + pause_width // 2 + 2)
    paused = base.copy()
    lo = max(d1_exit, pause_center - pause_width // 2)
    hi = min(len(base), lo + pause_width)
    paused[lo:hi] *= pause_factor
    res_fast = simulate_cotrans_folding(base, domains=doms, tunnel_length=tunnel_length)
    res_paused = simulate_cotrans_folding(paused, domains=doms, tunnel_length=tunnel_length)
    gain = float(res_paused.overall_native_yield - res_fast.overall_native_yield)
    return res_fast, res_paused, gain
