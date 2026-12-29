"""End-to-end orchestration pipeline joining all Polysoma subsystems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import numpy as np

from polysoma.codon_design import DesignConstraints, DesignResult, optimize_codons_nsga2
from polysoma.cotrans_folding import FoldingResult, evaluate_pause_rescue
from polysoma.frameshift_isr import PRFResult, ISRResult, score_frameshift_site, simulate_isr_atf4
from polysoma.genetics import codon_elongation_rates
from polysoma.gillespie import GillespieResult, simulate_gillespie_tasep
from polysoma.io_formats import RiboDataset, simulate_riboseq_dataset
from polysoma.mrna_secondary import predict_initiation_from_utr
from polysoma.orf_discovery import ORFCandidate, discover_orfs
from polysoma.periodicity import CalibrationResult, build_coverage_tracks, calibrate_psite_offsets
from polysoma.sensitivity import SobolResult, run_translation_sobol_study
from polysoma.tasep import RFMResult, build_rfm_rates, solve_rfm_spectral
from polysoma.translation_efficiency import TEResult, call_differential_te
from polysoma.trna_supply import TRNASimResult, simulate_trna_starvation


@dataclass(frozen=True)
class PipelineReport:
    """Unified outputs of an end-to-end Polysoma computational run."""

    dataset: RiboDataset
    calibration: CalibrationResult
    orfs: list[ORFCandidate]
    te_result: TEResult
    rfm_stalled: RFMResult
    gillespie_stalled: GillespieResult
    trna_stress: TRNASimResult
    isr_result: ISRResult
    prf_result: PRFResult
    folding_fast: FoldingResult
    folding_paused: FoldingResult
    folding_rescue_gain: float
    predicted_alpha_utr: float
    utr_mfe_kcal_mol: float
    design_result: DesignResult
    sobol_result: SobolResult

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serialize concise key metrics across every subsystem for JSON export."""
        return {
            "n_transcripts": len(self.dataset.transcripts),
            "n_reads": len(self.dataset.reads),
            "offsets": self.calibration.offsets,
            "fft_periodicity_ratio": self.calibration.fft_periodicity_ratio,
            "frame_fractions": list(self.calibration.frame_fractions),
            "n_translated_orfs": sum(1 for c in self.orfs if c.is_translated),
            "n_uorfs_called": sum(
                1 for c in self.orfs if c.is_translated and c.orf_type == "uORF"
            ),
            "quadrant_counts": self.te_result.quadrant_counts,
            "pi0_estimate": self.te_result.pi0_estimate,
            "n_pause_sites": sum(1 for s in self.te_result.pause_sites if s.is_significant),
            "rfm_flux": self.rfm_stalled.flux,
            "rfm_phase": self.rfm_stalled.phase,
            "gillespie_flux": self.gillespie_stalled.flux_mean,
            "gillespie_collisions": self.gillespie_stalled.total_collisions,
            "gillespie_balance_error": self.gillespie_stalled.particle_balance_error,
            "trna_mass_error": self.trna_stress.mass_conservation_error,
            "isr_peak_atf4_fc": self.isr_result.peak_atf4_fold_change,
            "prf_frameshift_prob": self.prf_result.frameshift_prob,
            "folding_rescue_gain": self.folding_rescue_gain,
            "utr_mfe_kcal_mol": self.utr_mfe_kcal_mol,
            "predicted_alpha_utr": self.predicted_alpha_utr,
            "design_hypervolume_2d": self.design_result.hypervolume_2d,
            "design_aa_preserved": self.design_result.all_identities_preserved,
            "design_knee_flux": self.design_result.recommended.objectives.rfm_flux,
            "design_knee_folding": self.design_result.recommended.objectives.folding_native_yield,
            "sobol_s1": self.sobol_result.s1,
            "sobol_st": self.sobol_result.st,
        }


def run_full_pipeline(
    seed: int = 7,
    n_genes: int = 20,
    reads_per_sample: int = 8000,
    gillespie_steps: int = 25000,
    design_pop: int = 20,
    design_gens: int = 10,
    sobol_samples: int = 32,
) -> PipelineReport:
    """Execute the complete 11-subsystem Polysoma discovery and design pipeline."""
    ds = simulate_riboseq_dataset(
        n_replicates=3,
        reads_per_sample=reads_per_sample,
        seed=seed,
    )
    if n_genes < len(ds.transcripts):
        pass

    cal = calibrate_psite_offsets(ds.transcripts, ds.reads)
    tracks = build_coverage_tracks(ds.transcripts, ds.reads, cal.offsets)
    orfs = discover_orfs(ds.transcripts, tracks)
    te = call_differential_te(ds, tracks)

    # Pick the canonical stalled gene for RFM + Gillespie collision physics.
    stalled_tx = next((t for t in ds.transcripts if t.category == "stalled"), ds.transcripts[1])
    stall_meta = stalled_tx.metadata.get("planted_stall_codon", 40)
    stall_idx = int(stall_meta) if isinstance(stall_meta, (int, float, str)) else 40
    stall_map = {stall_idx: 0.16}
    rates = codon_elongation_rates(stalled_tx.cds_sequence, stall_positions=stall_map)
    rfm_rates = build_rfm_rates(stalled_tx.initiation_rate, rates, stalled_tx.termination_rate)
    rfm = solve_rfm_spectral(rfm_rates)
    gil = simulate_gillespie_tasep(
        stalled_tx.initiation_rate,
        rates,
        stalled_tx.termination_rate,
        footprint=10,
        n_steps=gillespie_steps,
        seed=seed,
    )

    trna = simulate_trna_starvation(ds.transcripts, starved_aa="R", stress_factor=0.08)
    isr = simulate_isr_atf4()
    # Canonical SARS-CoV-2-inspired slippery site + GC-rich pseudoknot hairpin.
    prf_seq = "AAACCCUUUAAACGGGACUGCCUGGGCCCUCGAGUCGGCCCAGGCUUGGCCCCUU"
    prf = score_frameshift_site(prf_seq, slip_pos=6, spacer_length=6, collision_pressure=0.5)

    f_fast, f_paused, gain = evaluate_pause_rescue(np.full(96, 9.5))
    alpha_pred, utr_mfe = predict_initiation_from_utr(
        stalled_tx.sequence, stalled_tx.cds_start
    )

    target_tx = next((t for t in ds.transcripts if t.gene_symbol == "GAPDH_SYN"), ds.transcripts[1])
    target_cds = target_tx.cds_sequence[:240]
    target_cds = target_cds[: (len(target_cds) // 3) * 3]
    design = optimize_codons_nsga2(
        target_cds,
        constraints=DesignConstraints(),
        pop_size=design_pop,
        generations=design_gens,
        seed=seed,
    )

    sobol = run_translation_sobol_study(n_samples=sobol_samples, seed=seed)

    return PipelineReport(
        dataset=ds,
        calibration=cal,
        orfs=orfs,
        te_result=te,
        rfm_stalled=rfm,
        gillespie_stalled=gil,
        trna_stress=trna,
        isr_result=isr,
        prf_result=prf,
        folding_fast=f_fast,
        folding_paused=f_paused,
        folding_rescue_gain=gain,
        predicted_alpha_utr=alpha_pred,
        utr_mfe_kcal_mol=utr_mfe,
        design_result=design,
        sobol_result=sobol,
    )
