"""Polysoma: ribosome profiling, translation elongation physics, and mRNA design.

Provides a unified computational suite spanning Ribo-seq P-site calibration,
active ORF/uORF discovery, exact Ribosome Flow Model (RFM) spectral analysis,
extended-object TASEP and Gillespie stochastic traffic simulation, finite tRNA
supply-demand starvation kinetics, differential translation efficiency (NB-GLM
with Empirical Bayes shrinkage), Integrated Stress Response and -1 PRF modeling,
co-translational folding kinetics, Turner/McCaskill mRNA secondary structure
folding, multi-objective NSGA-II synonymous codon design, Sobol global
sensitivity analysis, and strict 7-bit ASCII terminal visualizers.
"""

from __future__ import annotations

from polysoma.benchmarks import BenchmarkReport, BenchmarkResult, run_benchmarks
from polysoma.codon_design import (
    DesignConstraints,
    DesignObjectives,
    DesignResult,
    ParetoCandidate,
    optimize_codons_dp,
    optimize_codons_nsga2,
)
from polysoma.cotrans_folding import (
    DomainSpec,
    FoldingResult,
    evaluate_pause_rescue,
    simulate_cotrans_folding,
    simulate_srp_recognition,
)
from polysoma.frameshift_isr import (
    ISRResult,
    PRFResult,
    score_frameshift_site,
    simulate_isr_atf4,
)
from polysoma.genetics import (
    TranscriptRecord,
    codon_elongation_rates,
    compute_cai,
    compute_codon_metrics,
    compute_dicodon_cps,
    compute_enc,
    compute_rscu,
    compute_tai,
    generate_synthetic_transcriptome,
    translate_rna,
    verify_amino_acid_identity,
)
from polysoma.gillespie import (
    GillespieResult,
    simulate_gillespie_tasep,
)
from polysoma.io_formats import (
    RiboDataset,
    RiboRead,
    simulate_riboseq_dataset,
)
from polysoma.mrna_secondary import (
    RNAFoldResult,
    fold_rna_mfe,
    mccaskill_partition,
    window_accessibility_profile,
)
from polysoma.orf_discovery import (
    ORFCandidate,
    discover_orfs,
)
from polysoma.periodicity import (
    CalibrationResult,
    CoverageTrack,
    build_coverage_tracks,
    calibrate_psite_offsets,
)
from polysoma.pipeline import PipelineReport, run_full_pipeline
from polysoma.sensitivity import (
    MorrisResult,
    SobolResult,
    morris_screening,
    sobol_sensitivity,
)
from polysoma.tasep import (
    PhaseDiagram,
    RFMResult,
    SMZResult,
    compute_tasep_phase_diagram,
    solve_rfm_ode,
    solve_rfm_spectral,
    solve_smz_tasep,
)
from polysoma.translation_efficiency import (
    PauseSite,
    TEResult,
    call_differential_te,
    call_pause_sites,
    compute_polarity_score,
)
from polysoma.trna_supply import (
    TRNASimResult,
    simulate_trna_starvation,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BenchmarkReport",
    "BenchmarkResult",
    "CalibrationResult",
    "CoverageTrack",
    "DesignConstraints",
    "DesignObjectives",
    "DesignResult",
    "DomainSpec",
    "FoldingResult",
    "GillespieResult",
    "ISRResult",
    "MorrisResult",
    "ORFCandidate",
    "PRFResult",
    "ParetoCandidate",
    "PauseSite",
    "PhaseDiagram",
    "PipelineReport",
    "RFMResult",
    "RNAFoldResult",
    "RiboDataset",
    "RiboRead",
    "SMZResult",
    "SobolResult",
    "TEResult",
    "TRNASimResult",
    "TranscriptRecord",
    "build_coverage_tracks",
    "calibrate_psite_offsets",
    "call_differential_te",
    "call_pause_sites",
    "codon_elongation_rates",
    "compute_cai",
    "compute_codon_metrics",
    "compute_dicodon_cps",
    "compute_enc",
    "compute_polarity_score",
    "compute_rscu",
    "compute_tai",
    "compute_tasep_phase_diagram",
    "discover_orfs",
    "evaluate_pause_rescue",
    "fold_rna_mfe",
    "generate_synthetic_transcriptome",
    "mccaskill_partition",
    "morris_screening",
    "optimize_codons_dp",
    "optimize_codons_nsga2",
    "run_benchmarks",
    "run_full_pipeline",
    "score_frameshift_site",
    "simulate_cotrans_folding",
    "simulate_gillespie_tasep",
    "simulate_isr_atf4",
    "simulate_riboseq_dataset",
    "simulate_srp_recognition",
    "simulate_trna_starvation",
    "sobol_sensitivity",
    "solve_rfm_ode",
    "solve_rfm_spectral",
    "solve_smz_tasep",
    "translate_rna",
    "verify_amino_acid_identity",
    "window_accessibility_profile",
]
