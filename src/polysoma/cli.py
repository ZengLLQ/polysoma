"""Command-line interface for Polysoma (9 subcommands, pure 7-bit ASCII output)."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np

from polysoma.benchmarks import run_benchmarks
from polysoma.codon_design import DesignConstraints, optimize_codons_nsga2
from polysoma.cotrans_folding import evaluate_pause_rescue
from polysoma.frameshift_isr import score_frameshift_site, simulate_isr_atf4
from polysoma.genetics import codon_elongation_rates, generate_synthetic_transcriptome
from polysoma.gillespie import simulate_gillespie_tasep
from polysoma.io_formats import export_json, simulate_riboseq_dataset
from polysoma.orf_discovery import discover_orfs
from polysoma.periodicity import build_coverage_tracks, calibrate_psite_offsets
from polysoma.pipeline import run_full_pipeline
from polysoma.tasep import build_rfm_rates, compute_tasep_phase_diagram, solve_rfm_spectral
from polysoma.translation_efficiency import call_differential_te
from polysoma.trna_supply import simulate_trna_starvation
from polysoma.visualizer import (
    format_kv_banner,
    render_benchmark_table_ascii,
    render_folding_trajectory_ascii,
    render_isr_kinetics_ascii,
    render_metagene_ascii,
    render_orf_track_ascii,
    render_pareto_front_ascii,
    render_pause_map_ascii,
    render_phase_diagram_ascii,
    render_polysome_gradient_ascii,
    render_sobol_bars_ascii,
    render_tasep_profile_ascii,
    render_te_volcano_ascii,
    render_trna_depletion_ascii,
)


def _cmd_demo(args: argparse.Namespace) -> int:
    rep = run_full_pipeline(
        seed=args.seed,
        reads_per_sample=6000,
        gillespie_steps=18000,
        design_pop=18,
        design_gens=8,
        sobol_samples=24,
    )
    print(format_kv_banner("POLYSOMA FULL TRANSLATION BIOPHYSICS DEMO", rep.to_summary_dict()))
    print()
    print(render_metagene_ascii(rep.calibration))
    print()
    print(render_tasep_profile_ascii(rep.rfm_stalled, rep.gillespie_stalled))
    print()
    print(render_te_volcano_ascii(rep.te_result))
    print()
    print(render_isr_kinetics_ascii(rep.isr_result))
    print()
    print(render_folding_trajectory_ascii(rep.folding_paused))
    print()
    print(render_pareto_front_ascii(rep.design_result))
    print()
    print(render_sobol_bars_ascii(rep.sobol_result))
    if args.json_out:
        export_json(rep.to_summary_dict(), args.json_out)
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    ds = simulate_riboseq_dataset(seed=args.seed, reads_per_sample=args.reads)
    cal = calibrate_psite_offsets(ds.transcripts, ds.reads)
    print(render_metagene_ascii(cal))
    if args.json_out:
        export_json(
            {
                "offsets": cal.offsets,
                "fft_periodicity_ratio": cal.fft_periodicity_ratio,
                "rayleigh_r": cal.rayleigh_r,
                "frame_fractions": list(cal.frame_fractions),
                "frame_chi2": cal.frame_chi2,
                "frame_pvalue": cal.frame_pvalue,
            },
            args.json_out,
        )
    return 0


def _cmd_orfs(args: argparse.Namespace) -> int:
    ds = simulate_riboseq_dataset(seed=args.seed, reads_per_sample=args.reads)
    cal = calibrate_psite_offsets(ds.transcripts, ds.reads)
    tracks = build_coverage_tracks(ds.transcripts, ds.reads, cal.offsets)
    orfs = discover_orfs(ds.transcripts, tracks, fdr_threshold=args.fdr)
    print(render_orf_track_ascii(orfs, max_rows=args.top))
    if args.json_out:
        export_json(
            {
                "fdr_threshold": args.fdr,
                "n_called": sum(1 for c in orfs if c.is_translated),
                "orfs": [c.__dict__ for c in orfs[: args.top]],
            },
            args.json_out,
        )
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    txs = generate_synthetic_transcriptome(n_genes=12, seed=args.seed)
    stalled = next((t for t in txs if t.category == "stalled"), txs[1])
    st_meta = stalled.metadata.get("planted_stall_codon", 40)
    st_idx = int(st_meta) if isinstance(st_meta, (int, float, str)) else 40
    rates = codon_elongation_rates(stalled.cds_sequence, stall_positions={st_idx: 0.16})
    rfm = solve_rfm_spectral(build_rfm_rates(args.alpha, rates, args.beta))
    gil = simulate_gillespie_tasep(
        args.alpha,
        rates,
        args.beta,
        footprint=args.footprint,
        n_steps=args.gillespie_steps,
        seed=args.seed,
    )
    pd = compute_tasep_phase_diagram(n_sites=30, footprint=1, grid_size=9)
    print(render_tasep_profile_ascii(rfm, gil))
    print()
    print(render_polysome_gradient_ascii(gil))
    print()
    print(render_phase_diagram_ascii(pd))
    if args.json_out:
        export_json(
            {
                "rfm_flux": rfm.flux,
                "rfm_phase": rfm.phase,
                "bottleneck_index": rfm.bottleneck_index,
                "gillespie_flux": gil.flux_mean,
                "gillespie_se": gil.flux_se,
                "collisions": gil.total_collisions,
                "particle_balance_error": gil.particle_balance_error,
            },
            args.json_out,
        )
    return 0


def _cmd_te(args: argparse.Namespace) -> int:
    ds = simulate_riboseq_dataset(seed=args.seed, reads_per_sample=args.reads)
    cal = calibrate_psite_offsets(ds.transcripts, ds.reads)
    tracks = build_coverage_tracks(ds.transcripts, ds.reads, cal.offsets)
    te = call_differential_te(ds, tracks, fdr_threshold=args.fdr)
    print(render_te_volcano_ascii(te))
    print()
    print(render_pause_map_ascii(te, max_rows=10))
    if args.json_out:
        export_json(
            {
                "quadrant_counts": te.quadrant_counts,
                "pi0_estimate": te.pi0_estimate,
                "n_pause_sites": sum(1 for s in te.pause_sites if s.is_significant),
            },
            args.json_out,
        )
    return 0


def _cmd_stress(args: argparse.Namespace) -> int:
    txs = generate_synthetic_transcriptome(n_genes=16, seed=args.seed)
    trna = simulate_trna_starvation(txs, starved_aa=args.aa, stress_factor=args.factor)
    isr = simulate_isr_atf4()
    prf = score_frameshift_site(
        "AAACCCUUUAAACGGGACUGCCUGGGCCCUCGAGUCGGCCCAGGCUUGGCCCCUU",
        slip_pos=6,
        spacer_length=6,
        collision_pressure=0.5,
    )
    print(render_trna_depletion_ascii(trna))
    print()
    print(render_isr_kinetics_ascii(isr))
    print()
    print(
        format_kv_banner(
            "-1 Programmed Ribosomal Frameshifting Site",
            {
                "heptamer": prf.heptamer,
                "canonical_slippery": prf.is_canonical_slippery,
                "pseudoknot_dg_kcal": prf.pseudoknot_dg,
                "ddg_slip_kcal": prf.ddg_slip,
                "frameshift_prob": prf.frameshift_prob,
                "collision_amplified_prob": prf.collision_amplified_prob,
            },
        )
    )
    if args.json_out:
        export_json(
            {
                "starved_aa": trna.starved_aa,
                "mass_conservation_error": trna.mass_conservation_error,
                "isr_peak_atf4_fc": isr.peak_atf4_fold_change,
                "prf_frameshift_prob": prf.frameshift_prob,
            },
            args.json_out,
        )
    return 0


def _cmd_fold(args: argparse.Namespace) -> int:
    rates = np.full(args.length, 9.5, dtype=float)
    f_fast, f_paused, gain = evaluate_pause_rescue(rates, pause_factor=args.pause_factor)
    print(
        format_kv_banner(
            "Co-Translational Pause-Cluster Rescue",
            {
                "fast_native_yield": f_fast.overall_native_yield,
                "paused_native_yield": f_paused.overall_native_yield,
                "rescue_gain_dP_N": gain,
                "fast_srp_prob": f_fast.srp_probability,
                "paused_srp_prob": f_paused.srp_probability,
                "max_mass_error": max(
                    f_fast.probability_mass_error, f_paused.probability_mass_error
                ),
            },
        )
    )
    print()
    print(render_folding_trajectory_ascii(f_paused))
    if args.json_out:
        export_json(
            {
                "fast_native_yield": f_fast.overall_native_yield,
                "paused_native_yield": f_paused.overall_native_yield,
                "rescue_gain": gain,
                "srp_probability": f_paused.srp_probability,
            },
            args.json_out,
        )
    return 0


def _cmd_design(args: argparse.Namespace) -> int:
    txs = generate_synthetic_transcriptome(n_genes=8, seed=args.seed)
    target = next((t for t in txs if t.gene_symbol == "GAPDH_SYN"), txs[1])
    cds = target.cds_sequence[:240]
    cds = cds[: (len(cds) // 3) * 3]
    res = optimize_codons_nsga2(
        cds,
        constraints=DesignConstraints(),
        pop_size=args.pop_size,
        generations=args.generations,
        seed=args.seed,
    )
    print(render_pareto_front_ascii(res))
    if args.json_out:
        export_json(
            {
                "all_identities_preserved": res.all_identities_preserved,
                "hypervolume_2d": res.hypervolume_2d,
                "wt_flux": res.wildtype_objectives.rfm_flux,
                "dp_flux": res.dp_objectives.rfm_flux,
                "knee_flux": res.recommended.objectives.rfm_flux,
                "knee_folding": res.recommended.objectives.folding_native_yield,
                "knee_uridine": res.recommended.objectives.uridine_fraction,
                "knee_motifs": res.recommended.objectives.motif_violations,
            },
            args.json_out,
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    rep = run_benchmarks(seed=args.seed, fast=args.fast)
    rows = [r.__dict__ for r in rep.results]
    print(f"=== Polysoma Verification Suite ({rep.n_passed}/{rep.n_total} passed) ===")
    print(render_benchmark_table_ascii(rows))
    print(f"Total runtime: {rep.total_runtime_ms:.1f} ms")
    if args.json_out:
        export_json(
            {
                "n_passed": rep.n_passed,
                "n_total": rep.n_total,
                "all_passed": rep.all_passed,
                "total_runtime_ms": rep.total_runtime_ms,
                "results": rows,
            },
            args.json_out,
        )
    return 0 if rep.all_passed else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``argparse`` CLI parser."""
    parser = argparse.ArgumentParser(
        prog="polysoma",
        description=(
            "Ribosome profiling, translation elongation traffic physics, "
            "differential translation efficiency, co-translational folding, "
            "and multi-objective mRNA codon design."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=7, help="Deterministic PRNG seed.")
        p.add_argument("--json-out", type=str, default=None, help="Optional JSON export path.")

    p_demo = sub.add_parser("demo", help="Run full integrated multi-subsystem demo.")
    _common(p_demo)
    p_demo.set_defaults(func=_cmd_demo)

    p_cal = sub.add_parser("calibrate", help="Calibrate P-site offsets and 3-nt periodicity.")
    _common(p_cal)
    p_cal.add_argument("--reads", type=int, default=8000, help="Reads per sample.")
    p_cal.set_defaults(func=_cmd_calibrate)

    p_orf = sub.add_parser("orfs", help="Discover actively translated ORFs and uORFs.")
    _common(p_orf)
    p_orf.add_argument("--reads", type=int, default=10000, help="Reads per sample.")
    p_orf.add_argument("--fdr", type=float, default=0.05, help="BH-FDR threshold.")
    p_orf.add_argument("--top", type=int, default=12, help="Rows to display.")
    p_orf.set_defaults(func=_cmd_orfs)

    p_sim = sub.add_parser("simulate", help="Simulate RFM, Gillespie TASEP, and phase map.")
    _common(p_sim)
    p_sim.add_argument("--alpha", type=float, default=0.32, help="Initiation rate (1/s).")
    p_sim.add_argument("--beta", type=float, default=0.95, help="Termination rate (1/s).")
    p_sim.add_argument("--footprint", type=int, default=10, help="Ribosome footprint (codons).")
    p_sim.add_argument("--gillespie-steps", type=int, default=40000, help="SSA event steps.")
    p_sim.set_defaults(func=_cmd_simulate)

    p_te = sub.add_parser("te", help="Run NB-GLM differential TE and pause-site calling.")
    _common(p_te)
    p_te.add_argument("--reads", type=int, default=10000, help="Reads per sample.")
    p_te.add_argument("--fdr", type=float, default=0.05, help="FDR threshold.")
    p_te.set_defaults(func=_cmd_te)

    p_str = sub.add_parser("stress", help="Simulate tRNA starvation, ISR ATF4, and -1 PRF.")
    _common(p_str)
    p_str.add_argument("--aa", type=str, default="R", help="Amino acid to starve.")
    p_str.add_argument("--factor", type=float, default=0.08, help="Remaining AA fraction.")
    p_str.set_defaults(func=_cmd_stress)

    p_fld = sub.add_parser("fold", help="Simulate co-translational folding & pause rescue.")
    _common(p_fld)
    p_fld.add_argument("--length", type=int, default=96, help="CDS length (codons).")
    p_fld.add_argument("--pause-factor", type=float, default=0.14, help="Pause slowdown factor.")
    p_fld.set_defaults(func=_cmd_fold)

    p_des = sub.add_parser("design", help="Run DP + NSGA-II synonymous codon optimization.")
    _common(p_des)
    p_des.add_argument("--pop-size", type=int, default=24, help="NSGA-II population size.")
    p_des.add_argument("--generations", type=int, default=12, help="NSGA-II generations.")
    p_des.set_defaults(func=_cmd_design)

    p_bmk = sub.add_parser("benchmark", help="Verify exact theorems and conservation laws.")
    _common(p_bmk)
    p_bmk.add_argument("--fast", action="store_true", help="Faster settings for smoke CI.")
    p_bmk.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for ``polysoma`` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
