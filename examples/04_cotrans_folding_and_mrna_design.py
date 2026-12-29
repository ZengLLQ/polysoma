"""Example 4: Co-translational pause rescue, RNA MFE/McCaskill, and NSGA-II design."""

from __future__ import annotations

import numpy as np

from polysoma import (
    DesignConstraints,
    evaluate_pause_rescue,
    fold_rna_mfe,
    generate_synthetic_transcriptome,
    mccaskill_partition,
    optimize_codons_nsga2,
    verify_amino_acid_identity,
)
from polysoma.sensitivity import run_translation_sobol_study
from polysoma.visualizer import (
    format_kv_banner,
    render_folding_trajectory_ascii,
    render_pareto_front_ascii,
    render_sobol_bars_ascii,
)


def main() -> None:
    fast, paused, gain = evaluate_pause_rescue(np.full(96, 9.5), pause_factor=0.14)
    print(render_folding_trajectory_ascii(paused))
    print(f"Pause-cluster rescue dP_N = +{gain:.3f} (fast={fast.overall_native_yield:.3f} -> "
          f"paused={paused.overall_native_yield:.3f})")
    print()

    utr_frag = "GGGAAACCCUUUGGGAAAUUUCCCGGGAAACCC"
    mfe = fold_rna_mfe(utr_frag)
    part = mccaskill_partition(utr_frag)
    print(
        format_kv_banner(
            "5'-UTR Secondary Structure & McCaskill",
            {
                "mfe_kcal_mol": mfe.mfe_kcal_mol,
                "structure": mfe.structure,
                "ensemble_dg_kcal_mol": part.ensemble_dg,
                "max_row_sum_prob": part.max_row_sum,
            },
        )
    )
    print()

    txs = generate_synthetic_transcriptome(n_genes=8, seed=29)
    target = next(t for t in txs if t.gene_symbol == "GAPDH_SYN")
    cds = target.cds_sequence[:240]
    cds = cds[: (len(cds) // 3) * 3]
    des = optimize_codons_nsga2(
        cds,
        constraints=DesignConstraints(forbidden_motifs=("AAUAAA", "GAATTC", "UUUUU")),
        pop_size=24,
        generations=12,
        seed=29,
    )
    print(render_pareto_front_ascii(des))
    assert verify_amino_acid_identity(cds, des.recommended.sequence)
    print()

    sobol = run_translation_sobol_study(n_samples=32, seed=29)
    print(render_sobol_bars_ascii(sobol))


if __name__ == "__main__":
    main()
