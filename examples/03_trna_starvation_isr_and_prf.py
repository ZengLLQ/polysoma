"""Example 3: tRNA pool starvation, ATF4 ISR upregulation, and -1 PRF scoring."""

from __future__ import annotations

from polysoma import (
    generate_synthetic_transcriptome,
    score_frameshift_site,
    simulate_isr_atf4,
    simulate_trna_starvation,
)
from polysoma.frameshift_isr import scan_frameshift_sites
from polysoma.visualizer import (
    format_kv_banner,
    render_isr_kinetics_ascii,
    render_trna_depletion_ascii,
)


def main() -> None:
    txs = generate_synthetic_transcriptome(n_genes=16, seed=23)
    trna = simulate_trna_starvation(txs, starved_aa="R", stress_factor=0.06)
    isr = simulate_isr_atf4(stress_window=(2.0, 14.0), stress_strength=2.8)

    viral_like_rna = (
        "ACUGACUUUAAACGGGACUGCCUGGGCCCUCGAGUCGGCCCAGGCUUGGCCCCUUAAGGCCA"
        "AAAUUUAAAGUGCCGGCCGGAAGGCUGGCCGGCCUUU"
    )
    hits = scan_frameshift_sites(viral_like_rna)
    best = score_frameshift_site(
        viral_like_rna, slip_pos=6, spacer_length=6, collision_pressure=0.7
    )

    print(render_trna_depletion_ascii(trna))
    print()
    print(render_isr_kinetics_ascii(isr))
    print()
    print(
        format_kv_banner(
            "-1 PRF Biophysics Summary",
            {
                "scanned_motifs": len(hits),
                "top_heptamer": best.heptamer,
                "pseudoknot_dg_kcal": best.pseudoknot_dg,
                "ddg_slip_kcal": best.ddg_slip,
                "base_frameshift_prob": best.frameshift_prob,
                "collision_amplified_prob": best.collision_amplified_prob,
                "dual_coding_ratio": best.dual_coding_ratio,
            },
        )
    )


if __name__ == "__main__":
    main()
