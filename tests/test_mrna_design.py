"""Tests for RNA MFE/McCaskill folding and multi-objective NSGA-II codon design."""

from __future__ import annotations

import numpy as np

from polysoma.codon_design import (
    DesignConstraints,
    optimize_codons_dp,
    optimize_codons_nsga2,
)
from polysoma.genetics import generate_synthetic_transcriptome, verify_amino_acid_identity
from polysoma.mrna_secondary import (
    fold_rna_mfe,
    mccaskill_partition,
    predict_initiation_from_utr,
    window_accessibility_profile,
)


def test_rna_mfe_hairpin_and_dotbracket_balance() -> None:
    hairpin = "GGGGGGGGAAACCCCCCCC"
    res = fold_rna_mfe(hairpin)
    assert res.mfe_kcal_mol < -8.0
    assert res.n_base_pairs >= 6
    assert res.structure.count("(") == res.structure.count(")")
    assert len(res.structure) == len(hairpin)

    unstruct = "AAAAAAAAAAAAAAAAAAAAA"
    res_u = fold_rna_mfe(unstruct)
    assert res_u.mfe_kcal_mol == 0.0
    assert res_u.n_base_pairs == 0


def test_mccaskill_probability_invariants_and_accessibility() -> None:
    seq = "GGGAAACCCUUUGGGAAAUUUCCCGGGAAACCC"
    part = mccaskill_partition(seq)
    assert np.allclose(part.pair_probs, part.pair_probs.T, atol=1e-12)
    assert np.all((part.pair_probs >= 0.0) & (part.pair_probs <= 1.0 + 1e-12))
    assert part.max_row_sum <= 1.0 + 1e-8
    assert np.all((part.unpaired_probs >= 0.0) & (part.unpaired_probs <= 1.0))

    centers, energies = window_accessibility_profile(seq * 2, window=36, step=12)
    assert len(centers) == len(energies) >= 2
    alpha_open, _ = predict_initiation_from_utr("A" * 40 + "AUG" + "A" * 30, 40)
    alpha_hair, _ = predict_initiation_from_utr("G" * 20 + "AAA" + "C" * 20 + "AUG" + "G" * 20, 43)
    assert alpha_open > alpha_hair


def test_dp_and_nsga2_codon_design_preserve_protein_and_clear_motifs() -> None:
    txs = generate_synthetic_transcriptome(n_genes=6, seed=19)
    cds = txs[1].cds_sequence[:180]
    cds = cds[: (len(cds) // 3) * 3]
    cfg = DesignConstraints(forbidden_motifs=("AAUAAA", "GAATTC", "UUUUU"))

    dp_seq, dp_obj = optimize_codons_dp(cds, cfg)
    assert verify_amino_acid_identity(cds, dp_seq)
    assert dp_obj.motif_violations == 0
    assert dp_obj.cai >= 0.85

    des = optimize_codons_nsga2(cds, cfg, pop_size=20, generations=10, seed=19)
    assert des.all_identities_preserved
    assert des.hypervolume_2d > 0.0
    assert len(des.pareto_front) >= 1
    assert des.recommended.objectives.motif_violations == 0
    for cand in des.pareto_front:
        assert verify_amino_acid_identity(cds, cand.sequence)
