"""Tests for finite tRNA supply-demand charging ODEs and starvation kinetics."""

from __future__ import annotations

import numpy as np
import pytest

from polysoma.genetics import generate_synthetic_transcriptome
from polysoma.trna_supply import compute_transcriptome_demand, simulate_trna_starvation


def test_trna_mass_conservation_and_selective_depletion() -> None:
    txs = generate_synthetic_transcriptome(n_genes=18, seed=7)
    res = simulate_trna_starvation(txs, starved_aa="R", stress_factor=0.06)
    assert res.mass_conservation_error < 1e-8
    assert np.all((res.charged_fraction >= -1e-9) & (res.charged_fraction <= 1.0 + 1e-9))

    # Starved arginine isoacceptors must drop dramatically more than unstarved alanines.
    r_idx = [i for i, c in enumerate(res.codons) if res.amino_acids[c] == "R"]
    a_idx = [i for i, c in enumerate(res.codons) if res.amino_acids[c] == "A"]
    mean_r_post = float(np.mean(res.charged_fraction[-1, r_idx]))
    mean_a_post = float(np.mean(res.charged_fraction[-1, a_idx]))
    assert mean_r_post < mean_a_post - 0.15


def test_trna_unstarved_stability_and_demand() -> None:
    txs = generate_synthetic_transcriptome(n_genes=10, seed=11)
    demand = compute_transcriptome_demand(txs, ["CUG", "CGA", "AUG"])
    assert len(demand) == 3 and np.all(demand > 0.0)

    mild = simulate_trna_starvation(txs, starved_aa="L", stress_factor=1.0)
    assert mild.mass_conservation_error < 1e-8
    assert np.mean(mild.charged_fraction[-1]) > 0.65

    with pytest.raises(ValueError):
        simulate_trna_starvation(txs, starved_aa="Z")
