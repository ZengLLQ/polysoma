"""Tests for Sobol global sensitivity, Morris screening, and benchmark suite."""

from __future__ import annotations

import numpy as np

from polysoma.benchmarks import run_benchmarks
from polysoma.sensitivity import (
    bootstrap_ci,
    check_sobol_additivity,
    morris_screening,
    sobol_sensitivity,
    summarize_sobol_ranking,
)


def test_sobol_ishigami_like_additive_model() -> None:
    def linear_model(x: np.ndarray) -> float:
        return float(4.0 * x[0] + 1.0 * x[1] + 0.05 * x[2])

    res = sobol_sensitivity(
        linear_model,
        param_names=["dominant", "moderate", "weak"],
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        n_samples=160,
        n_bootstrap=80,
        seed=7,
    )
    assert res.s1["dominant"] > 0.80
    assert res.st["dominant"] > res.st["moderate"] > res.st["weak"]
    ranking = summarize_sobol_ranking(res)
    assert ranking[0][0] == "dominant"
    assert check_sobol_additivity(res) < 0.15


def test_morris_screening_and_bootstrap_ci() -> None:
    def model(x: np.ndarray) -> float:
        return float(5.0 * x[0] + 0.2 * x[1] + 2.0 * x[0] * x[2])

    m_res = morris_screening(
        model,
        param_names=["a", "b", "c"],
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        n_trajectories=14,
        seed=11,
    )
    assert m_res.mu_star["a"] > m_res.mu_star["b"]
    pt, lo, hi = bootstrap_ci(np.arange(1.0, 21.0), seed=3)
    assert lo <= pt <= hi


def test_all_12_verification_benchmarks_pass() -> None:
    rep = run_benchmarks(seed=7, fast=True)
    failed = [r.name for r in rep.results if not r.passed]
    assert rep.all_passed, f"Failed benchmarks: {failed}"
    assert rep.n_total == 12
