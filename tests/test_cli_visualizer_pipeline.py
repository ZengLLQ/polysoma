"""Integration tests for full pipeline, 7-bit ASCII visualizers, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from polysoma.cli import main
from polysoma.pipeline import run_full_pipeline
from polysoma.visualizer import (
    assert_pure_ascii,
    render_folding_trajectory_ascii,
    render_isr_kinetics_ascii,
    render_metagene_ascii,
    render_orf_track_ascii,
    render_pareto_front_ascii,
    render_pause_map_ascii,
    render_polysome_gradient_ascii,
    render_sobol_bars_ascii,
    render_tasep_profile_ascii,
    render_te_volcano_ascii,
    render_trna_depletion_ascii,
)


def test_pipeline_and_all_visualizers_strict_ascii() -> None:
    rep = run_full_pipeline(
        seed=7,
        reads_per_sample=4500,
        gillespie_steps=14000,
        design_pop=16,
        design_gens=6,
        sobol_samples=16,
    )
    summary = rep.to_summary_dict()
    assert summary["gillespie_balance_error"] == 0
    assert summary["trna_mass_error"] < 1e-8
    assert summary["design_aa_preserved"] is True

    outputs = [
        render_metagene_ascii(rep.calibration),
        render_orf_track_ascii(rep.orfs),
        render_tasep_profile_ascii(rep.rfm_stalled, rep.gillespie_stalled),
        render_polysome_gradient_ascii(rep.gillespie_stalled),
        render_trna_depletion_ascii(rep.trna_stress),
        render_te_volcano_ascii(rep.te_result),
        render_pause_map_ascii(rep.te_result),
        render_isr_kinetics_ascii(rep.isr_result),
        render_folding_trajectory_ascii(rep.folding_paused),
        render_pareto_front_ascii(rep.design_result),
        render_sobol_bars_ascii(rep.sobol_result),
    ]
    for rendered in outputs:
        assert len(rendered) > 40
        assert assert_pure_ascii(rendered)


@pytest.mark.parametrize(
    "argv",
    [
        ["calibrate", "--seed", "7", "--reads", "3000"],
        ["orfs", "--seed", "7", "--reads", "3500"],
        ["simulate", "--seed", "7", "--gillespie-steps", "12000"],
        ["te", "--seed", "7", "--reads", "3500"],
        ["stress", "--seed", "7"],
        ["fold", "--seed", "7"],
        ["design", "--seed", "7", "--pop-size", "14", "--generations", "6"],
        ["benchmark", "--seed", "7", "--fast"],
    ],
)
def test_cli_subcommands_exit_zero_and_ascii(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    out_file = tmp_path / f"{argv[0]}.json"
    code = main(argv + ["--json-out", str(out_file)])
    assert code == 0
    captured = capsys.readouterr()
    assert assert_pure_ascii(captured.out)
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="ascii"))
    assert isinstance(data, dict) and len(data) >= 3
