"""Example 1: End-to-end Ribo-seq P-site calibration, ORF discovery, and TE calling."""

from __future__ import annotations

from polysoma import (
    build_coverage_tracks,
    calibrate_psite_offsets,
    call_differential_te,
    discover_orfs,
    simulate_riboseq_dataset,
)
from polysoma.visualizer import (
    render_metagene_ascii,
    render_orf_track_ascii,
    render_pause_map_ascii,
    render_te_volcano_ascii,
)


def main() -> None:
    dataset = simulate_riboseq_dataset(n_replicates=3, reads_per_sample=10000, seed=11)
    cal = calibrate_psite_offsets(dataset.transcripts, dataset.reads)
    tracks = build_coverage_tracks(dataset.transcripts, dataset.reads, cal.offsets)
    orfs = discover_orfs(dataset.transcripts, tracks, fdr_threshold=0.05)
    te = call_differential_te(dataset, tracks, fdr_threshold=0.05)

    print(render_metagene_ascii(cal))
    print()
    print(render_orf_track_ascii(orfs, max_rows=10))
    print()
    print(render_te_volcano_ascii(te))
    print()
    print(render_pause_map_ascii(te, max_rows=8))

    n_uorf = sum(1 for o in orfs if o.is_translated and o.orf_type == "uORF")
    print(
        f"\nSummary: {len(dataset.reads)} reads | {n_uorf} active uORFs | "
        f"pi0={te.pi0_estimate:.3f}"
    )


if __name__ == "__main__":
    main()
