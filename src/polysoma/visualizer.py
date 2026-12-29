"""Strict 7-bit ASCII terminal visualizers for Polysoma scientific diagnostics.

Every renderer produces pure printable ASCII (byte values 0-127) using only
characters such as ``*``, ``#``, ``=``, ``-``, ``+``, ``|``, ``:``, ``.``,
``v``, ``^``, ``o``, and spaces — guaranteeing zero ``UnicodeEncodeError``
crashes on Windows cp1252 or headless CI terminals.
"""

from __future__ import annotations

import math
from typing import List, Mapping, Sequence

import numpy as np

from polysoma.codon_design import DesignResult
from polysoma.cotrans_folding import FoldingResult
from polysoma.frameshift_isr import ISRResult
from polysoma.gillespie import GillespieResult
from polysoma.orf_discovery import ORFCandidate
from polysoma.periodicity import CalibrationResult
from polysoma.sensitivity import SobolResult
from polysoma.tasep import PhaseDiagram, RFMResult
from polysoma.translation_efficiency import TEResult
from polysoma.trna_supply import TRNASimResult


def sanitize_ascii(text: str) -> str:
    """Replace any non-ASCII code point with ``'?'`` to guarantee 7-bit safety."""
    return "".join(ch if ord(ch) < 128 else "?" for ch in text)


def assert_pure_ascii(text: str) -> bool:
    """Return True if every character in ``text`` is strictly 7-bit ASCII."""
    return all(ord(ch) < 128 for ch in text)


def _resample_1d(arr: np.ndarray, width: int) -> np.ndarray:
    if len(arr) == 0:
        return np.zeros(width, dtype=float)
    if len(arr) == width:
        return arr.astype(float)
    idx = np.linspace(0, len(arr) - 1, width)
    return np.interp(idx, np.arange(len(arr)), arr.astype(float))


def render_metagene_ascii(cal: CalibrationResult, width: int = 56, height: int = 8) -> str:
    """Render start-codon P-site metagene profile and 3-nt reading frame bars."""
    w_lo, w_hi = cal.metagene_window
    agg = np.sum(np.vstack(list(cal.metagene_start.values())), axis=0)
    # Focus around [-15, +36] for crisp periodicity visibility.
    coords = np.arange(w_lo, w_hi + 1)
    mask = (coords >= -15) & (coords <= 36)
    sub = agg[mask]
    vals = _resample_1d(sub, min(width, len(sub)))
    vmax = max(1.0, float(np.max(vals)))

    lines: List[str] = [
        "=== Ribo-seq P-Site Metagene (Start Codon = 0 nt) ===",
        f"FFT 3-nt ratio: {cal.fft_periodicity_ratio:.3f} | "
        f"Rayleigh R: {cal.rayleigh_r:.3f} | "
        f"Frames F0/F1/F2: {cal.frame_fractions[0]:.2f}/"
        f"{cal.frame_fractions[1]:.2f}/{cal.frame_fractions[2]:.2f}",
    ]
    for row in range(height, 0, -1):
        thresh = (row / float(height)) * vmax
        bar = "".join("#" if v >= thresh else " " for v in vals)
        lines.append(f"{thresh:6.0f} |{bar}|")
    lines.append("       +" + "-" * len(vals) + "+")
    start_col = int(round((15.0 / 51.0) * (len(vals) - 1)))
    axis = [" "] * len(vals)
    axis[max(0, min(len(vals) - 1, start_col))] = "^"
    lines.append("        " + "".join(axis) + "  (AUG at ^)")
    off_str = " ".join(f"{k}:{v}" for k, v in sorted(cal.offsets.items()))
    lines.append(f"Offsets (len:P-site): {off_str}")
    return sanitize_ascii("\n".join(lines))


def render_orf_track_ascii(orfs: Sequence[ORFCandidate], max_rows: int = 10) -> str:
    """Render a compact ASCII table of top validated canonical/uORF/dORF calls."""
    lines = [
        "=== Actively Translated ORF / uORF Calls (BH-FDR <= 0.05) ===",
        f"{'Gene':<12} {'Type':<10} {'Start':<5} {'LenAA':>5} {'F0':>5} "
        f"{'Phase':>5} {'RPF':>6} {'qval':>9} {'Status':<6}",
        "-" * 72,
    ]
    for c in orfs[:max_rows]:
        st = "CALL" if c.is_translated else "drop"
        lines.append(
            f"{c.gene_symbol:<12} {c.orf_type:<10} {c.start_codon:<5} "
            f"{c.length_aa:>5d} {c.frame0_fraction:>5.2f} {c.phase_score:>5.2f} "
            f"{c.rpf_total:>6.0f} {c.qvalue:>9.2e} {st:<6}"
        )
    return sanitize_ascii("\n".join(lines))


def render_tasep_profile_ascii(
    rfm: RFMResult,
    gillespie: GillespieResult | None = None,
    width: int = 56,
    height: int = 8,
) -> str:
    """Render RFM steady-state density profile overlaid with optional Gillespie SSA."""
    d_rfm = _resample_1d(rfm.densities, width)
    vmax = max(0.05, float(np.max(d_rfm)))
    d_gil = None
    if gillespie is not None:
        d_gil = _resample_1d(gillespie.coverage, width)
        vmax = max(vmax, float(np.max(d_gil)))

    lines = [
        f"=== RFM / TASEP Density Profile [Phase: {rfm.phase}] ===",
        f"RFM flux J={rfm.flux:.4f} ribo/s | mean rho={rfm.mean_density:.3f} | "
        f"bottleneck=site {rfm.bottleneck_index} | res={rfm.max_continuity_residual:.1e}",
    ]
    if gillespie is not None:
        lines.append(
            f"Gillespie J={gillespie.flux_mean:.4f}+/-{gillespie.flux_se:.4f} | "
            f"collisions={gillespie.total_collisions} | bal_err={gillespie.particle_balance_error}"
        )
    for row in range(height, 0, -1):
        hi = (row / float(height)) * vmax
        lo = ((row - 1) / float(height)) * vmax
        chars: List[str] = []
        for x in range(width):
            v1 = d_rfm[x]
            hit1 = lo < v1 <= hi or (row == height and v1 >= hi)
            hit2 = False
            if d_gil is not None:
                v2 = d_gil[x]
                hit2 = lo < v2 <= hi or (row == height and v2 >= hi)
            if hit1 and hit2:
                chars.append("@")
            elif hit1:
                chars.append("*")
            elif hit2:
                chars.append("o")
            else:
                chars.append(" ")
        lines.append(f"{hi:5.2f} |{''.join(chars)}|")
    lines.append("      +" + "-" * width + "+")
    lines.append("       5' (* = RFM exact, o = Gillespie coverage, @ = overlap) 3'")
    return sanitize_ascii("\n".join(lines))


def render_phase_diagram_ascii(pd: PhaseDiagram) -> str:
    """Render 2D ``(alpha, beta)`` TASEP phase diagram heatmap."""
    glyph = {"LD": ".", "HD": "#", "MC": "*", "JAMMED": "!"}
    lines = [
        f"=== TASEP Phase Diagram (footprint l={pd.footprint}) ===",
        "      beta ->  " + " ".join(f"{b:3.1f}" for b in pd.beta_grid[::2]),
    ]
    for i in range(len(pd.alpha_grid) - 1, -1, -1):
        row = " ".join(glyph.get(str(p), "?") for p in pd.phase_grid[i])
        lines.append(f"a={pd.alpha_grid[i]:4.2f} | {row} |")
    lines.append("Legend: .=LD (initiation-limited), #=HD (termination-limited), *=MC")
    return sanitize_ascii("\n".join(lines))


def render_polysome_gradient_ascii(res: GillespieResult, width: int = 44) -> str:
    """Render simulated sucrose-gradient polysome size distribution bars."""
    items = sorted(res.polysome_histogram.items())
    pmax = max(1e-6, max((p for _, p in items), default=1.0))
    lines = [
        f"=== Polysome Gradient Distribution (mean={res.mean_ribosomes:.2f} ribo/mRNA) ===",
    ]
    for k, prob in items[:10]:
        label = "free" if k == 0 else ("mono" if k == 1 else f"{k}-some")
        bar_len = int(round((prob / pmax) * width))
        lines.append(f"{label:>7} |{'=' * bar_len:<{width}}| {prob * 100:5.1f}%")
    return sanitize_ascii("\n".join(lines))


def render_trna_depletion_ascii(res: TRNASimResult, width: int = 34) -> str:
    """Render the most depleted aminoacyl-tRNA isoacceptors after starvation."""
    lines = [
        f"=== tRNA Pool Starvation (AA={res.starved_aa}, "
        f"mass_err={res.mass_conservation_error:.1e}) ===",
        f"Final uncharged frac={res.uncharged_total_curve[-1]:.3f} | "
        f"GCN2 index={res.gcn2_activation_index[-1]:.3f}",
        f"{'Codon(AA)':<10} {'Pre':>5} {'Post':>5}  Charging (0% -> 100%)",
    ]
    for cod, aa, post in res.most_depleted_codons:
        idx = res.codons.index(cod)
        pre = float(res.charged_fraction[0, idx])
        bar_post = int(round(post * width))
        bar_pre = int(round(pre * width))
        chars = [" "] * width
        for k in range(min(width, bar_pre)):
            chars[k] = "."
        for k in range(min(width, bar_post)):
            chars[k] = "#"
        lines.append(f"{cod}({aa})    {pre:5.2f} {post:5.2f} |{''.join(chars)}|")
    lines.append("Legend: # = post-stress charged, . = lost charged pool")
    return sanitize_ascii("\n".join(lines))


def render_te_volcano_ascii(te: TEResult, width: int = 56, height: int = 12) -> str:
    """Render paired log2FC(mRNA) vs log2FC(TE) regulatory quadrant scatter."""
    grid = [[" " for _ in range(width)] for _ in range(height)]
    cx = width // 2
    cy = height // 2
    for r in range(height):
        grid[r][cx] = "|"
    for c in range(width):
        grid[cy][c] = "-"
    grid[cy][cx] = "+"

    glyphs = {
        "homodirectional": "H",
        "buffered": "B",
        "TE_only": "T",
        "mRNA_only": "R",
        "unchanged": ".",
    }
    xlim = 2.6
    ylim = 2.6
    for g in te.genes:
        x = int(round(((max(-xlim, min(xlim, g.log2fc_rna)) + xlim) / (2 * xlim)) * (width - 1)))
        y = int(round(((ylim - max(-ylim, min(ylim, g.log2fc_te))) / (2 * ylim)) * (height - 1)))
        grid[y][x] = glyphs.get(g.quadrant, "*")

    qc = te.quadrant_counts
    lines = [
        "=== Differential TE Quadrant Map (x=log2FC_RNA, y=log2FC_TE) ===",
        f"pi0={te.pi0_estimate:.2f} | H={qc['homodirectional']} B={qc['buffered']} "
        f"T={qc['TE_only']} R={qc['mRNA_only']} .=unchanged",
    ]
    for row in grid:
        lines.append("  |" + "".join(row) + "|")
    return sanitize_ascii("\n".join(lines))


def render_pause_map_ascii(te: TEResult, max_rows: int = 8) -> str:
    """Render top codon-level ribosome stall/pause sites."""
    lines = [
        "=== Ribosome Pause / Stall Sites ===",
        f"{'Gene':<12} {'Pos':>4} {'Codon':<5} {'Ctrl':>5} {'Strs':>5} "
        f"{'BG':>5} {'Z':>6} {'log2FC':>6} {'Sig':<3}",
        "-" * 60,
    ]
    for s in te.pause_sites[:max_rows]:
        sig = "YES" if s.is_significant else "no"
        lines.append(
            f"{s.gene_symbol:<12} {s.codon_index:>4d} {s.codon:<5} "
            f"{s.control_count:>5.0f} {s.stress_count:>5.0f} {s.local_bg:>5.1f} "
            f"{s.pause_z:>6.2f} {s.log2_shift:>6.2f} {sig:<3}"
        )
    return sanitize_ascii("\n".join(lines))


def render_isr_kinetics_ascii(isr: ISRResult, width: int = 56, height: int = 9) -> str:
    """Render coupled eIF2a-ATF4-GADD34-Housekeeping ISR stress curves."""
    a_norm = _resample_1d(isr.atf4_level / max(1e-6, np.max(isr.atf4_level)), width)
    p_norm = _resample_1d(isr.peif2a, width)
    h_norm = _resample_1d(np.clip(isr.housekeeping_rate, 0.0, 1.0), width)

    lines = [
        f"=== Integrated Stress Response (stress={isr.stress_window[0]:.0f}-"
        f"{isr.stress_window[1]:.0f} h) ===",
        f"Peak ATF4 fold-change={isr.peak_atf4_fold_change:.2f}x | "
        f"min housekeeping={isr.housekeeping_min_fraction:.2f}x",
    ]
    for row in range(height, 0, -1):
        hi = row / float(height)
        lo = (row - 1) / float(height)
        chars = []
        for x in range(width):
            if lo < a_norm[x] <= hi or (row == height and a_norm[x] >= hi):
                chars.append("A")
            elif lo < p_norm[x] <= hi or (row == height and p_norm[x] >= hi):
                chars.append("P")
            elif lo < h_norm[x] <= hi or (row == height and h_norm[x] >= hi):
                chars.append("h")
            else:
                chars.append(" ")
        lines.append(f"{hi:4.2f} |{''.join(chars)}|")
    lines.append("     +" + "-" * width + "+")
    lines.append("      0h (A=ATF4 norm, P=p-eIF2a, h=housekeeping) 24h")
    return sanitize_ascii("\n".join(lines))


def render_folding_trajectory_ascii(
    fold: FoldingResult,
    width: int = 56,
    height: int = 8,
) -> str:
    """Render nascent-chain native (N) vs misfolded (M) curves across codons."""
    nat = _resample_1d(fold.mean_native_curve, width)
    mis = _resample_1d(fold.mean_misfold_curve, width)
    lines = [
        f"=== Co-Translational Folding Trajectory (tunnel={fold.tunnel_length} aa) ===",
        f"Overall P(native)={fold.overall_native_yield:.3f} | "
        f"P(misfold)={fold.overall_misfold_fraction:.3f} | "
        f"P(SRP)={fold.srp_probability:.3f}",
    ]
    for row in range(height, 0, -1):
        hi = row / float(height)
        lo = (row - 1) / float(height)
        chars = []
        for x in range(width):
            if lo < nat[x] <= hi or (row == height and nat[x] >= hi):
                chars.append("N")
            elif lo < mis[x] <= hi or (row == height and mis[x] >= hi):
                chars.append("M")
            else:
                chars.append(" ")
        lines.append(f"{hi:4.2f} |{''.join(chars)}|")
    lines.append("     +" + "-" * width + "+")
    lines.append("      N-term (N = native fraction, M = misfolded trap) C-term")
    return sanitize_ascii("\n".join(lines))


def render_pareto_front_ascii(des: DesignResult, width: int = 52, height: int = 10) -> str:
    """Render NSGA-II Pareto scatter: RFM flux (x) vs co-translational P_N (y)."""
    all_pts = [des.wildtype_objectives, des.dp_objectives] + [
        c.objectives for c in des.pareto_front
    ]
    xs = [p.rfm_flux for p in all_pts]
    ys = [p.folding_native_yield for p in all_pts]
    x_lo, x_hi = min(xs) * 0.95, max(xs) * 1.05
    y_lo, y_hi = max(0.0, min(ys) - 0.05), min(1.0, max(ys) + 0.05)
    grid = [[" " for _ in range(width)] for _ in range(height)]

    def _plot(xv: float, yv: float, ch: str) -> None:
        c = int(round(((xv - x_lo) / max(1e-9, x_hi - x_lo)) * (width - 1)))
        r = int(round(((y_hi - yv) / max(1e-9, y_hi - y_lo)) * (height - 1)))
        c = max(0, min(width - 1, c))
        r = max(0, min(height - 1, r))
        grid[r][c] = ch

    for cand in des.pareto_front:
        _plot(cand.objectives.rfm_flux, cand.objectives.folding_native_yield, "*")
    _plot(des.wildtype_objectives.rfm_flux, des.wildtype_objectives.folding_native_yield, "W")
    _plot(des.dp_objectives.rfm_flux, des.dp_objectives.folding_native_yield, "D")
    _plot(
        des.recommended.objectives.rfm_flux,
        des.recommended.objectives.folding_native_yield,
        "@",
    )

    lines = [
        f"=== NSGA-II Codon Design Pareto (HV={des.hypervolume_2d:.4f}, "
        f"front={len(des.pareto_front)}) ===",
        f"AA preserved: {des.all_identities_preserved} | "
        f"Knee flux={des.recommended.objectives.rfm_flux:.4f} | "
        f"P_N={des.recommended.objectives.folding_native_yield:.3f} | "
        f"U={des.recommended.objectives.uridine_fraction:.3f}",
    ]
    for idx, row in enumerate(grid):
        yv = y_hi - (idx / max(1, height - 1)) * (y_hi - y_lo)
        lines.append(f"{yv:4.2f} |{''.join(row)}|")
    lines.append("     +" + "-" * width + "+")
    lines.append(f"      flux {x_lo:.3f} -> {x_hi:.3f} (W=WT, D=DP, *=front, @=TOPSIS)")
    return sanitize_ascii("\n".join(lines))


def render_sobol_bars_ascii(sobol: SobolResult, width: int = 36) -> str:
    """Render horizontal Jansen Saltelli-Sobol ``S1`` (``#``) vs ``ST`` (``=``) bars."""
    lines = [
        f"=== Sobol Global Sensitivity (N={sobol.n_base_samples}, evals={sobol.n_evaluations}) ===",
    ]
    ranked = sorted(sobol.param_names, key=lambda p: -sobol.st[p])
    for name in ranked:
        s1 = sobol.s1[name]
        st = sobol.st[name]
        n_st = min(width, int(round(st * width)))
        n_s1 = min(n_st, int(round(s1 * width)))
        bar = "#" * n_s1 + "=" * (n_st - n_s1)
        lines.append(f"{name:<14} |{bar:<{width}}| S1={s1:.2f} ST={st:.2f}")
    lines.append("Legend: # = first-order S1, = = interaction excess (ST - S1)")
    return sanitize_ascii("\n".join(lines))


def render_benchmark_table_ascii(rows: Sequence[Mapping[str, object]]) -> str:
    """Render a compact ASCII verification summary table."""
    lines = [
        f"{'Benchmark':<32} {'Metric':<28} {'Value':>10} {'Status':>7}",
        "-" * 81,
    ]
    for r in rows:
        val = float(r["value"])  # type: ignore[arg-type]
        val_s = f"{val:.2e}" if (0 < abs(val) < 1e-2) else f"{val:.4f}"
        st = "PASS" if r["passed"] else "FAIL"
        lines.append(f"{str(r['name']):<32} {str(r['metric']):<28} {val_s:>10} {st:>7}")
    return sanitize_ascii("\n".join(lines))


def format_kv_banner(title: str, pairs: Mapping[str, object]) -> str:
    """Format a compact ASCII key-value banner header."""
    lines = [f"=== {title} ==="]
    for k, v in pairs.items():
        if isinstance(v, float) and math.isfinite(v):
            lines.append(f"  {k:<26}: {v:.4f}")
        else:
            lines.append(f"  {k:<26}: {v}")
    return sanitize_ascii("\n".join(lines))
