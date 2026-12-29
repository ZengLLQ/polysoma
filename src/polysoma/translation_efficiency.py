"""Differential translation efficiency (NB-GLM), pause calling, and polarity.

Implements paired RNA-seq + Ribo-seq differential analysis modeled as a
Negative Binomial generalized linear model with log link and interaction term:

.. math::

    \\log \\mu_{g,i} = \\beta_0 + \\beta_{\\mathrm{assay}} A_i
                     + \\beta_{\\mathrm{cond}} C_i
                     + \\beta_{\\mathrm{TE}} (A_i C_i) + \\log s_i

using:
- Median-of-ratios (DESeq2-style) library size-factor normalization.
- Method-of-moments + Cox-Reid adjusted profile-likelihood dispersion
  estimation with Empirical Bayes shrinkage toward the gene-mean trend.
- Damped IRLS (Fisher scoring) with exact Wald z-test and likelihood-ratio test.
- Benjamini-Hochberg FDR and Storey ``pi_0`` q-values.
- Normal-prior MAP shrinkage of ``log2FC_TE`` and 5-class regulatory quadrant
  classification (``mRNA_only``, ``TE_only``, ``homodirectional``, ``buffered``,
  ``unchanged``).
- Codon-level stall/pause z-score calling and Schuller et al. (2017) 5'-to-3'
  ribosome polarity scores.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy import optimize, special, stats

from polysoma.genetics import TranscriptRecord
from polysoma.io_formats import RiboDataset
from polysoma.orf_discovery import benjamini_hochberg
from polysoma.periodicity import CoverageTrack


@dataclass(frozen=True)
class GeneTERecord:
    """Differential mRNA, Ribo-seq, and translation efficiency result for one gene."""

    transcript_id: str
    gene_symbol: str
    base_mean: float
    log2fc_rna: float
    log2fc_ribo: float
    log2fc_te: float
    log2fc_te_shrunk: float
    se_te: float
    wald_z: float
    wald_pvalue: float
    lrt_pvalue: float
    qvalue_te: float
    storey_qvalue: float
    dispersion_shrunk: float
    quadrant: str


@dataclass(frozen=True)
class PauseSite:
    """Detected codon-level ribosome pausing / stalling peak."""

    transcript_id: str
    gene_symbol: str
    codon_index: int
    codon: str
    control_count: float
    stress_count: float
    local_bg: float
    pause_z: float
    log2_shift: float
    pvalue: float
    qvalue: float
    is_significant: bool


@dataclass(frozen=True)
class TEResult:
    """Full transcriptome differential TE, quadrant counts, and polarity output."""

    genes: List[GeneTERecord]
    quadrant_counts: Dict[str, int]
    pi0_estimate: float
    size_factors_rna: np.ndarray
    size_factors_ribo: np.ndarray
    polarity_control: Dict[str, float]
    polarity_stress: Dict[str, float]
    pause_sites: List[PauseSite]


def estimate_size_factors(count_matrix: np.ndarray) -> np.ndarray:
    """Estimate DESeq2 median-of-ratios size factors for ``(n_genes, n_samples)``."""
    mat = np.asarray(count_matrix, dtype=float)
    valid = np.all(mat > 0.0, axis=1)
    if np.count_nonzero(valid) == 0:
        totals = np.maximum(1.0, mat.sum(axis=0))
        return totals / float(np.exp(np.mean(np.log(totals))))
    sub = mat[valid]
    log_gmean = np.mean(np.log(sub), axis=1, keepdims=True)
    ratios = sub / np.exp(log_gmean)
    sf = np.median(ratios, axis=0)
    sf = np.where(sf > 1e-9, sf, 1.0)
    return sf / float(np.exp(np.mean(np.log(sf))))


def _nb_loglik(y: np.ndarray, mu: np.ndarray, alpha: float) -> float:
    """Negative Binomial log-likelihood (dispersion ``alpha = 1 / r``)."""
    mu = np.clip(mu, 1e-9, 1e12)
    if alpha <= 1e-8:
        return float(np.sum(y * np.log(mu) - mu - special.gammaln(y + 1.0)))
    r = 1.0 / alpha
    return float(
        np.sum(
            special.gammaln(y + r)
            - special.gammaln(r)
            - special.gammaln(y + 1.0)
            + r * np.log(r / (r + mu))
            + y * np.log(mu / (r + mu))
        )
    )


def _fit_nb_glm_irls(
    y: np.ndarray,
    X: np.ndarray,
    log_offset: np.ndarray,
    alpha: float,
    max_iter: int = 40,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Fit a log-link NB GLM via damped Fisher scoring (IRLS)."""
    p = X.shape[1]
    eta_init = np.log(np.maximum(0.5, y)) - log_offset
    beta, *_ = np.linalg.lstsq(X, eta_init, rcond=None)
    cov = np.eye(p, dtype=float)
    for _ in range(max_iter):
        eta = np.clip(X @ beta + log_offset, -12.0, 20.0)
        mu = np.exp(eta)
        w = mu / (1.0 + alpha * mu)
        w = np.clip(w, 1e-9, 1e12)
        z = (eta - log_offset) + (y - mu) / mu
        xtw = X.T * w[None, :]
        info = xtw @ X + 1e-8 * np.eye(p)
        rhs = xtw @ z
        try:
            beta_new = np.linalg.solve(info, rhs)
            cov = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            break
        diff = float(np.max(np.abs(beta_new - beta)))
        # Damping for stability on sparse genes.
        if diff > 3.0:
            beta = beta + 0.5 * (beta_new - beta)
        else:
            beta = beta_new
        if diff < tol:
            break
    eta = np.clip(X @ beta + log_offset, -12.0, 20.0)
    mu = np.exp(eta)
    ll = _nb_loglik(y, mu, alpha)
    return beta, cov, ll


def _estimate_cox_reid_dispersion(
    y: np.ndarray,
    X: np.ndarray,
    log_offset: np.ndarray,
) -> float:
    """Estimate gene dispersion ``alpha`` via Cox-Reid adjusted profile likelihood."""
    # Initial method-of-moments estimate from group residuals.
    beta0, _, _ = _fit_nb_glm_irls(y, X, log_offset, alpha=0.05, max_iter=15)
    mu0 = np.exp(np.clip(X @ beta0 + log_offset, -12.0, 20.0))
    dof = max(1.0, len(y) - X.shape[1])
    mom = float(np.sum(((y - mu0) ** 2 - mu0) / np.maximum(1.0, mu0 ** 2)) / dof)
    mom = max(1e-4, min(2.0, mom))

    def neg_apl(log_alpha: float) -> float:
        a = float(math.exp(log_alpha))
        _, _, ll = _fit_nb_glm_irls(y, X, log_offset, alpha=a, max_iter=12)
        w = mu0 / (1.0 + a * mu0)
        info = (X.T * w[None, :]) @ X + 1e-8 * np.eye(X.shape[1])
        sign, logdet = np.linalg.slogdet(info)
        cr_pen = 0.5 * float(logdet) if sign > 0 else 0.0
        return -(ll - cr_pen)

    res = optimize.minimize_scalar(
        neg_apl,
        bounds=(math.log(1e-4), math.log(2.5)),
        method="bounded",
        options={"xatol": 1e-2, "maxiter": 25},
    )
    if res.success:
        return float(math.exp(res.x))
    return mom


def estimate_storey_pi0(pvalues: Sequence[float], lam: float = 0.5) -> Tuple[float, np.ndarray]:
    """Estimate Storey & Tibshirani (2003) ``pi_0`` and corresponding q-values."""
    p = np.clip(np.asarray(pvalues, dtype=float), 0.0, 1.0)
    m = len(p)
    if m == 0:
        return 1.0, np.zeros(0, dtype=float)
    pi0 = float(np.sum(p > lam) / max(1e-9, m * (1.0 - lam)))
    pi0 = max(0.05, min(1.0, pi0))
    bh = benjamini_hochberg(p)
    q = np.clip(pi0 * bh, 0.0, 1.0)
    return pi0, q


def _classify_quadrant(
    lfc_rna: float,
    lfc_te: float,
    q_te: float,
    q_rna: float,
    lfc_cut: float = 0.58,
    fdr_cut: float = 0.05,
) -> str:
    """Assign gene into one of 5 translational/transcriptional regulatory classes."""
    te_sig = q_te <= fdr_cut and abs(lfc_te) >= lfc_cut
    rna_sig = q_rna <= fdr_cut and abs(lfc_rna) >= lfc_cut
    if te_sig and rna_sig:
        return "homodirectional" if (lfc_rna * lfc_te > 0.0) else "buffered"
    if te_sig and not rna_sig:
        return "TE_only"
    if rna_sig and not te_sig:
        return "mRNA_only"
    return "unchanged"


def compute_polarity_score(psite_cov: np.ndarray, cds_start: int, cds_end: int) -> float:
    """Compute Schuller et al. (2017) 5'-to-3' ribosome polarity score in ``[-1, 1]``.

    Negative values indicate 5' accumulation (early elongation stall/initiation
    jam); positive values indicate 3' accumulation (late elongation/termination
    defect).
    """
    seg = psite_cov[cds_start:cds_end]
    length = len(seg)
    if length < 6:
        return 0.0
    total = float(seg.sum())
    if total <= 0.0:
        return 0.0
    center = 0.5 * (length - 1)
    # Normalized coordinate w in [-1, +1] across CDS body.
    w = (np.arange(length, dtype=float) - center) / max(1.0, center)
    return float(np.sum(seg * w) / total)


def call_pause_sites(
    transcripts: Sequence[TranscriptRecord],
    tracks: Mapping[str, CoverageTrack],
    z_threshold: float = 3.5,
    min_count: float = 6.0,
    window_codons: int = 9,
) -> List[PauseSite]:
    """Call codon-level ribosome stalling/pause sites against local background."""
    raw_sites: List[PauseSite] = []
    for tx in transcripts:
        if not tx.has_cds:
            continue
        tr = tracks.get(tx.transcript_id)
        if tr is None:
            continue
        n_codons = (tx.cds_end - tx.cds_start) // 3
        if n_codons < 10:
            continue
        ctrl_arr = tr.psite_by_condition.get("control", np.zeros_like(tr.psite_total))
        strs_arr = tr.psite_by_condition.get("stress", np.zeros_like(tr.psite_total))
        ctrl_c = ctrl_arr[tx.cds_start:tx.cds_start + 3 * n_codons].reshape(n_codons, 3).sum(axis=1)
        strs_c = strs_arr[tx.cds_start:tx.cds_start + 3 * n_codons].reshape(n_codons, 3).sum(axis=1)
        tot_c = ctrl_c + strs_c
        codons = tx.cds_codons

        half = window_codons // 2
        for i in range(2, n_codons - 2):
            val = float(tot_c[i])
            if val < min_count:
                continue
            lo = max(1, i - half)
            hi = min(n_codons - 1, i + half + 1)
            neighbors = np.concatenate([tot_c[lo:i], tot_c[i + 1:hi]])
            # Robust median-anchored local background prevents stall masking itself.
            bg = max(0.5, float(np.median(neighbors)))
            # Poisson variance-stabilized pause z-score.
            z = float((val - bg) / math.sqrt(bg + 0.25))
            p_val = float(stats.norm.sf(z))
            lfc_shift = float(math.log2((strs_c[i] + 1.0) / (ctrl_c[i] + 1.0)))
            raw_sites.append(
                PauseSite(
                    transcript_id=tx.transcript_id,
                    gene_symbol=tx.gene_symbol,
                    codon_index=i,
                    codon=codons[i] if i < len(codons) else "NNN",
                    control_count=float(ctrl_c[i]),
                    stress_count=float(strs_c[i]),
                    local_bg=bg,
                    pause_z=z,
                    log2_shift=lfc_shift,
                    pvalue=p_val,
                    qvalue=1.0,
                    is_significant=False,
                )
            )

    qvals = benjamini_hochberg([s.pvalue for s in raw_sites])
    sites: List[PauseSite] = []
    for s, qv in zip(raw_sites, qvals):
        sig = bool(qv <= 0.05 and s.pause_z >= z_threshold)
        sites.append(
            PauseSite(
                transcript_id=s.transcript_id,
                gene_symbol=s.gene_symbol,
                codon_index=s.codon_index,
                codon=s.codon,
                control_count=s.control_count,
                stress_count=s.stress_count,
                local_bg=s.local_bg,
                pause_z=s.pause_z,
                log2_shift=s.log2_shift,
                pvalue=s.pvalue,
                qvalue=float(qv),
                is_significant=sig,
            )
        )
    sites.sort(key=lambda s: (not s.is_significant, -s.pause_z))
    return sites


def call_differential_te(
    dataset: RiboDataset,
    tracks: Mapping[str, CoverageTrack],
    fdr_threshold: float = 0.05,
    lfc_threshold: float = 0.58,
) -> TEResult:
    """Run paired RNA-seq + Ribo-seq NB-GLM differential TE analysis."""
    txs = [tx for tx in dataset.transcripts if tx.has_cds]
    samples = dataset.samples
    n_s = len(samples)
    rna_mat = np.vstack([dataset.rna_counts[tx.transcript_id] for tx in txs]).astype(float)
    ribo_mat = np.vstack([dataset.ribo_counts[tx.transcript_id] for tx in txs]).astype(float)

    sf_rna = estimate_size_factors(rna_mat)
    sf_ribo = estimate_size_factors(ribo_mat)
    log_off = np.log(np.concatenate([sf_rna, sf_ribo]))

    cond_vec = np.array([1.0 if dataset.conditions[s] == "stress" else 0.0 for s in samples])
    assay_full = np.concatenate([np.zeros(n_s), np.ones(n_s)])
    cond_full = np.concatenate([cond_vec, cond_vec])
    inter_full = assay_full * cond_full
    X_full = np.column_stack([np.ones(2 * n_s), assay_full, cond_full, inter_full])
    X_null = X_full[:, :3]

    # Step 1: raw Cox-Reid dispersions and mean trend Empirical Bayes shrinkage.
    raw_disps = np.empty(len(txs), dtype=float)
    base_means = np.empty(len(txs), dtype=float)
    for g in range(len(txs)):
        y = np.concatenate([rna_mat[g], ribo_mat[g]])
        base_means[g] = float(np.mean(y / np.exp(log_off)))
        raw_disps[g] = _estimate_cox_reid_dispersion(y, X_full, log_off)

    # Smooth parametric trend alpha_trend(mu) = a0 + a1 / mu via robust median fit.
    inv_mu = 1.0 / np.maximum(1.0, base_means)
    slope, intercept = np.polyfit(inv_mu, raw_disps, deg=1)
    trend = np.clip(intercept + slope * inv_mu, 0.005, 0.6)
    prior_df = 8.0
    dof_res = max(1.0, float(2 * n_s - 4))
    shrunk_disps = (dof_res * raw_disps + prior_df * trend) / (dof_res + prior_df)

    # Step 2: Fit full & reduced NB-GLMs per gene.
    rows_raw: List[Dict[str, object]] = []
    p_te_list: List[float] = []
    p_rna_list: List[float] = []
    ln2 = math.log(2.0)

    for g, tx in enumerate(txs):
        y = np.concatenate([rna_mat[g], ribo_mat[g]])
        alpha = float(shrunk_disps[g])
        beta_f, cov_f, ll_f = _fit_nb_glm_irls(y, X_full, log_off, alpha=alpha)
        _, _, ll_0 = _fit_nb_glm_irls(y, X_null, log_off, alpha=alpha)
        lfc_rna = float(beta_f[2] / ln2)
        lfc_te = float(beta_f[3] / ln2)
        lfc_ribo = lfc_rna + lfc_te
        se_rna = float(math.sqrt(max(1e-9, cov_f[2, 2])) / ln2)
        se_te = float(math.sqrt(max(1e-9, cov_f[3, 3])) / ln2)
        z_te = lfc_te / max(1e-6, se_te)
        z_rna = lfc_rna / max(1e-6, se_rna)
        p_wald_te = float(2.0 * stats.norm.sf(abs(z_te)))
        p_wald_rna = float(2.0 * stats.norm.sf(abs(z_rna)))
        lrt_stat = max(0.0, 2.0 * (ll_f - ll_0))
        p_lrt = float(stats.chi2.sf(lrt_stat, df=1))
        # Empirical Bayes normal-prior MAP shrinkage of log2FC_TE.
        prior_var = 1.4 ** 2
        shrink_w = prior_var / (prior_var + se_te ** 2)
        lfc_te_shrunk = lfc_te * shrink_w

        p_te_list.append(p_wald_te)
        p_rna_list.append(p_wald_rna)
        rows_raw.append(
            {
                "tx": tx,
                "base_mean": float(base_means[g]),
                "lfc_rna": lfc_rna,
                "lfc_ribo": lfc_ribo,
                "lfc_te": lfc_te,
                "lfc_te_shrunk": float(lfc_te_shrunk),
                "se_te": se_te,
                "z_te": z_te,
                "p_wald_te": p_wald_te,
                "p_lrt": p_lrt,
                "disp": alpha,
            }
        )

    q_te = benjamini_hochberg(p_te_list)
    q_rna = benjamini_hochberg(p_rna_list)
    pi0, q_storey = estimate_storey_pi0(p_te_list)

    quad_counts = {
        "homodirectional": 0,
        "buffered": 0,
        "TE_only": 0,
        "mRNA_only": 0,
        "unchanged": 0,
    }
    records: List[GeneTERecord] = []
    for i, r in enumerate(rows_raw):
        tx_obj = r["tx"]
        assert isinstance(tx_obj, TranscriptRecord)
        quad = _classify_quadrant(
            float(r["lfc_rna"]),  # type: ignore[arg-type]
            float(r["lfc_te"]),  # type: ignore[arg-type]
            float(q_te[i]),
            float(q_rna[i]),
            lfc_cut=lfc_threshold,
            fdr_cut=fdr_threshold,
        )
        quad_counts[quad] += 1
        records.append(
            GeneTERecord(
                transcript_id=tx_obj.transcript_id,
                gene_symbol=tx_obj.gene_symbol,
                base_mean=float(r["base_mean"]),  # type: ignore[arg-type]
                log2fc_rna=float(r["lfc_rna"]),  # type: ignore[arg-type]
                log2fc_ribo=float(r["lfc_ribo"]),  # type: ignore[arg-type]
                log2fc_te=float(r["lfc_te"]),  # type: ignore[arg-type]
                log2fc_te_shrunk=float(r["lfc_te_shrunk"]),  # type: ignore[arg-type]
                se_te=float(r["se_te"]),  # type: ignore[arg-type]
                wald_z=float(r["z_te"]),  # type: ignore[arg-type]
                wald_pvalue=float(r["p_wald_te"]),  # type: ignore[arg-type]
                lrt_pvalue=float(r["p_lrt"]),  # type: ignore[arg-type]
                qvalue_te=float(q_te[i]),
                storey_qvalue=float(q_storey[i]),
                dispersion_shrunk=float(r["disp"]),  # type: ignore[arg-type]
                quadrant=quad,
            )
        )
    records.sort(key=lambda rec: (rec.qvalue_te, -abs(rec.log2fc_te)))

    pol_ctrl: Dict[str, float] = {}
    pol_strs: Dict[str, float] = {}
    for tx in txs:
        tr = tracks.get(tx.transcript_id)
        if tr is None:
            continue
        pol_ctrl[tx.transcript_id] = compute_polarity_score(
            tr.psite_by_condition.get("control", np.zeros_like(tr.psite_total)),
            tx.cds_start,
            tx.cds_end,
        )
        pol_strs[tx.transcript_id] = compute_polarity_score(
            tr.psite_by_condition.get("stress", np.zeros_like(tr.psite_total)),
            tx.cds_start,
            tx.cds_end,
        )

    pauses = call_pause_sites(txs, tracks)

    return TEResult(
        genes=records,
        quadrant_counts=quad_counts,
        pi0_estimate=pi0,
        size_factors_rna=sf_rna,
        size_factors_ribo=sf_ribo,
        polarity_control=pol_ctrl,
        polarity_stress=pol_strs,
        pause_sites=pauses,
    )
