"""Inhomogeneous Ribosome Flow Model (RFM) and extended-object TASEP physics.

Implements:
1. Exact **spectral solution of the inhomogeneous Ribosome Flow Model (RFM)**
   via the symmetric tridiagonal Jacobi matrix theorem (Margaliot & Tuller,
   2012), yielding steady-state translation current ``J = sigma_max^{-2}``,
   site occupancies ``x_i``, and exact Hellmann-Feynman flux sensitivities
   ``dJ / d(lambda_k)``.
2. Damped Newton-Raphson solver with exact analytical tridiagonal Jacobian and
   adaptive stiff ODE transient integration (``scipy.integrate.solve_ivp``).
3. Extended-object ``l``-TASEP (``l = 10`` codon footprint) mean-field solver
   following Shaw, MacDonald & Zia (2003), including local steric exclusion
   ratios, bottleneck detection, and ``LD``/``HD``/``MC``/``JAMMED`` phase
   classification.
4. Two-dimensional ``(alpha, beta)`` phase diagram generator for homogeneous
   and inhomogeneous lattices.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy import integrate, linalg


@dataclass(frozen=True)
class RFMResult:
    """Steady-state solution and analytical sensitivity of an RFM chain."""

    n_sites: int
    rates: np.ndarray
    densities: np.ndarray
    flux: float
    flux_sensitivity: np.ndarray
    normalized_elasticity: np.ndarray
    max_continuity_residual: float
    perron_eigenvalue: float
    bottleneck_index: int
    phase: str
    mean_density: float
    transit_time: float


@dataclass(frozen=True)
class RFMODETrajectory:
    """Time-resolved transient RFM trajectory from an initial density profile."""

    times: np.ndarray
    densities: np.ndarray
    flux_in: np.ndarray
    flux_out: np.ndarray
    total_occupancy: np.ndarray
    steady_state: RFMResult


@dataclass(frozen=True)
class SMZResult:
    """Mean-field steady-state solution for extended-object ``l``-TASEP."""

    n_sites: int
    footprint: int
    alpha: float
    beta: float
    elongation_rates: np.ndarray
    densities: np.ndarray
    coverage: np.ndarray
    flux: float
    mean_density: float
    max_continuity_residual: float
    phase: str
    iterations: int
    converged: bool
    jammed_sites: List[int]


@dataclass(frozen=True)
class PhaseDiagram:
    """2D ``(alpha, beta)`` phase diagram over initiation and termination rates."""

    alpha_grid: np.ndarray
    beta_grid: np.ndarray
    flux_grid: np.ndarray
    density_grid: np.ndarray
    phase_grid: np.ndarray
    footprint: int


def build_rfm_rates(
    alpha: float,
    elongation_rates: Sequence[float] | np.ndarray,
    beta: float,
) -> np.ndarray:
    """Assemble full RFM transition-rate vector ``[lambda_0, ..., lambda_n]``.

    Note that an ``n``-site RFM has ``n + 1`` rates: initiation ``lambda_0``,
    ``n - 1`` internal hops ``lambda_1 .. lambda_{n-1}``, and termination
    ``lambda_n = beta``. If ``len(elongation_rates) == n`` (one rate per codon),
    the ``n - 1`` internal hop rates use the site rates ``elongation_rates[:-1]``
    combined with ``beta`` at the stop codon, so ``n = len(elongation_rates)``.
    """
    e_rates = np.asarray(elongation_rates, dtype=float)
    if e_rates.ndim != 1 or len(e_rates) < 2:
        raise ValueError("elongation_rates must be a 1D sequence with length >= 2.")
    if alpha <= 0.0 or beta <= 0.0 or np.any(e_rates <= 0.0):
        raise ValueError("All initiation, elongation, and termination rates must be > 0.")
    rates = np.empty(len(e_rates) + 1, dtype=float)
    rates[0] = float(alpha)
    rates[1:-1] = e_rates[:-1]
    rates[-1] = float(beta)
    return rates


def _classify_phase_rfm(alpha: float, beta: float, rates: np.ndarray, densities: np.ndarray) -> str:
    """Classify the macroscopic regime of an RFM chain."""
    min_internal = float(np.min(rates[1:-1])) if len(rates) > 2 else float(rates[-1])
    mean_d = float(np.mean(densities))
    if np.max(densities) > 0.72 and np.min(densities) < 0.35:
        return "JAMMED"
    if alpha >= 0.95 * min_internal and beta >= 0.95 * min_internal:
        return "MC"
    if mean_d < 0.42:
        return "LD"
    if mean_d > 0.58:
        return "HD"
    return "MC"


def solve_rfm_spectral(rates: Sequence[float] | np.ndarray) -> RFMResult:
    """Solve an inhomogeneous ``n``-site RFM exactly via its Jacobi matrix.

    Given ``rates = [lambda_0, lambda_1, ..., lambda_n] > 0`` (length ``n + 1``),
    constructs the symmetric tridiagonal matrix ``A`` of shape ``(n+2, n+2)``
    with zero diagonal and off-diagonals ``lambda_k^{-1/2}``. By the
    Perron-Frobenius / Zarai-Margaliot-Tuller spectral theorem:

    - Steady-state current: ``J = sigma_max^{-2}``
    - Steady-state density: ``e_i = v_{i+1} / (sigma_max * sqrt(lambda_i) * v_i)``
    - Exact sensitivity: ``dJ / d(lambda_k) = 2 * v_k * v_{k+1} / (sigma^3 * lambda_k^{3/2})``

    Parameters
    ----------
    rates : array-like of float
        Strictly positive vector of length ``n + 1``.

    Returns
    -------
    RFMResult
        Exact steady state, continuity residual, and Hellmann-Feynman sensitivities.
    """
    lam = np.asarray(rates, dtype=float)
    if lam.ndim != 1 or len(lam) < 2:
        raise ValueError("rates must be 1D with length >= 2 (at least 1 site).")
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0.0):
        raise ValueError("All RFM transition rates must be finite and strictly positive.")

    n = len(lam) - 1
    off_diag = 1.0 / np.sqrt(lam)
    diag = np.zeros(n + 2, dtype=float)

    # eigh_tridiagonal is O(n^2) and returns strictly sorted real eigenvalues.
    # select='i', select_range=(n+1, n+1) extracts ONLY the Perron eigenpair in O(n)!
    evals, evecs = linalg.eigh_tridiagonal(
        diag,
        off_diag,
        select="i",
        select_range=(n + 1, n + 1),
    )
    sigma = float(evals[0])
    v = evecs[:, 0].astype(float)
    # Enforce strictly positive Perron eigenvector orientation.
    if v[0] < 0.0:
        v = -v
    v = np.maximum(v, 1e-300)
    v /= np.linalg.norm(v)

    flux = 1.0 / (sigma * sigma)
    densities = np.empty(n, dtype=float)
    for i in range(n):
        # Index shift: site i (0-based) maps to v[i+1], v[i+2] and rate lam[i+1].
        densities[i] = float(v[i + 2] / (sigma * math.sqrt(lam[i + 1]) * v[i + 1]))
    densities = np.clip(densities, 1e-15, 1.0 - 1e-15)

    # Exact continuity check: lambda_k * e_k * (1 - e_{k+1}) == flux.
    local_flux = np.empty(n + 1, dtype=float)
    local_flux[0] = lam[0] * (1.0 - densities[0])
    for i in range(1, n):
        local_flux[i] = lam[i] * densities[i - 1] * (1.0 - densities[i])
    local_flux[n] = lam[n] * densities[n - 1]
    max_res = float(np.max(np.abs(local_flux - flux)) / max(1e-15, flux))

    # Exact Hellmann-Feynman flux gradient dJ / d(lambda_k).
    sens = (2.0 * v[:-1] * v[1:]) / ((sigma ** 3) * (lam ** 1.5))
    # Logarithmic elasticity d(ln J) / d(ln lambda_k); sums to exactly 1.0.
    elast = (lam * sens) / max(1e-30, flux)

    bottleneck = int(np.argmax(elast))
    phase = _classify_phase_rfm(float(lam[0]), float(lam[-1]), lam, densities)
    mean_d = float(np.mean(densities))
    transit = float(np.sum(densities) / max(1e-15, flux))

    return RFMResult(
        n_sites=n,
        rates=lam.copy(),
        densities=densities,
        flux=float(flux),
        flux_sensitivity=sens,
        normalized_elasticity=elast,
        max_continuity_residual=max_res,
        perron_eigenvalue=sigma,
        bottleneck_index=bottleneck,
        phase=phase,
        mean_density=mean_d,
        transit_time=transit,
    )


def rfm_rhs(x: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Evaluate the RFM ODE right-hand side ``dx/dt``."""
    n = len(x)
    f_in = np.empty(n, dtype=float)
    f_out = np.empty(n, dtype=float)
    f_in[0] = rates[0] * (1.0 - x[0])
    if n > 1:
        f_in[1:] = rates[1:-1] * x[:-1] * (1.0 - x[1:])
        f_out[:-1] = f_in[1:]
    f_out[-1] = rates[-1] * x[-1]
    return f_in - f_out


def rfm_jacobian(x: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Evaluate the exact analytical tridiagonal Jacobian ``df / dx``."""
    n = len(x)
    jac = np.zeros((n, n), dtype=float)
    for i in range(n):
        left = rates[0] if i == 0 else rates[i] * x[i - 1]
        right = rates[n] if i == n - 1 else rates[i + 1] * (1.0 - x[i + 1])
        jac[i, i] = -(left + right)
        if i > 0:
            jac[i, i - 1] = rates[i] * (1.0 - x[i])
        if i < n - 1:
            jac[i, i + 1] = rates[i + 1] * x[i]
    return jac


def solve_rfm_newton(
    rates: Sequence[float] | np.ndarray,
    x0: Optional[np.ndarray] = None,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> Tuple[np.ndarray, float, int]:
    """Solve RFM steady state via damped Newton-Raphson with exact Jacobian.

    Useful as an independent numerical verification against the spectral theorem.
    """
    lam = np.asarray(rates, dtype=float)
    n = len(lam) - 1
    x = np.full(n, 0.5, dtype=float) if x0 is None else np.clip(x0.copy(), 1e-6, 1.0 - 1e-6)
    res_norm = float(np.linalg.norm(rfm_rhs(x, lam), ord=np.inf))
    it = 0
    for it in range(1, max_iter + 1):
        f = rfm_rhs(x, lam)
        res_norm = float(np.linalg.norm(f, ord=np.inf))
        if res_norm < tol:
            break
        jac = rfm_jacobian(x, lam)
        step = linalg.solve(jac, -f)
        # Backtracking line search enforcing x in (0, 1)^n and residual decrease.
        alpha_ls = 1.0
        while alpha_ls > 1e-6:
            cand = x + alpha_ls * step
            if np.all((cand > 1e-12) & (cand < 1.0 - 1e-12)):
                if float(np.linalg.norm(rfm_rhs(cand, lam), ord=np.inf)) < res_norm:
                    x = cand
                    break
            alpha_ls *= 0.5
        else:
            x = np.clip(x + 0.1 * step, 1e-10, 1.0 - 1e-10)
    res_norm = float(np.linalg.norm(rfm_rhs(x, lam), ord=np.inf))
    return x, res_norm, it


def solve_rfm_ode(
    rates: Sequence[float] | np.ndarray,
    t_span: Tuple[float, float] = (0.0, 120.0),
    n_points: int = 121,
    x0: Optional[np.ndarray] = None,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> RFMODETrajectory:
    """Integrate the transient RFM ODE system using Radau with exact Jacobian."""
    lam = np.asarray(rates, dtype=float)
    n = len(lam) - 1
    if x0 is None:
        init = np.zeros(n, dtype=float)
    else:
        init = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)
    t_eval = np.linspace(t_span[0], t_span[1], n_points)

    sol = integrate.solve_ivp(
        fun=lambda _t, y: rfm_rhs(y, lam),
        t_span=t_span,
        y0=init,
        method="Radau",
        t_eval=t_eval,
        jac=lambda _t, y: rfm_jacobian(y, lam),
        rtol=rtol,
        atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"RFM ODE integration failed: {sol.message}")

    dens = np.clip(sol.y.T, 0.0, 1.0)
    flux_in = lam[0] * (1.0 - dens[:, 0])
    flux_out = lam[-1] * dens[:, -1]
    total_occ = dens.sum(axis=1)
    ss = solve_rfm_spectral(lam)
    return RFMODETrajectory(
        times=sol.t,
        densities=dens,
        flux_in=flux_in,
        flux_out=flux_out,
        total_occupancy=total_occ,
        steady_state=ss,
    )


def homogeneous_ltasep_mc_flux(footprint: int, hop_rate: float = 1.0) -> float:
    """Exact MacDonald-Gibbs-Pipkin (1968) maximal current for ``l``-TASEP.

    .. math::

        J_{\\max}(\\ell) = \\frac{k}{(1 + \\sqrt{\\ell})^2}
    """
    return float(hop_rate / ((1.0 + math.sqrt(float(footprint))) ** 2))


def solve_smz_tasep(
    alpha: float,
    elongation_rates: Sequence[float] | np.ndarray,
    beta: float,
    footprint: int = 10,
    tol: float = 1e-6,
    max_iter: int = 6000,
    relax: float = 0.35,
) -> SMZResult:
    """Solve extended-object ``l``-TASEP via Shaw-MacDonald-Zia (2003) mean-field.

    Each ribosome occupies ``l`` consecutive codons starting at its A/P-site
    ``i`` (so ``rho_i`` is the density of ribosome left-edges/heads at site ``i``,
    and ``c_i = sum_{j=0}^{l-1} rho_{i-j}`` is the nucleotide/codon coverage).

    The conditional hole probability ahead of a ribosome at site ``i`` stepping
    to ``i + 1`` is:

    .. math::

        \\phi_i = \\frac{1 - \\sum_{j=0}^{\\ell-1} \\rho_{i+1+j}}
                      {1 - \\sum_{j=0}^{\\ell-2} \\rho_{i+1+j}}

    Integrated to steady state via pseudo-time relaxation of the exact
    mean-field balance equations.
    """
    rates = np.asarray(elongation_rates, dtype=float)
    n = len(rates)
    ell = int(footprint)
    if ell < 1 or n < ell + 2:
        raise ValueError(f"Require footprint >= 1 and n >= footprint + 2 (got n={n}, l={ell}).")
    if alpha <= 0.0 or beta <= 0.0 or np.any(rates <= 0.0):
        raise ValueError("All rates must be strictly positive.")

    # Smooth initial guess bounded well below packing limit 1/ell.
    rho = np.full(n, 0.25 / ell, dtype=float)
    eps = 1e-12
    converged = False
    it = 0
    local_flux = np.zeros(n + 1, dtype=float)
    max_res = 1.0

    # Adaptive CFL-safe pseudo-time step.
    max_rate = float(max(alpha, beta, float(np.max(rates))))
    dt = relax / max_rate

    for it in range(1, max_iter + 1):
        # Compute forward prefix sums to evaluate window sums in O(n).
        csum = np.empty(n + 1, dtype=float)
        csum[0] = 0.0
        np.cumsum(rho, out=csum[1:])

        # Initiation at site 0 blocked if any ribosome head is in [0, ell - 1].
        occ_start = csum[min(ell, n)]
        local_flux[0] = alpha * max(0.0, 1.0 - occ_start)

        for i in range(n - 1):
            # Ribosome head at i advances to i+1 if site i+ell is empty given
            # sites i+1 .. i+ell-1 are already empty (since head sits at i).
            j_end = min(n, i + ell + 1)
            j_mid = min(n, i + ell)
            occ_full = csum[j_end] - csum[i + 1]
            occ_prev = csum[j_mid] - csum[i + 1]
            denom = max(eps, 1.0 - occ_prev)
            if j_end > j_mid:
                phi = max(0.0, min(1.0, (1.0 - occ_full) / denom))
            else:
                # Near 3' boundary overhang exits past stop codon freely.
                phi = 1.0
            local_flux[i + 1] = rates[i] * rho[i] * phi

        local_flux[n] = beta * rho[n - 1]
        drho = local_flux[:-1] - local_flux[1:]
        step_norm = float(np.max(np.abs(drho)))
        flux_scale = max(1e-12, float(np.mean(local_flux)))
        max_res = step_norm / flux_scale

        rho = np.clip(rho + dt * drho, 0.0, 0.999999)
        if max_res < tol and it > 25:
            converged = True
            break

    # Compute exact codon coverage (number of ribosomes covering codon j).
    coverage = np.zeros(n, dtype=float)
    for j in range(n):
        lo = max(0, j - ell + 1)
        coverage[j] = float(np.sum(rho[lo:j + 1]))
    coverage = np.clip(coverage, 0.0, 1.0)

    flux = float(local_flux[-1])
    mean_d = float(np.mean(rho))
    k_ref = float(np.median(rates))
    alpha_eff = alpha / k_ref
    beta_eff = beta / k_ref
    crit = 1.0 / (1.0 + math.sqrt(float(ell)))
    rho_c = 1.0 / (float(ell) + math.sqrt(float(ell)))

    # Identify jammed codon clusters (head density elevated > 2.2x median).
    med_rho = max(1e-6, float(np.median(rho)))
    jammed = [int(i) for i, val in enumerate(rho) if val > 2.2 * med_rho and coverage[i] > 0.35]

    rate_cv = float(np.std(rates) / max(1e-9, float(np.mean(rates))))
    if rate_cv > 0.12 and np.max(coverage) > 0.72 and np.min(coverage) < 0.35:
        phase = "JAMMED"
    elif alpha_eff >= crit and beta_eff >= crit:
        phase = "MC"
    elif alpha_eff < beta_eff:
        phase = "LD"
    elif beta_eff < alpha_eff:
        phase = "HD"
    else:
        phase = "LD" if mean_d < rho_c else "HD"

    return SMZResult(
        n_sites=n,
        footprint=ell,
        alpha=float(alpha),
        beta=float(beta),
        elongation_rates=rates.copy(),
        densities=rho,
        coverage=coverage,
        flux=flux,
        mean_density=mean_d,
        max_continuity_residual=max_res,
        phase=phase,
        iterations=it,
        converged=converged,
        jammed_sites=jammed,
    )


def compute_tasep_phase_diagram(
    n_sites: int = 40,
    footprint: int = 1,
    grid_size: int = 13,
    alpha_range: Tuple[float, float] = (0.05, 1.25),
    beta_range: Tuple[float, float] = (0.05, 1.25),
    hop_rate: float = 1.0,
) -> PhaseDiagram:
    """Compute a 2D ``(alpha, beta)`` phase diagram of flux, density, and regime."""
    alphas = np.linspace(alpha_range[0], alpha_range[1], grid_size)
    betas = np.linspace(beta_range[0], beta_range[1], grid_size)
    flux_g = np.zeros((grid_size, grid_size), dtype=float)
    dens_g = np.zeros((grid_size, grid_size), dtype=float)
    phase_g = np.empty((grid_size, grid_size), dtype="U6")
    elong = np.full(n_sites, hop_rate, dtype=float)

    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            if footprint == 1:
                rates = np.full(n_sites + 1, hop_rate, dtype=float)
                rates[0] = float(a)
                rates[-1] = float(b)
                res = solve_rfm_spectral(rates)
                flux_g[i, j] = res.flux
                dens_g[i, j] = res.mean_density
                a_n = a / hop_rate
                b_n = b / hop_rate
                if a_n >= 0.5 and b_n >= 0.5:
                    phase_g[i, j] = "MC"
                elif a_n < b_n:
                    phase_g[i, j] = "LD"
                else:
                    phase_g[i, j] = "HD"
            else:
                smz = solve_smz_tasep(
                    float(a), elong, float(b), footprint=footprint, max_iter=1500, tol=1e-5
                )
                flux_g[i, j] = smz.flux
                dens_g[i, j] = smz.mean_density
                phase_g[i, j] = smz.phase

    return PhaseDiagram(
        alpha_grid=alphas,
        beta_grid=betas,
        flux_grid=flux_g,
        density_grid=dens_g,
        phase_grid=phase_g,
        footprint=footprint,
    )
