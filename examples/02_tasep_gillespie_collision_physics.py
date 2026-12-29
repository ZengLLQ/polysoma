"""Example 2: Exact RFM spectral theorem, SMZ l-TASEP, and Gillespie collisions."""

from __future__ import annotations

import numpy as np

from polysoma import (
    codon_elongation_rates,
    compute_tasep_phase_diagram,
    generate_synthetic_transcriptome,
    simulate_gillespie_tasep,
    solve_rfm_ode,
    solve_rfm_spectral,
    solve_smz_tasep,
)
from polysoma.tasep import build_rfm_rates
from polysoma.visualizer import (
    render_phase_diagram_ascii,
    render_polysome_gradient_ascii,
    render_tasep_profile_ascii,
)


def main() -> None:
    txs = generate_synthetic_transcriptome(n_genes=10, seed=17)
    stalled = next(t for t in txs if t.category == "stalled")
    stall_idx = int(stalled.metadata["planted_stall_codon"])  # type: ignore[arg-type]
    rates = codon_elongation_rates(stalled.cds_sequence, stall_positions={stall_idx: 0.14})
    rfm_rates = build_rfm_rates(0.30, rates, 0.95)

    rfm = solve_rfm_spectral(rfm_rates)
    traj = solve_rfm_ode(rfm_rates, t_span=(0.0, 5000.0), n_points=50)
    ode_err = float(np.max(np.abs(traj.densities[-1] - rfm.densities)))

    smz = solve_smz_tasep(0.30, rates, 0.95, footprint=10)
    gil = simulate_gillespie_tasep(0.30, rates, 0.95, footprint=10, n_steps=50000, seed=17)
    pd = compute_tasep_phase_diagram(n_sites=30, footprint=1, grid_size=9)

    print(render_tasep_profile_ascii(rfm, gil))
    print()
    print(render_polysome_gradient_ascii(gil))
    print()
    print(render_phase_diagram_ascii(pd))
    print(
        f"\nChecks: RFM vs ODE max_err={ode_err:.2e} | "
        f"SMZ J={smz.flux:.4f} | Gillespie J={gil.flux_mean:.4f} | "
        f"balance_err={gil.particle_balance_error} | "
        f"elasticity_sum={float(np.sum(rfm.normalized_elasticity)):.6f}"
    )


if __name__ == "__main__":
    main()
