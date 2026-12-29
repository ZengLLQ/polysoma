# Polysoma

[![CI](https://github.com/ZengLLQ/polysoma/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/polysoma/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-0.1.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Domain](https://img.shields.io/badge/domain-Translation%20Biophysics%20%26%20Ribo--seq-teal.svg)](https://github.com/ZengLLQ/polysoma)

**Polysoma** is a multi-subsystem computational bioinformatics and biophysical simulation platform for **ribosome profiling (Ribo-seq), translation elongation traffic physics, differential translation efficiency (TE), cellular stress responses, co-translational protein folding, RNA secondary structure thermodynamics, and multi-objective synonymous mRNA codon optimization**.

Every numerical solver, statistical estimator, stochastic simulator, dynamic programming engine, evolutionary optimizer, and terminal visualizer is self-contained with minimal cross-platform dependencies (`stdlib` + `numpy` + `scipy`) and strict **7-bit ASCII** terminal rendering for deterministic execution across Linux, macOS, and Windows consoles.

---

## Executive Overview

Cellular protein synthesis bridges transcriptomics and structural proteomics across coupled scales:

1. **Sequence & Codon Adaptation (`genetics.py`, `io_formats.py`)** — Models synonymous degeneracy, Wright's $N_c$ (ENC), RSCU, Sharp-Li CAI, dos Reis Crick-wobble tAI, Presnyak CSC, Coleman dicodon CPS, FASTA/GFF3/JSON/CSV I/O, and physically realistic paired Ribo-seq + RNA-seq data simulation.
2. **Ribosome Profiling Calibration & Discovery (`periodicity.py`, `orf_discovery.py`)** — Infers footprint-length-specific RNase I P-site offsets, validates 3-nt reading-frame coherence (FFT, Rayleigh circular concentration, $\chi^2$), scores Kozak context, and discovers canonical ORFs, uORFs, ouORFs, dORFs, and lncRNA decoy activity with BH-FDR control.
3. **Differential TE & Pause Calling (`translation_efficiency.py`)** — Fits paired RNA-seq + Ribo-seq counts using a Negative Binomial log-link interaction GLM solved by damped Fisher scoring (IRLS) with Cox-Reid adjusted profile-likelihood dispersion and Empirical Bayes mean-dispersion trend shrinkage, alongside Storey $\hat{\pi}_0$ q-values, MAP log2FC shrinkage, 5-class regulatory quadrant classification, Schuller 5'-to-3' polarity, and robust single-codon stall/pause calling.
4. **Translation Traffic Physics (`tasep.py`, `gillespie.py`)** — Solves the inhomogeneous Ribosome Flow Model (RFM) **exactly** via the symmetric tridiagonal Jacobi matrix Perron-Frobenius theorem (Margaliot & Tuller 2012), verifies against Newton-Raphson and stiff Radau ODE integration, computes exact Hellmann-Feynman flux sensitivities $\partial J / \partial \lambda_k$, solves Shaw-MacDonald-Zia extended-object $\ell$-TASEP ($\ell = 10$ codons), generates 2D $(\alpha,\beta)$ phase diagrams, and runs exact continuous-time Gillespie SSA simulations tracking disome collisions, abortive drop-off, and sucrose-gradient polysome size distributions.
5. **Cellular Stress, Signaling & Recoding (`trna_supply.py`, `frameshift_isr.py`)** — Integrates coupled aminoacyl-tRNA charging/deacylation ODEs under amino-acid starvation (mass-conserved isoacceptor depletion + GCN2 activation index), models paradoxical ATF4 upregulation via 2-uORF delayed ternary-complex reinitiation coupled to PERK/GCN2-eIF2$\alpha$-GADD34/CHOP negative feedback, and scores `-1` programmed ribosomal frameshifting (PRF) sites using duplex $\Delta\Delta G_{\text{slip}}$, spacer elasticity, pseudoknot MFE barriers, and collision thrust.
6. **Folding & RNA Structure Thermodynamics (`cotrans_folding.py`, `mrna_secondary.py`)** — Evolves a 4-state Markov master equation (`U <-> I <-> M`, `I -> N`) per protein domain via exact matrix exponentiation (`expm`) gated by a 30-aa ribosomal exit tunnel and Plaxco-Simons-Baker contact-order scaling; quantifies inter-domain pause-cluster rescue and SRP recognition probability; folds mRNA windows via Turner-like $O(N^3)$ MFE dynamic programming and exact log-space McCaskill inside-outside partition functions.
7. **Inverse mRNA Design & Uncertainty Quantification (`codon_design.py`, `sensitivity.py`, `benchmarks.py`)** — Performs exact amino-acid-preserving Viterbi DP codon optimization and 4-objective **NSGA-II** evolutionary optimization balancing RFM flux $J$, peak ribosome density, co-translational native yield $P_N$, uridine depletion, and forbidden motif clearance, paired with Jansen Saltelli-Sobol (`S1`/`ST`) global sensitivity, Morris elementary effects, bootstrap CIs, and a 12-check theorem & conservation-law verification suite.

---

## System Architecture

```mermaid
flowchart TD
    A["genetics.py<br/>Codon Tables, CAI/tAI/ENC/CPS"] --> B["io_formats.py<br/>FASTA/GFF3 + Ribo/RNA Simulator"]
    B --> C["periodicity.py<br/>P-site Offsets, FFT & Rayleigh"]
    C --> D["orf_discovery.py<br/>Canonical/uORF/dORF Calling"]
    C --> E["translation_efficiency.py<br/>NB-GLM, Cox-Reid EB & Pauses"]
    A --> F["tasep.py<br/>Exact Jacobi RFM & SMZ l-TASEP"]
    A --> G["gillespie.py<br/>CTMC SSA, Collisions & Polysomes"]
    A --> H["trna_supply.py<br/>Finite tRNA Charging Starvation ODE"]
    I["mrna_secondary.py<br/>Turner MFE & McCaskill Partition"] --> J["frameshift_isr.py<br/>ATF4 2-uORF ISR & -1 PRF"]
    A --> K["cotrans_folding.py<br/>4-State Tunnel-Gated CTMC Folding"]
    F --> L["codon_design.py<br/>Viterbi DP & 4-Obj NSGA-II"]
    K --> L
    I --> L
    F --> M["sensitivity.py<br/>Jansen-Sobol S1/ST & Morris"]
    K --> M
    D --> N["pipeline.py & cli.py<br/>9 Subcommands + JSON/CSV Export"]
    E --> N
    G --> N
    H --> N
    J --> N
    L --> N
    M --> N
    N --> O["visualizer.py<br/>12 Pure 7-bit ASCII Renderers"]
    F --> P["benchmarks.py<br/>12 Theorem & Conservation Checks"]
    G --> P
    H --> P
    I --> P
    J --> P
    K --> P
    L --> P
```

### End-to-End Biophysical Execution Flow

```mermaid
sequenceDiagram
    participant U as User / CLI
    participant IO as io_formats / genetics
    participant RP as periodicity / orf_discovery / te
    participant PH as tasep / gillespie / trna
    participant BI as isr / prf / folding / mfe
    participant OP as codon_design / sensitivity
    participant VZ as visualizer (7-bit ASCII)

    U->>IO: Seeded transcriptome & paired RNA/Ribo-seq
    IO->>RP: Footprints (26-32 nt) & NB count matrices
    RP->>RP: Recover P-site offsets, uORFs, NB-GLM TE & pause Z-scores
    IO->>PH: Codon rates lambda_i(tRNA, stalls)
    PH->>PH: Jacobi RFM exact flux + SMZ & Gillespie l=10 collisions
    PH->>BI: Dwell times tau_i = 1 / v_i & collision pressure
    BI->>BI: 4-state expm folding, ATF4 ISR ODE, -1 PRF & McCaskill P_ij
    BI->>OP: Multi-objective landscape (J, max rho, P_N, U%, motifs)
    OP->>VZ: Pareto front, TOPSIS knee & Sobol S1/ST indices
    VZ-->>U: Pure 7-bit ASCII diagnostics + optional JSON/CSV
```

---

## Mathematical Formulations

### 1. Exact Spectral Theorem for the Inhomogeneous Ribosome Flow Model (`tasep.py`)

For an $n$-codon chain with strictly positive transition rates $\lambda_0, \lambda_1, \dots, \lambda_n > 0$ ($\alpha = \lambda_0$ initiation, $\beta = \lambda_n$ termination), the mean-field occupancy $x_i(t) \in [0, 1]$ obeys:

$$\dot{x}_1 = \lambda_0 (1 - x_1) - \lambda_1 x_1 (1 - x_2), \qquad \dot{x}_i = \lambda_{i-1} x_{i-1} (1 - x_i) - \lambda_i x_i (1 - x_{i+1}), \qquad \dot{x}_n = \lambda_{n-1} x_{n-1} (1 - x_n) - \lambda_n x_n.$$

By the **Zarai-Margaliot-Tuller spectral theorem**, construct the symmetric tridiagonal Jacobi matrix $A \in \mathbb{R}^{(n+2)\times(n+2)}$ with zero diagonal and off-diagonal entries $A_{k,k+1} = A_{k+1,k} = \lambda_k^{-1/2}$. Letting $(\sigma_{\max}, v)$ be its unique Perron-Frobenius maximal eigenpair ($\|v\|_2 = 1$, $v > 0$):

$$J^* = \sigma_{\max}^{-2}, \qquad e_i = \frac{v_{i+2}}{\sigma_{\max} \sqrt{\lambda_i}\, v_{i+1}} \quad (i = 1, \dots, n).$$

By the **Hellmann-Feynman theorem**, the exact steady-state flux sensitivity and normalized logarithmic elasticity (satisfying Euler's degree-1 homogeneity identity $\sum_{k=0}^{n} \varepsilon_k = 1$) are:

$$\frac{\partial J^*}{\partial \lambda_k} = \frac{2\, v_{k+1} v_{k+2}}{\sigma_{\max}^3\, \lambda_k^{3/2}} > 0, \qquad \varepsilon_k = \frac{\lambda_k}{J^*} \frac{\partial J^*}{\partial \lambda_k}, \qquad \sum_{k=0}^{n} \varepsilon_k = 1.$$

### 2. Extended-Object $\ell$-TASEP & MacDonald-Gibbs-Pipkin Limit (`tasep.py`, `gillespie.py`)

When each ribosome physically occupies $\ell = 10$ consecutive codons, a ribosome with head at site $i$ advances to $i+1$ under the Shaw-MacDonald-Zia (2003) conditional exclusion factor:

$$\phi_i = \frac{1 - \sum_{j=0}^{\ell-1} \rho_{i+1+j}}{1 - \sum_{j=0}^{\ell-2} \rho_{i+1+j}}, \qquad J_i = \lambda_i \rho_i \phi_i.$$

On a homogeneous lattice with hopping rate $k$ and $\alpha/k, \beta/k \ge (1 + \sqrt{\ell})^{-1}$, the exact maximal current is:

$$J_{\max}(\ell) = \frac{k}{(1 + \sqrt{\ell})^2}, \qquad J_{\max}(1) = \frac{k}{4}, \qquad J_{\max}(10) \approx 0.05776\, k.$$

The event-driven Gillespie SSA simulator preserves exact discrete particle conservation:

$$N_{\text{init}} + N_{\text{initiated}} - N_{\text{terminated}} - N_{\text{dropped}} - N_{\text{final}} = 0.$$

### 3. Codon Adaptation, tAI & Wright's Effective Number of Codons (`genetics.py`)

Relative tRNA adaptiveness accounts for eukaryotic Crick wobble and $A_{34} \to I_{34}$ inosine editing:

$$W_c = \sum_{t \sim c} (1 - s_{t_1, b_3})\, \mathrm{tGCN}_t, \qquad \mathrm{tAI} = \left( \prod_{i=1}^{N} w_{c_i} \right)^{1/N}.$$

Wright's $N_c$ combines unbiased homozygosity estimators $\hat{F}_k = (n \sum p_j^2 - 1)/(n - 1)$ across 2-, 3-, 4-, and 6-fold synonymous families:

$$N_c = 2 + \frac{9}{\bar{F}_2} + \frac{1}{\bar{F}_3} + \frac{5}{\bar{F}_4} + \frac{3}{\bar{F}_6} \in [20, 61].$$

### 4. Paired RNA-seq / Ribo-seq Differential TE NB-GLM (`translation_efficiency.py`)

Counts for gene $g$ across both assays ($A_i \in \{0, 1\}$) and conditions ($C_i \in \{0, 1\}$) follow a log-link Negative Binomial model:

$$\log \mu_{g,i} = \beta_0 + \beta_{\text{assay}} A_i + \beta_{\text{cond}} C_i + \beta_{\text{TE}} (A_i C_i) + \log s_i, \qquad \mathrm{Var}(Y_{g,i}) = \mu_{g,i} + \alpha_g \mu_{g,i}^2.$$

Dispersion $\alpha_g$ is estimated via Cox-Reid adjusted profile likelihood $\ell_{\text{APL}}(\alpha) = \ell(\alpha) - \frac{1}{2}\log\det(X^\top W_\alpha X)$, shrunk via Empirical Bayes toward the mean-dispersion trend $\alpha_{\text{trend}}(\mu_g) = a_0 + a_1/\mu_g$, and tested via both Wald $z$ and LRT with Benjamini-Hochberg FDR and Storey $\hat{\pi}_0$ q-values.

### 5. Finite Aminoacyl-tRNA Starvation & Mass Conservation (`trna_supply.py`)

For every sense-codon isoacceptor $t$ with explicit charged $[C_t]$ and uncharged $[U_t]$ concentrations ($C_t + U_t = T_t$ identically):

$$\frac{dC_t}{dt} = \frac{V_{\max,t}\, [AA_a(t)]}{(K_m + [AA_a(t)])} \frac{U_t}{(0.15 T_t + U_t)(1 + 0.03 \sum_{s \in a} U_s)} - d_t \frac{C_t/T_t}{K_d + C_t/T_t}, \qquad \frac{dU_t}{dt} = -\frac{dC_t}{dt}.$$

### 6. ATF4 2-uORF Delayed Reinitiation & `-1` PRF Biophysics (`frameshift_isr.py`)

With ternary-complex rebinding rate $k_{\text{reb}} = k_0 [\mathrm{TC}]$ along inter-uORF distance $d_{12}$ and downstream spacer $d_{2m}$:

$$P_{\text{bypass},2} = 1 - p_{\text{cap}}\!\left(1 - e^{-k_{\text{reb}} d_{12}/v_{\text{scan}}}\right), \qquad \alpha_{\text{ATF4}} \propto P_{\text{bypass},2}\!\left(1 - e^{-k_{\text{reb}} d_{2m}/v_{\text{scan}}}\right).$$

For `-1` programmed ribosomal frameshifting at heptamer `X XXY YYZ` with spacer length $s$, duplex shift $\Delta\Delta G_{\text{slip}}$, downstream pseudoknot MFE $\Delta G_{\text{PK}}$, and trailing-ribosome collision pressure $\pi_{\text{coll}} \in [0, 1]$:

$$P_{-1} = \sigma\!\left(-\frac{\Delta\Delta G_{\text{slip}} + 0.42(s - 6.5)^2 + \Delta G_{\text{nc}} + 0.34 \Delta G_{\text{PK}} + 0.6 - 1.35\pi_{\text{coll}}}{k_B T_{\text{eff}}}\right).$$

### 7. Co-Translational Folding Master Equation (`cotrans_folding.py`)

Each protein domain evolves across states $p = [P_U, P_I, P_M, P_N]^\top$ over codon dwell time $\tau_i = 1/\lambda_i$ using exact matrix exponentiation:

$$p(i+1) = \exp\!\big(Q(i; \mathrm{RCO}, c_{\text{crowd}})\, \tau_i\big)\, p(i), \qquad P_{\text{SRP}} = 1 - \exp\!\left(-k_{\text{SRP}} \sum_{i \in W_{\text{sig}}} \tau_i\right).$$

Solo emergence favors productive folding ($0.18\times k_{IM}$), whereas premature emergence of the downstream domain induces inter-domain hydrophobic trapping ($3.8\times k_{IM}$), quantitatively reproducing synonymous pause-cluster rescue ($\Delta P_N > 0$).

### 8. McCaskill Partition Function & Base-Pair Probabilities (`mrna_secondary.py`)

An unambiguous log-space inside-outside grammar guarantees exact counting and bounded marginal probabilities:

$$P_{ij} = \exp\!\left(\log Q_b[i,j] + \log Q_{\text{out}}[i,j] - \log Q[0, n-1]\right), \qquad 0 \le P_{ij} \le 1, \qquad \sum_{j=0}^{n-1} P_{ij} \le 1.$$

### 9. Jansen Saltelli-Sobol Global Sensitivity (`sensitivity.py`)

Using pick-freeze Latin Hypercube matrices $A, B, AB^{(i)}$ ($N(d+2)$ evaluations):

$$\hat{S}_i = 1 - \frac{\frac{1}{2N}\sum (Y_B - Y_{AB^{(i)}})^2}{\mathrm{Var}(Y)}, \qquad \hat{S}_{Ti} = \frac{\frac{1}{2N}\sum (Y_A - Y_{AB^{(i)}})^2}{\mathrm{Var}(Y)}.$$

---

## Module-by-Module Architecture (`src/polysoma/`)

| Module | Primary Symbols | Scientific Responsibility & Invariants |
| --- | --- | --- |
| `__init__.py` | Public API, `__version__` | Exposes 40+ cohesive classes and functions cleanly |
| `__main__.py` | `main()` | Enables `python -m polysoma` execution |
| `genetics.py` | `TranscriptRecord`, `CodonMetrics`, `compute_tai_weights`, `compute_enc`, `generate_synthetic_transcriptome` | Genetic code, Crick wobble, CAI/tAI/ENC/CSC/CPS, strict AA identity checks |
| `io_formats.py` | `RiboRead`, `RiboDataset`, `read_fasta`, `write_gff3`, `simulate_riboseq_dataset` | Plain/gzipped FASTA, GFF3, ASCII JSON/CSV, planted-truth Ribo-seq + RNA-seq simulator |
| `periodicity.py` | `CoverageTrack`, `CalibrationResult`, `calibrate_psite_offsets`, `build_coverage_tracks` | Length-stratified P-site deconvolution, FFT 3-nt coherence, Rayleigh $R$, $\chi^2$ |
| `orf_discovery.py` | `ORFCandidate`, `score_kozak_context`, `benjamini_hochberg`, `discover_orfs` | AUG + near-cognate ORF enumeration, Wilcoxon + Poisson LRT, Ribotricer phase, BH-FDR |
| `tasep.py` | `RFMResult`, `SMZResult`, `PhaseDiagram`, `solve_rfm_spectral`, `solve_rfm_ode`, `solve_smz_tasep` | Exact Jacobi RFM, Hellmann-Feynman gradients, Newton/Radau verification, SMZ $\ell$-TASEP |
| `gillespie.py` | `GillespieResult`, `simulate_gillespie_tasep` | Event-driven CTMC $\ell$-TASEP, collisions, abortive drop-off, polysome gradient, zero balance error |
| `trna_supply.py` | `TRNASimResult`, `compute_transcriptome_demand`, `simulate_trna_starvation` | Mass-conserved 61-isoacceptor charging ODEs, selective depletion, GCN2 proxy |
| `translation_efficiency.py` | `GeneTERecord`, `PauseSite`, `TEResult`, `call_differential_te`, `call_pause_sites` | Median-of-ratios SF, Cox-Reid EB NB-GLM, Storey $\pi_0$, polarity, stall calling |
| `frameshift_isr.py` | `ISRResult`, `PRFResult`, `simulate_isr_atf4`, `score_frameshift_site` | Stiff Radau ATF4/GADD34/CHOP feedback circuit and `-1` PRF duplex/pseudoknot model |
| `cotrans_folding.py` | `DomainSpec`, `FoldingResult`, `simulate_cotrans_folding`, `evaluate_pause_rescue` | Exact `expm` 4-state domain folding, 30-aa exit tunnel, RCO scaling, SRP probability |
| `mrna_secondary.py` | `RNAFoldResult`, `PartitionResult`, `fold_rna_mfe`, `mccaskill_partition` | Turner-like $O(N^3)$ MFE + traceback, log-space inside-outside $P_{ij}$, 5'-UTR $\alpha$ prediction |
| `codon_design.py` | `DesignConstraints`, `DesignResult`, `optimize_codons_dp`, `optimize_codons_nsga2` | Exact Viterbi DP + 4-objective NSGA-II, 2D hypervolume, TOPSIS knee, motif elimination |
| `sensitivity.py` | `SobolResult`, `MorrisResult`, `sobol_sensitivity`, `morris_screening`, `bootstrap_ci` | LHS Jansen-Sobol (`S1`, `ST`, bootstrap CIs), Morris screening, nonparametric bootstrap |
| `benchmarks.py` | `BenchmarkResult`, `BenchmarkReport`, `run_benchmarks` | 12 automated theorem, conservation-law, accuracy, and biophysical invariance checks |
| `visualizer.py` | 12 `render_*_ascii` helpers, `assert_pure_ascii` | Strictly 7-bit ASCII terminal plots for every diagnostic view |
| `pipeline.py` | `PipelineReport`, `run_full_pipeline` | End-to-end 11-subsystem orchestrator with JSON summary serializer |
| `cli.py` | `build_parser`, `main` | Installable `polysoma` console script with 9 subcommands |

---

## Installation & Quick Start

```bash
git clone https://github.com/ZengLLQ/polysoma.git
cd polysoma
pip install -e ".[dev]"
```

### CLI Subcommands (9 Operational Modes)

| Command | Purpose | Notable Flags |
| --- | --- | --- |
| `polysoma demo` | Full 11-subsystem run with ASCII dashboard | `--seed`, `--json-out` |
| `polysoma calibrate` | P-site offset recovery & FFT 3-nt periodicity | `--reads`, `--seed`, `--json-out` |
| `polysoma orfs` | Active canonical/uORF/dORF discovery | `--reads`, `--fdr`, `--top`, `--json-out` |
| `polysoma simulate` | Exact RFM + Gillespie $\ell$-TASEP + phase diagram | `--alpha`, `--beta`, `--footprint`, `--gillespie-steps` |
| `polysoma te` | NB-GLM differential TE quadrants & pause calling | `--reads`, `--fdr`, `--json-out` |
| `polysoma stress` | tRNA starvation ODE + ATF4 ISR + `-1` PRF | `--aa`, `--factor`, `--seed`, `--json-out` |
| `polysoma fold` | Co-translational folding & pause-cluster rescue | `--length`, `--pause-factor`, `--json-out` |
| `polysoma design` | Viterbi DP + NSGA-II synonymous codon design | `--pop-size`, `--generations`, `--json-out` |
| `polysoma benchmark` | 12-check theorem & conservation-law suite | `--fast`, `--seed`, `--json-out` |

Every subcommand is also invocable via `python -m polysoma.cli <subcommand>` or `python -m polysoma <subcommand>`.

### SDK Walkthrough

```python
from polysoma import (
    DesignConstraints,
    build_coverage_tracks,
    calibrate_psite_offsets,
    call_differential_te,
    discover_orfs,
    optimize_codons_nsga2,
    run_benchmarks,
    simulate_gillespie_tasep,
    simulate_riboseq_dataset,
    solve_rfm_spectral,
    verify_amino_acid_identity,
)
from polysoma.tasep import build_rfm_rates

# 1. Ribo-seq calibration, ORF discovery, and NB-GLM differential TE
dataset = simulate_riboseq_dataset(n_replicates=3, reads_per_sample=10000, seed=7)
cal = calibrate_psite_offsets(dataset.transcripts, dataset.reads)
tracks = build_coverage_tracks(dataset.transcripts, dataset.reads, cal.offsets)
orfs = discover_orfs(dataset.transcripts, tracks, fdr_threshold=0.05)
te = call_differential_te(dataset, tracks)

# 2. Exact RFM spectral theorem vs stochastic l=10 Gillespie collisions
rates = [7.5] * 60
rates[26] = 1.6
rfm = solve_rfm_spectral(build_rfm_rates(0.28, rates, 0.90))
gil = simulate_gillespie_tasep(0.28, rates, 0.90, footprint=10, n_steps=50000, seed=7)
assert gil.particle_balance_error == 0

# 3. Multi-objective synonymous codon optimization
cds = dataset.transcripts[1].cds_sequence[:240]
design = optimize_codons_nsga2(cds, DesignConstraints(), pop_size=24, generations=12, seed=7)
assert verify_amino_acid_identity(cds, design.recommended.sequence)

# 4. Run full 12-check verification suite
report = run_benchmarks(seed=7)
assert report.all_passed
```

---

## Verified Quantitative Benchmarks & Sample Output

Executed via `python -m polysoma.cli benchmark --seed 7` (total runtime **3.35 s**):

```text
=== Polysoma Verification Suite (12/12 passed) ===
Benchmark                        Metric                            Value  Status
---------------------------------------------------------------------------------
RFM Spectral vs Newton           max|x_spec - x_newt|           4.44e-16    PASS
RFM Spectral vs Radau ODE        max|x(260) - x*|               1.94e-15    PASS
RFM Hellmann-Feynman Gradient    max(euler_err, fd_rel)         1.04e-10    PASS
1-TASEP MC Flux J=1/4            |J_num - 0.25|                 3.51e-04    PASS
10-TASEP MGP Maximal Current     rel_err vs (1+sqrt(10))^-2     6.09e-03    PASS
Gillespie SSA Conservation       balance_err & |dJ|/J             0.0277    PASS
tRNA Pool Mass Conservation      max|C + U - T|                 9.24e-14    PASS
McCaskill Probability Bound      max(sum_j P_ij - 1, 0)           0.0000    PASS
Co-Trans Folding Rescue          dP_N (paused - fast)             0.0206    PASS
ATF4 Paradoxical ISR Induction   peak_atf4_fold_change            6.1221    PASS
NSGA-II Amino-Acid Invariance    motif_violations                 0.0000    PASS
Ribo-seq P-Site Calibration      exact_28_30nt_matches            3.0000    PASS
Total runtime: 3347.7 ms
```

### Sample 7-Bit ASCII Terminal Diagnostics

```text
=== Ribo-seq P-Site Metagene (Start Codon = 0 nt) ===
FFT 3-nt ratio: 0.916 | Rayleigh R: 0.819 | Frames F0/F1/F2: 0.88/0.06/0.06
  1052 |                              #                     |
   920 |                              #                     |
   789 |                              #  #                 #|
   658 |                  #  #  #     #  #                 #|
   526 |               #  #  #  #  #  #  #  #  #     #  #  #|
   394 |               #  #  #  #  #  #  #  #  #  #  #  #  #|
   263 |               #  #  #  #  #  #  #  #  #  #  #  #  #|
   132 |               #  #  #  #  #  #  #  #  #  #  #  #  #|
       +----------------------------------------------------+
                       ^                                      (AUG at ^)
Offsets (len:P-site): 26:10 27:11 28:12 29:12 30:12 31:13 32:14

=== tRNA Pool Starvation (AA=R, mass_err=7.1e-14) ===
Final uncharged frac=0.120 | GCN2 index=0.142
Codon(AA)    Pre  Post  Charging (0% -> 100%)
CGC(R)     0.88  0.03 |#.............................    |
AGA(R)     0.88  0.04 |#.............................    |
AGG(R)     0.88  0.04 |#.............................    |
CGA(R)     0.88  0.05 |##............................    |
CGG(R)     0.88  0.06 |##............................    |
CGU(R)     0.88  0.13 |####..........................    |
CCC(P)     0.88  0.89 |##############################    |
GAU(D)     0.88  0.89 |##############################    |
Legend: # = post-stress charged, . = lost charged pool

=== Integrated Stress Response (stress=2-14 h) ===
Peak ATF4 fold-change=6.09x | min housekeeping=0.48x
1.00 |hhhhhh  AA                 AAAAAAAAAAAAAAAAAhhhhhhhhhhhh|
0.89 |      AA  AAAAAAAAAAAAAAAAA         hh      AAAAAAAAAAAA|
0.78 |    AA PPPPPPPPPPPPPPPP            h                    |
0.67 |   A  P h              PPPPPPPPPPPh                     |
0.56 |  A      hhhhhhhhhhhhhhhhhhhhhh   P                     |
0.44 | A                                 PP                   |
0.33 |                                     P                  |
0.22 |APP  P                                PPP               |
0.11 |   PP                                    PPPPPPPPPPPPPPP|
     +--------------------------------------------------------+
      0h (A=ATF4 norm, P=p-eIF2a, h=housekeeping) 24h

=== NSGA-II Codon Design Pareto (HV=0.1405, front=13) ===
AA preserved: True | Knee flux=0.4074 | P_N=0.322 | U=0.212
```

---

## Standalone Examples

```bash
python examples/01_riboseq_orf_and_te_workflow.py
python examples/02_tasep_gillespie_collision_physics.py
python examples/03_trna_starvation_isr_and_prf.py
python examples/04_cotrans_folding_and_mrna_design.py
```

---

## Testing & Code Quality

```bash
python -m compileall -q src tests examples
python -m flake8 src tests examples
python -m mypy src
python -m pytest -v
```

CI runs all checks across **`ubuntu-latest`, `macos-latest`, and `windows-latest`** on **Python 3.11 and 3.12** (6/6 matrix).

---

## Design Trade-Offs, Assumptions & Limitations

- **Mean-Field vs Hard-Core Exclusion**: The exact RFM Jacobi theorem (`tasep.py`) uses effective point-particle occupation ($\ell = 1$), enabling machine-precision steady states and analytical Hellmann-Feynman sensitivities in milliseconds; finite footprint ($\ell = 10$) steric blocking and disome collisions are captured separately by SMZ mean-field relaxation and exact Gillespie SSA (`gillespie.py`).
- **RNA Thermodynamics Scope**: `mrna_secondary.py` implements nearest-neighbor WC/GU stacking, hairpin, bulge/internal, and multibranch terms without external ViennaRNA bindings or coaxial stacking/pseudoknot crossing arcs; `-1` PRF pseudoknot stabilization therefore applies a GC-content heuristic bonus on top of the hairpin MFE.
- **Unmodified Ribonucleotides & Parameter Scales**: Codon elongation rates, tRNA gene copy counts, and Kozak weights reflect representative human cytoplasmic priors rather than cell-line-specific calibrated measurements; m1$\Psi$ modified-base thermodynamics and ribosome profiling PCR UMI deduplication are not modeled.
- **Research & Educational Scope**: Polysoma is intended strictly for computational biology research, algorithmic benchmarking, and dry-lab mRNA design exploration — it is not a clinical diagnostic tool or wet-lab manufacturing release specification.

---

## License

Released under the [MIT License](LICENSE).
