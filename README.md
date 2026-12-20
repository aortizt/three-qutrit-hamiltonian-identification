# QEG B/C production return — 15 December 2026 (16 December UTC), r01

**Execution complete; physical promotion rejected.** This is a new frozen radial covariance reconstruction, not the historical Stage-5C angular coordinate. Original sampler (GIKL_neutrino_007_fixed), replay shell exporters and Claude's December 5 spectral library are supplied unchanged. The collection manifest contains 18 matching sources. The original fit tables are from PDG 2024 Table 14.7 (NuFIT 5.2, Bari and Valencia); the previously archived NuFIT 6.0 table (Esteban et al., JHEP 12 (2024) 216, doi:10.1007/JHEP12(2024)216) is used as collected. This run does not independently re-transcribe the NuFIT table or use the likelihood grids. The historical sampler symmetrizes asymmetric marginal errors, draws independent Gaussians and encodes the CP angle as sine/cosine; this is a model of reported fits, not a full experimental likelihood or a quantum state.

## Reproduce
Extract to a writable folder. Python with NumPy, pandas, SciPy and matplotlib. Open `RUN_ALL_Spyder.py` and press F5; it creates a uniquely named results folder. Next run `ANALYSE_Spyder.py` and `VERIFY_RESULTS_Spyder.py` (F5) to summarize and verify the latest run. Existing results are supplied; no rerun is required. No scheduling or old project-directory writes. The reference is fitted before holdout evaluation; all numerical settings and reference matrices are in PROTOCOL.json and FROZEN_REFERENCE.json. The O1/O2 replay is a direct execution of the original shell exporters on both panels (not a rerun of the historical angular-lift chain). The archived comparison rows are preserved with their origin.

## Outputs
- `execution.log`, `analysis.log`, `verification.log`: actually executed output.
- `B_SUMMARY.csv`: all 42 panel/threshold/width settings, 30 seed pairs, 36 ladders each, sensitivity and gate results.
- `FACTORIAL_SUMMARY.csv`: finite signed contrasts and orthogonal 2x2 squared-effect fractions for each family comparison; only the four specified cells, not a causal population decomposition.
- `C_SUMMARY.csv`, `C_PAIRED.csv`, `C_SHELL_SUMMARY.csv`: matched transfer results, relative profile RMSE, shell admissions and radial displacement. No invalid normal-ordering shares are imputed.
- `observables.csv`, `shell_diagnostics.csv`, `gauge.csv`, `profiles361.npz`: detailed numerical records (profiles stored as float32; share values are computed in float64 before storage).
- `FINDINGS.tex`: manuscript-ready section, not an independently submitted manuscript.

## Claim boundaries and limitations
The reference uses a pooled median and training quantile shells with Gaussian weights, full PCA rotation and three distinct atmospheric representations (signed, absolute, dropped), not the four historical objects including an additional signed 004 atlas. O1/O2 are compared under the exact historical four-object shell rule. The new map uses fixed shell-midpoint coordinates; measured weighted radii are diagnostics and not used to refit coordinates. The 150 effective-sample gate applies to every shell and mode; a single failure invalidates the entire row. No tuning to recover 0.267, and no tuning to admit held-out normal-ordering cases. The designated setting was specified before this run, but the development and holdout tables had been examined in earlier investigations. Results are paired Monte Carlo sensitivity diagnostics, not physical parameter confidence intervals. Platform sensitivity, full likelihood/correlation propagation, full randomized shell-ordinate null tests, and independent journal originality verification remain uncompleted. Inherited monotonicity is a conservative sensitivity-model gate, not a necessary condition for mathematical smoothness. The norm can have a cusp at zero; the ratio requires nonzero mass and the effective-count cutoff introduces an admission boundary. Transfer has no independent measured target in spacetime; no physical forecast or gravitational identification follows. A separate future reference or holdout must be frozen before any optimization to repair the observed normal-ordering failures.

# ENT_PRA_AUDIT_2026-12-16_r02

Consolidated author-review manuscript and research record. All results described as completed are in the logs/results. This directory is private working material, not a public submission bundle.

## Main artifacts
- QEG_PRA_manuscript_r04_author_review.tex / .pdf: proposed merged manuscript.
- PRA_r04_Supplement.tex / .pdf: reproducible mathematical/computational supplement.
- FINDINGS_ENT_PRA_AUDIT_2026-12-16_r02.tex / .pdf: ENT dated research record including failures and a new history minimax theorem (analytic, independent review pending).
- Separate Claude and OMOS handoffs and report back to manuscript project.
- `ENT441_r01/` prior exact and numerical scripts/results, retained as archival snapshot.
- `inputs/` original OMOS certificate and Claude return ZIPs and prior ENT441 certificate JSONs.
- `omos_replay/` working extraction of OMOS archive, original sources and reported Lean logs. Original ZIP is preserved. `audit_input_2026-12-16/QEG_PRA_r03/` contains only reconstructed minor-index JSON inputs (not original frozen r03 archive). The numerical replay standalone adapter omits unavailable original NPZ comparison; not executed in this audit. No Lean runtime available.

## Spyder reproduction (run individually; no scheduled work)
Requirements Python 3, NumPy, SciPy, SymPy, mpmath. Prefer OPENBLAS_NUM_THREADS=1 for these medium matrices. Extract ZIP fully; run F5 with current script directory; outputs resolved relative to script paths. Preserve master ZIP before running because output JSONs can be rewritten. `VERIFY_INDEPENDENT_Spyder.py` may take time; if timeout, use local workstation. It rebuilds matrices from the stated witness, independently of original ENT implementation; field/basis utilities from OMOS. `VERIFY_ZERO_KERNELS_Spyder.py` verifies all 38 lifts with exact ring arithmetic, independent of original one-vector checker. `RUN_DESIGN_AUDIT_Spyder.py` reads prior saved full numerical Jacobian and runs Fisher design plus integer binomial scan. The new design is local to the witness, not a held-out benchmark.

Additional replay commands from `omos_replay/`: `python independent_modular_certificate_2026-12-16.py`, `python p0_exact_checks_2026-12-16.py`, `python p2_exact_recovery_certificate_2026-12-16.py 1009` (and 1093), `python zero_anchor_exact_kernel_2026-12-16.py`. The first four groups were run successfully here. For the original numeric replay, missing original frozen NPZ blocks its comparison. Lean sources and logs supplied by OMOS; kernel replay is separate. The initial kernel checker/logs are retained for provenance only, not intended to pass. The repeated full independent replay timed out after first prime; both-prime completed result from first run and separately rerun N ranks are in results/independent_ENT441.json.

To rebuild TeX files: `python BUILD_PRA_r04.py`, `python MAKE_SUPPLEMENT_AND_FINDINGS.py`; run pdflatex twice per source with RevTeX installed. No need to rerun on Dakini before reading the completed results. No new hardware trials, automatic tasks, or gravity claims.
