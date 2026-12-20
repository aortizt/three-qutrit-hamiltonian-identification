# From a paper claim to an executable test

The paper snapshot is identified by the two TeX hashes in [source_map.json](source_map.json). The original scientific files come from the r05 research-code candidate. The r05 and r06 main tables are byte-identical as TeX blocks and the two supplement sources are byte-identical. The manuscript itself is separate from the software.

## Claim map

Each number names a job folder in the full run. The last column gives the retained comparison file or directory, relative to the repository root. Each job also has a `stdout.log`. The run-level [table format](PAPER_VALUES.md) collects the quantities a reader will most often need.

| Paper location | Scientific test | Jobs and principal drivers | Comparison material |
| --- | --- | --- | --- |
| III A–C, III H and IV | Slope 2/3, odd invariance, gap, equal-marginal example and circuit | 01 verify_witness.py · 04 p0_exact_checks · 15 check_algebra · 19 analytic_checks | reference/omos_r03/p0_exact_checks_2026-12-16.out and reference/claude/check_algebra.json |
| Table I | Numerical exponential anchor at t = 0.137 and α = π/2. Rank 324, 432, 432 at three cutoffs | 01 verify_witness.py · 14 numeric_replay · 17 check_ranks_fisher | returned_frozen_r03/verification.json and jacobian_r03.npz |
| III D | Labeled versus pooled and π Fisher criteria at fixed shots | 17 check_ranks_fisher · 18 check_loewner | reference/claude/check_ranks_fisher.json and check_loewner.json |
| Table II and supplement §2 | Zero completion with Cayley anchor. Six selected minors with listed row order | 02 exact_rank_certificate · 03 independent_modular_certificate | returned_frozen_r03/exact_rank_certificate_1009.json and exact_rank_certificate_1093.json |
| III E and supplement §2 | Exceptional anchor at H₆ = 0. Lower bounds 315, 403, 432 and matching kernel witnesses | 07 and 11 modular ranks · 08 VERIFY_ZERO_KERNELS · 09 derive_kernels · 10 verify_kernels_independent · 20 single-kernel control | reference/kernels/ |
| III F and supplement §3 | Coupled Cayley anchor. Rank 441, determinant 340 or 524, zero-completion control 432 | 05 RUN_ENT441 · 07 VERIFY_INDEPENDENT · 11 independent_full_replay | reference/ent441/exact_certificate.json and both jacobian_mod files |
| III F and supplement §4 | Both conditional maps at h and 2h. Eight minors. Rank of the dark block is three | 06 RUN_ENT441_Triangular · 07 and 11 | reference/ent441/triangular_certificate.json and reference/audit/independent_ENT441.json |
| III F and supplement §5 | Hamiltonian derivative, seeded inverse and rejected decoupled input | 12 RUN_ENT441_Numerical · 17 independent conditioning check | reference/ent441/numerical_results.json and jacobian_hamiltonian_frechet.npz |
| Supplement §6 | Five witness-local Fisher designs, selected rows and smallest eigenvalues | 13 RUN_DESIGN_AUDIT · 17 and 18 | reference/audit/design_and_binomial.json and reference/claude/ |
| Table III | Exact integer threshold minima and probability bounds | 13 RUN_DESIGN_AUDIT · 16 check_binomial_noise · 19 analytic_checks | reference/audit/design_and_binomial.json and reference/claude/check_binomial_noise.json |
| Table IV and supplement §8 | Visibility counts and non-depolarizing channel example | 01, 15, 16 and 19. Job 16 produces the density-matrix calculation | reference/claude/check_binomial_noise.json |
| Supplement §7 | Recovered source integrity and earlier reconstruction | integrity.py and 02–03. Job 21 tests an earlier M = I control only | returned_frozen_r03/ and history/ |
| Algebraic lemmas | Archived Lean sources, axiom reports and logs | Separate manual replay | formal/README.md |

## Validation rules

- The release manifest and per-source hashes are checked before and after each run. The historical source list is preserved as `SHA256SUMS.original.txt`. All 15 of its entries were verified before selecting seven scientific files. The two files under `history/reconstructed_*` agree in all six index lists, ranks and determinants with the recovered certificates. They never replace those certificates.
- Exact ranks, ordered indices, determinants, flags and integer arrays must agree. The two-time modular matrices are stacked in time order and hashed as row-major little-endian signed 64-bit integers after the documented basis permutation. The six Table II minors, two rank-441 minors and eight triangular minors make 16 paper minors. The two primes can select the same row set in different orders. Sorting the rows can change the determinant.
- The exceptional-anchor lift generator uses the grouped Hermitian basis of the operator replay. It solves for the free-coordinate null bases with two choices of the cube root modulo 1009. These choices send √3 to opposite residues. Sum and difference give candidates for the rational and √3 coefficients in units of one third. The script assumes small pure coefficients for this witness only. Validation compares every support and free coordinate to the archived witnesses. Two exact checks establish the identities and independence of the same vectors. Modular cancellation alone cannot establish characteristic-zero vanishing.
- The full replay compares each floating-point matrix element using relative tolerance 10⁻¹⁰ and absolute tolerance 2 × 10⁻¹². The default scalar tolerances are 2 × 10⁻⁷ relative and 10⁻¹² absolute. Recovery and the algebra audit allow 10⁻¹⁰ absolute error. Fisher criteria use 2 × 10⁻⁶ relative tolerance, with 10⁻¹⁸ absolute tolerance on the smallest reported design eigenvalues. QR indices are compared exactly. A platform-dependent pivot change needs review even when ranks agree. See [verify.py](../verify.py) for the complete tests.
- For Table I the reference values of “Next” are about 6.98, 2.93 and 4.30 times 10⁻¹⁷. The curation run returned 7.24, 2.69 and 4.87 times 10⁻¹⁷. Each must stay below 10⁻¹². The r03 input matrices agreed elementwise. Numerical null-space residues do not enter the exact rank proof.
- The inverse uses NumPy seed 441, coupling scales 1, 0.1, 0.01 and 0, and one million synthetic shots per setting, time and sign for each positive coupling. The zero-coupling input must be rejected. The old unguarded error in `history/` documents why. One seeded draw gives a reproducible diagnostic, with no guarantee of performance on repeated experiments.
- The binomial tail comparisons use integers and the stated decimal bracket for the normal tail. The high-precision evaluation of that bracket is separate from the integer tests. The channel calculation is a synthetic scenario.
- The 35 symbolic checks and 18 additional analytic and numerical checks have different scopes. Circuit comparisons on finitely many times are numerical checks. The analytic proof, genericity argument and uniqueness conditions remain in the manuscript. The program compares recomputations with the frozen tables and certificates. It does not parse future edits to the paper.

## Reading a failed run

Look up the failed job in `summary.json`, read its log and retain the entire run directory. An integer mismatch calls for checking roots, conventions and row order. For a floating discrepancy, compare interpreter, dependency versions, BLAS, seeds, selected rows and conditioning before changing a tolerance. A run that fails validation is never labeled a successful full reproduction.
