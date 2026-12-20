# Provenance, attribution and rights

Arturo Ortiz-Tapia directed the study and is the sole author named in the r06 manuscript. Its contribution is the particular three-qutrit ambiguity, the model-specific rank witnesses and the conditional sign-resolved recovery construction. Quantum system identification, nonlinear response, phase cycling, finite-field rank certification, the inverse function theorem, Fréchet derivatives, Fisher information and pivoted QR have their own histories. The paper’s literature discussion and bibliography give the scientific context. The implementation does not confer authorship of those methods.

## Software lineage

| Material | Attribution and purpose |
| --- | --- |
| Recovered r03 | Project code recovered through OpenMath OS. The seven scientific files match the original manifest. Recovery and authorship are separate facts. |
| ENT441 | The earlier integration adapted Claude’s finite-field implementation for the two-time tangent calculation and used the Claude model in the Fréchet and inverse calculations. Source headers are preserved. |
| OpenMath OS | The r03 and r04 audits supplied exact, numerical and Lean checks. The audit identifiers recorded in the paper are smxqdun0g and smxqla6de. The three r04 Python files are the portable copies in the r05 candidate. |
| Claude | The December 16 r04 audit supplied a separate implementation of the model, algebra, spectra, Fisher, channel and binomial checks. The manuscript records Claude Opus 5.5 as reported by the audit. |
| Project integration | The r04 operator replay uses OpenMath OS basis and arithmetic helpers. Its design comparison uses the ENT441 numerical model. These dependencies are explicit in the code. |
| Repository curation | ChatGPT/Codex assisted with selection, isolated execution, regression tests, output comparisons, documentation and a new way to regenerate the supplied kernel supports. The reconstruction uses the earlier operator Jacobian and the coefficient conventions in the supplied witnesses. |

The manuscript discloses ChatGPT, Claude and OpenMath OS assistance. Distinct implementations provide computational cross-checks. They do not constitute outside peer review. Earlier model identifiers were only partially recorded. The software package makes no independent priority or hardware claim.

## License and source notices

The repository carries the [MIT license](LICENSE) selected by the maintainer for the project software. The license file retains the original copyright line using the GitHub handle `aortizt`. The software citation lists the researcher’s name and ORCID.

Retain the authorship and source notices in the historical files. Third-party material remains subject to its applicable terms. The [source map](docs/source_map.json) identifies the imported files and their checksums. The Python dependencies, Lean and Mathlib are external packages with their own terms and are installed separately.
