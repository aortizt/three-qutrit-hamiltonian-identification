# Three-qutrit Hamiltonian identification

Reproducibility software for Arturo Ortiz-Tapia’s *Hidden Hamiltonian information in finite-angle three-qutrit measurements: odd-response blindness and mean-probability recovery*.

**Software 1.0.0 · manuscript r06** · [MIT license](LICENSE) · [Attribution](NOTICE.md)

The [claim map](docs/CLAIMS.md) connects the paper to the generators, certificates and tests. [Recomputed tables](docs/PAPER_VALUES.md) give the values from the curation run.

The test case asks what information is lost when sign-resolved probabilities are reduced to their odd component. At the specified coupled witness the two-time mean Jacobian has rank 441. The rank result gives local recovery. The stronger uniqueness result uses joint sign-resolved data, full-rank conditions and the strict spectral band. The package uses exact algebra and synthetic calculations. No measurement data, private project directories, hardware account or external physics dataset are needed.

## Reproduce the calculations

Use the repository root. The tested interpreter was CPython 3.12.16 on x86-64 Linux. The four Python dependencies are pinned. Installation may require internet access. The computation itself is offline.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py --full
```

On Windows use `py -3.12 -m venv .venv` and `.venv\Scripts\python.exe` for the remaining commands. In Spyder select an interpreter with the listed dependencies, open the **root** [RUN_ALL_Spyder.py](RUN_ALL_Spyder.py) and press **F5**. The launcher runs the same full profile. The archived launchers inside the source tree write next to their inputs. Use the root launcher to protect the reference files.

| Command with the configured Python | What it checks |
| --- | --- |
| `python reproduce.py --verify-only` | File hashes and provenance. Uses only the standard library. |
| `python -m unittest discover -s tests -v` | Regression tests for comparison rules, damaged inputs and the failure control. |
| `python reproduce.py --quick` | Five smoke checks including the finite-angle witness, symbolic identities, kernels, binomial tests and channel calculations. |
| `python reproduce.py --full` | All 21 Python jobs, with regenerated Jacobians, selected minors, kernel supports, synthetic recovery and independent replays. |

Allow several minutes for a full run. The original exhaustive binomial scan in job 19 can take most of that time. Three jobs can run simultaneously. Use `--jobs 1` for a serial replay and `--output PATH` for an alternative results parent. Leave Python assertions enabled.

## Read the output

Each invocation creates a new directory under `runs/` with a UTC timestamp and a random suffix. The status in `summary.json` must be `PASS` with `profile` equal to `full` for the complete Python check. An incomplete run has no passing status. Compare `paper_values.md` with Tables I–IV and the supplement. Each numbered directory contains its own copied driver, necessary inputs, stdout log and outputs. The generator directories start without saved results. The Fisher calculation consumes the newly generated Fréchet arrays from job 12.

| Check | Expected result |
| --- | --- |
| Table I and the zero-completion Cayley calculation | Ranks 324, 432, 432 |
| Exceptional anchor | Ranks 315, 403, 432. Nine odd and 29 mean kernel vectors |
| Two-time mean | Rank 441. Determinants 340 mod 1009 and 524 mod 1093 |
| Joint triangular solves | Ranks 648 and 108 at both times |
| Binomial minima in table order | (385, 145), (91, 38), (523, 194), (104, 43) |
| Zero cross coupling | The inverse rejects the noiseless record |

The last, roundoff-level singular values in Table I can change with the numerical library. A different pivot list, failed identity or inconsistent determinant stops validation. Consult [the validation rules](docs/CLAIMS.md#validation-rules) before interpreting a discrepancy.

## Files and credit

- [Source map](docs/source_map.json) records the original r05 ZIP, hashes of the r06 TeX sources, and the previous path, origin, role and SHA-256 of each retained file.
- `returned_frozen_r03/` holds the seven unmodified scientific files and a renamed copy of the original 15-entry checksum list. This distribution omits eight historical editorial and administrative files. The root manifest covers the distributed tree.
- `src/` holds the paper-specific ENT441, OpenMath OS and Claude implementations, integration drivers and a new lift reconstruction. `reference/` contains frozen outputs and kernel inputs. `history/` isolates the older reconstructed minors and the failed unguarded inverse.
- [Lean notes](formal/README.md) describe the algebraic lemmas and the original build logs. The Python command does not run Lean or prove the analytic parts of the paper.
- [Provenance and rights](NOTICE.md) distinguishes the scientific contribution, prior methods and software assistance. [Maintenance](MAINTENANCE.md) explains how to test and archive future versions.

For a published release, cite the Zenodo DOI for the specific software version you used. For an untagged checkout, record the Git commit. [CITATION.cff](CITATION.cff) supplies the software metadata. Cite the paper separately.
