# Scope of the supplied Lean evidence

OpenMath OS reported a Lean 4.33.1 build on 16 December 2026, commit `819816b2e0a3bf405af45ae5c7af2491d8f5bee6`, with Mathlib on the search path. The precise Mathlib revision was not recorded in the candidate. The three archived logs record those earlier checks. The repository curation checked the source hashes. It did not rebuild Lean.

- `OMOS_PRA_Algebra_2026-12-16.lean` covers a 3-by-3 slope witness, abstract observation-fiber and minimax statements, a conditional two-time identity and a determinant implication.
- `QEGKickAudit_2026_12_16.lean` covers projector-kick, angle, mean and trace algebra. The separate axioms file queries its dependencies.
- The logs contain the reported axiom sets and some linter warnings. These files do not formalize the full Jacobian construction, genericity argument, local or global recovery claims, or floating-point calculations.

For a separate replay in a compatible Lean/Mathlib environment use a fresh working folder. Start from the repository root. The commands assume Mathlib is already importable by `lean`.

```bash
mkdir -p runs
work=$(mktemp -d runs/lean.XXXXXXXX)
cp formal/*.lean "$work/"
cd "$work"
lean --version
lean OMOS_PRA_Algebra_2026-12-16.lean > algebra.log 2>&1
lean -o QEGKickAudit_2026_12_16.olean QEGKickAudit_2026_12_16.lean > kick.log 2>&1
LEAN_PATH=".:${LEAN_PATH:-}" lean QEGKickAuditAxioms_2026_12_16.lean > axioms.log 2>&1
```

Check each exit status and compare the named lemmas and dependencies with the original logs. A successful Python run says nothing about availability of the Lean toolchain.
