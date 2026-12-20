# Maintaining the software and preserving the paper release

Develop changes on a branch and review them before merging. Use a separate tag for each archived release. Never move the paper’s tag. Describe whether a change affects a result, an exact certificate or only the interface.

## Verify a checkout

From the directory that contains `reproduce.py`, run the following before making changes.

```bash
python reproduce.py --verify-only
```

The manifest covers every distributed file except itself, including `.gitattributes` and `.gitignore`. To check for unexpected tracked files in a Git checkout on Linux, compare the file lists. A clean comparison produces no output.

```bash
diff -u <(cut -c67- SHA256SUMS | LC_ALL=C sort) <(git ls-files | grep -vx SHA256SUMS | LC_ALL=C sort)
```

## Prepare a change

Keep paper drafts, private correspondence, full research archives, local run folders, credentials and machine-specific environments outside the tracked set. Review the staged paths. The source map fixes the historical bytes. Put improvements in new code and retain the original under its cited path. If a new paper changes a baseline, keep a separately identified baseline and revise the validation criteria with an explanation.

For a change, stage only reviewed files. Review license coverage, version in `CITATION.cff`, title and status in the README, and the release notes. Keep the original notices and check the reuse terms of any new material.

```bash
git diff --cached --stat
python integrity.py --refresh-from-index
git add SHA256SUMS
python -m unittest discover -s tests -v
python reproduce.py --full
git diff --cached --stat
```

The refresh command hashes the Git index, excluding the root manifest. It requires identical working and staged bytes. It is for reviewed updates, never a repair for a failed download. The ordinary verifier checks listed files. Use `git status --short` to inspect additional files.

## Release review

1. Compare all four main tables and supplemental calculations against the current manuscript. Inspect rejected controls and any variability in QR selections or random draws. Record the software environment and failure logs for discrepancies.
2. Check distribution rights for each component. Check that the software version in the README and CITATION.cff matches the intended tag apart from its leading v. Make a local commit with the reviewed changes. Archive that commit and reproduce from a fresh extraction before public release.
3. Create the paper release tag, for example `v1.0.0`, only after approval. Archive a single canonical version through [Zenodo’s release integration](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/) or a separate manual deposit. If using integration, enable the repository before publishing the release. See [version management](https://help.zenodo.org/docs/deposit/manage-versions/).
4. Download the deposited version. Confirm files, license, metadata, hashes and tests. Cite its **version DOI** in the paper’s references and link that reference from Data Availability. The [APS guidance](https://journals.aps.org/authors/data-availability-statements) describes the citation requirement.
5. For later fixes use a new commit, tag and archive version. Keep the paper’s cited version accessible. Record corrections affecting a published result in the release notes and assess their implications for the manuscript.

The Python replay runs on demand. The repository contains no scheduled jobs.

## Change record

- **1.0.0**. Included the repository’s MIT license, project URL and versioned software citation. Updated the documentation and release manifest. All scientific scripts, data, formal sources and reference results match the first release candidate byte for byte.

- **1.0.0-rc.1, 19 December 2026**. Selected the r06 paper evidence from the December 17 r05 research-code candidate. Added isolated execution, validation, provenance, a kernel reconstruction and generated comparison tables. Excluded editorial copies, failed intermediate script variants, unrelated research branches and generated Lean binaries. Retained the documented negative control.
