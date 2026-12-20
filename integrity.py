"""Release checks. Regeneration reads the staged Git snapshot and needs explicit review."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
INDEX = "SHA256SUMS"
FROZEN = "returned_frozen_r03"


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def manifest(f):
    records = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        path = PurePosixPath(name)
        if (name in records or not name or path.is_absolute() or ".." in path.parts
                or "\\" in name or len(digest) != 64 or ":" in name):
            raise ValueError(f"Invalid manifest entry {name!r}")
        records[name] = digest
    if not records:
        raise ValueError("Empty manifest")
    return records


def check_sources():
    m = json.loads((ROOT / "docs/source_map.json").read_text(encoding="utf-8"))
    for name, meta in m["files"].items():
        if sha(ROOT / name) != meta["sha256"]:
            raise ValueError(f"Source differs from the historical deposit candidate: {name}")
    old = manifest(ROOT / FROZEN / "SHA256SUMS.original.txt")
    keep = [Path(k).name for k in m["files"] if k.startswith(FROZEN + "/")
            and not k.endswith("SHA256SUMS.original.txt")]
    if len(old) != 15 or len(keep) != 7:
        raise ValueError("Unexpected r03 provenance set")
    for name in keep:
        if sha(ROOT / FROZEN / name) != old[name]:
            raise ValueError(f"Frozen r03 mismatch: {name}")
    return len(m["files"])


def check_release():
    entries = manifest(ROOT / INDEX)
    for name, digest in entries.items():
        f = ROOT / name
        if not f.is_file() or f.is_symlink() or sha(f) != digest:
            raise ValueError(f"Missing or changed release file: {name}")
    n = check_sources()
    return {"release_files_checked": len(entries), "original_files_checked": n,
            "r03_computational_files": 7, "manifest_sha256": sha(ROOT / INDEX)}


def refresh():
    """Hash tracked, staged files only. Do not silently add untracked files."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)
    if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != ROOT:
        raise ValueError("Initialize the repository at this directory")
    check_sources()
    entries = []
    for name in sorted(git("ls-files", "-z").decode().split("\0")):
        if name in ("", INDEX):
            continue
        path = ROOT / name
        if (path.is_symlink() or not path.is_file() or name.startswith(("runs/", ".venv/"))
                or any(c in name for c in "\r\n:\\")):
            raise ValueError(f"Review staged path {name!r}")
        digest = hashlib.sha256(git("show", ":" + name)).hexdigest()
        if digest != sha(path):
            raise ValueError(f"Staged and working copies differ: {name}")
        entries.append(f"{digest}  {name}\n")
    if not entries:
        raise ValueError("No files staged")
    (ROOT / INDEX).write_bytes("".join(entries).encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-from-index", action="store_true",
                        help="Maintainers only. Rebuild the manifest from the reviewed Git index.")
    if parser.parse_args().refresh_from_index:
        refresh()
    print(json.dumps(check_release(), indent=2))
