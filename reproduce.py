"""Isolated replay of the three-qutrit paper. No network access is needed after setup."""
import argparse
import concurrent.futures
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from integrity import ROOT, FROZEN, check_release

R = "r04_replay"
OM = R + "/omos_replay"
ENT = R + "/ENT441_r01"
OLD = R + "/audit_input_2026-12-16/QEG_PRA_r03"
GATE = "omos_r04_gate"
EXACT = R + "/inputs/exact_certificate.json"
TRI = R + "/inputs/triangular_certificate.json"
REF = ROOT / "reference"
FR = ROOT / FROZEN
DATE = "2026-12-16"
INDEP = f"independent_modular_certificate_{DATE}.py"
KERNELS = [f"zero_anchor_{key}_{DATE}.json" for key in
           ("odd_exact_kernels", "mean_exact_kernels", "exact_ranks")]
QUICK = ("01_witness", "04_operators", "08_kernels", "15_algebra", "16_noise")
FULL = ("01_witness", "02_minors", "03_independent_minors", "04_operators",
        "05_coupled", "06_triangular", "07_operator_replay", "08_kernels",
        "09_derive_kernels", "10_kernel_replay", "11_state_replay", "12_inverse",
        "13_fisher_design", "14_numeric_replay", "15_algebra", "16_noise",
        "17_spectra", "18_ordering", "19_analytic", "20_one_kernel", "21_identity_control")
# Only the design calculation depends on a freshly generated NPZ. Each independent
# verifier consumes the frozen index lists, and the producers regenerate them separately.
DEPENDENCIES = {"13_fisher_design": "12_inverse"}


def run_job(name, run):
    folder = run / name
    folder.mkdir()
    log = folder / "stdout.log"
    start = time.monotonic()
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("PYTHONPATH", None)
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")

    def put(src, dst):
        target = folder / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)

    def source(group, file, dest):
        put(ROOT / "src" / group / file, dest + "/" + file)

    def execute(script, *args):
        with log.open("ab") as out:
            subprocess.run([sys.executable, "-u", script, *args],
                           stdin=subprocess.DEVNULL, cwd=folder, stdout=out,
                           stderr=subprocess.STDOUT, env=env, check=True)

    def numerical():
        for fn in ["RUN_ENT441_Numerical_Spyder.py", "claude_qutrit_model.py"]:
            source("ent441", fn, ENT)

    def operator():
        source("audit", "VERIFY_INDEPENDENT_Spyder.py", R)
        source("omos_r03", INDEP, OM)
        (folder / R / "results").mkdir(exist_ok=True)

    def frozen_minors():
        put(REF / "ent441/exact_certificate.json", EXACT)
        put(REF / "ent441/triangular_certificate.json", TRI)

    num = int(name[:2])
    print(f"Running {name}", flush=True)
    if num == 1:
        put(FR / "verify_witness.py", "verify_witness.py")
        execute("verify_witness.py")
    elif num == 2:
        put(FR / "exact_rank_certificate.py", "exact_rank_certificate.py")
        for p in ("1009", "1093"):
            execute("exact_rank_certificate.py", p)
    elif num in (3, 4, 14, 20, 21):
        base = {3: "independent_modular_certificate", 4: "p0_exact_checks",
                14: "numeric_replay", 20: "zero_anchor_exact_kernel",
                21: "p2_exact_recovery_certificate"}[num]
        file = f"{base}_{DATE}.py"
        source("omos_r03", file, OM)
        if num == 3:
            for p in (1009, 1093):
                f = f"exact_rank_certificate_{p}.json"
                put(FR / f, OLD + "/" + f)
        elif num == 14:
            put(FR / "jacobian_r03.npz", OLD + "/jacobian_r03.npz")
        if num == 21:
            for p in ("1009", "1093"):
                execute(OM + "/" + file, p)
        else:
            execute(OM + "/" + file)
        if num in (4, 14):
            json.loads(log.read_text(encoding="utf-8"))
            shutil.copyfile(log, folder / "result.json")
    elif num in (5, 6):
        file = "RUN_ENT441_Spyder.py"
        source("ent441", file, ENT)
        if num == 6:
            file = "RUN_ENT441_Triangular_Spyder.py"
            source("ent441", file, ENT)
        execute(ENT + "/" + file)
    elif num in (7, 8, 9):
        operator()
        if num == 7:
            frozen_minors()
            execute(R + "/VERIFY_INDEPENDENT_Spyder.py")
        elif num == 8:
            for f in KERNELS:
                put(REF / "kernels" / f, OM + "/" + f)
            file = "VERIFY_ZERO_KERNELS_Spyder.py"
            source("audit", file, R)
            execute(R + "/" + file)
        else:
            put(ROOT / "src/derive_kernels.py", R + "/derive_kernels.py")
            execute(R + "/derive_kernels.py")
    elif num in (10, 11, 19):
        file = {10: "verify_kernels_independent", 11: "independent_full_replay",
                19: "analytic_checks"}[num] + ".py"
        source("omos_r04", file, GATE)
        (folder / "fresh_replay_results").mkdir()
        if num == 10:
            for f in KERNELS[:2]:
                put(REF / "kernels" / f, OM + "/" + f)
        elif num == 11:
            frozen_minors()
        execute(GATE + "/" + file)
    elif num == 12:
        numerical()
        execute(ENT + "/RUN_ENT441_Numerical_Spyder.py")
    elif num == 13:
        numerical()
        file = "RUN_DESIGN_AUDIT_Spyder.py"
        source("audit", file, R)
        (folder / R / "results").mkdir(exist_ok=True)
        f = ENT + "/results/jacobian_hamiltonian_frechet.npz"
        put(run / "12_inverse" / f, f)
        put(REF / "ent441/exact_certificate.json", EXACT)
        execute(R + "/" + file)
    elif num in (15, 16, 17, 18):
        file = {15: "check_algebra", 16: "check_binomial_noise",
                17: "check_ranks_fisher", 18: "check_loewner"}[num] + ".py"
        source("claude", "qutrit_core.py", "claude/code")
        source("claude", file, "claude/code")
        (folder / "claude/results").mkdir()
        args = []
        if num in (17, 18):
            put(REF / "ent441/exact_certificate.json", EXACT)
            args = [EXACT]
        execute("claude/code/" + file, *args)
    else:
        raise ValueError(name)
    elapsed = round(time.monotonic() - start, 2)
    print(f"Computed {name} in {elapsed} s", flush=True)
    return elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Five smoke checks, no two-time proof")
    mode.add_argument("--full", action="store_true", help="Complete Python replay (default)")
    mode.add_argument("--verify-only", action="store_true", help="Verify file integrity only")
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "runs", help="Parent of a new run folder")
    opts = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE. Scientific scripts use assertions.")
    frozen = check_release()
    print("Integrity checks passed", frozen, flush=True)
    if opts.verify_only:
        return
    from verify import evaluate
    jobs = QUICK if opts.quick else FULL
    start = time.monotonic()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = opts.output.resolve() / (stamp + "_" + uuid.uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    print("Run directory", run, flush=True)
    record = {"profile": "quick" if opts.quick else "full", "integrity": frozen,
              "python": platform.python_version(), "system": platform.system(),
              "architecture": platform.machine(), "jobs": opts.jobs, "status": "INCOMPLETE",
              "wall_seconds_by_job": {}, "errors": {}}

    def save():
        (run / "summary.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    save()
    try:
        record["packages"] = {k: version(k) for k in ("numpy", "scipy", "mpmath", "sympy")}
        # Start the longest checks first. No concurrent writes to the same job.
        order = [j for j in (FULL[18], FULL[16], FULL[11]) if j in jobs]
        order += [j for j in jobs if j not in order and j not in DEPENDENCIES]
        with concurrent.futures.ThreadPoolExecutor(max_workers=opts.jobs) as pool:
            pending = {pool.submit(run_job, j, run): j for j in order}
            while pending:
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    name = pending.pop(future)
                    try:
                        record["wall_seconds_by_job"][name] = future.result()
                    except Exception as exc:
                        record["errors"][name] = str(exc)
                        print(f"FAILED {name}. Inspect {name}/stdout.log", flush=True)
                    for child, parent in DEPENDENCIES.items():
                        if name == parent and child in jobs:
                            if name in record["errors"]:
                                record["errors"][child] = f"Blocked by {name}"
                            else:
                                pending[pool.submit(run_job, child, run)] = child
                    save()
        if record["errors"] or set(record["wall_seconds_by_job"]) != set(jobs):
            raise RuntimeError("Incomplete computation. See summary.json and individual logs.")
        record["validation"] = evaluate(run, quick=opts.quick)
        if check_release() != frozen:
            raise ValueError("The input snapshot changed during the run")
        record["status"] = "PASS"
    except Exception as exc:
        record["status"] = "FAIL"
        record["errors"]["replay"] = str(exc)
        raise
    finally:
        record["total_wall_seconds"] = round(time.monotonic() - start, 2)
        save()
    print("PASS", record["profile"], "Python replay.", run / "summary.json", flush=True)


if __name__ == "__main__":
    main()
