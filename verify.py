"""Scientific acceptance tests and table rendering for the r06 manuscript snapshot."""
import hashlib
import json
import math

import numpy as np

from integrity import ROOT, FROZEN

REF = ROOT / "reference"
FR = ROOT / FROZEN
ENT = "r04_replay/ENT441_r01/results"
OM = "r04_replay/omos_replay"
DATE = "2026-12-16"
READOUT = ("odd", "mean", "joint")
RANKS = (324, 432, 432)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(f):
    return json.loads(f.read_text(encoding="utf-8"))


def compare(actual, expected, label="value", *, rtol=2e-7, atol=1e-12):
    """Compare a nested JSON result, with no tolerances for categorical or integer data."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), label + " keys")
        for k, v in expected.items():
            compare(actual[k], v, f"{label}.{k}", rtol=rtol, atol=atol)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), label + " length")
        for i, (x, y) in enumerate(zip(actual, expected)):
            compare(x, y, f"{label}[{i}]", rtol=rtol, atol=atol)
    elif isinstance(expected, float):
        ok = (type(actual) in (float, int) and math.isfinite(actual)
              and math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol))
        require(ok, f"{label}: got {actual}, expected {expected}")
    else:
        require(type(actual) is type(expected) and actual == expected,
                f"{label}: got {actual!r}, expected {expected!r}")


def arrays(fresh, saved, *, integer=False):
    errors = {}
    with np.load(fresh, allow_pickle=False) as x, np.load(saved, allow_pickle=False) as y:
        require(set(x.files) == set(y.files), f"{fresh.name} keys")
        for key in y.files:
            a, b = x[key], y[key]
            require(a.shape == b.shape and a.dtype.kind == b.dtype.kind, f"{fresh.name}/{key} layout")
            if integer:
                require(np.array_equal(a, b), f"{fresh.name}/{key} modular entries")
            else:
                np.testing.assert_allclose(a, b, atol=2e-12, rtol=1e-10, equal_nan=False)
            errors[key] = float(np.max(np.abs(a-b)))
    return errors


def table(lines, heading, header, rows):
    lines.extend(["", "## " + heading, "", "| " + " | ".join(header) + " |",
                  "| " + " | ".join(["---"] * len(header)) + " |"])
    for row in rows:
        lines.append("| " + " | ".join(map(str, row)) + " |")


def validate_exact(run, info, lines):
    other = read(run / "03_independent_minors" / OM / f"independent_certificate_results_{DATE}.json")
    old = read(REF / "omos_r03" / f"independent_certificate_results_{DATE}.json")
    zero = {}
    for p, dets in ((1009, [686, 901, 458]), (1093, [1081, 158, 596])):
        key = str(p)
        other[key].pop("elapsed_s")
        old[key].pop("elapsed_s")
        f = f"exact_rank_certificate_{p}.json"
        z = read(run / "02_minors" / f)
        compare(z, read(FR / f), f)
        reconstructed = read(ROOT / "history" / f"reconstructed_{p}.json")
        zero[p] = z
        for name, rank, det in zip(READOUT, RANKS, dets):
            c = z[name]
            require(c["rank"] == rank and c["verified_selected_minor"] == c["determinant_mod_p"] == det,
                    f"Table II {p} {name}")
            require(other[key]["supplied_minor_check"][name]["independent_det"] == det,
                    f"Table II independent minor {p} {name}")
            for field in ("rows", "columns", "rank", "determinant_mod_p"):
                require(c[field] == reconstructed[name][field], f"Reconstructed {name} {field} {p}")
        control = f"p2_exact_recovery_certificate_{p}_{DATE}.json"
        compare(read(run / "21_identity_control" / control), read(REF / "omos_r03" / control), control)
    compare(other, old, "Independent Table II")
    table(lines, "Table II · Zero completion, Cayley anchor",
          ["Readout", "Size", "mod 1009", "mod 1093"],
          [(k, zero[1009][k]["rank"], *(zero[p][k]["determinant_mod_p"] for p in (1009, 1093)))
           for k in READOUT])

    base = run / "05_coupled" / ENT
    exact = read(base / "exact_certificate.json")
    tri = read(run / "06_triangular" / ENT / "triangular_certificate.json")
    compare(exact, read(REF / "ent441/exact_certificate.json"), "Two-time certificate")
    compare(tri, read(REF / "ent441/triangular_certificate.json"), "Triangular certificates")
    operators = read(run / "07_operator_replay/r04_replay/results/independent_ENT441.json")
    compare(operators, read(REF / "audit/independent_ENT441.json"), "Operator replay")
    states = read(run / "11_state_replay/fresh_replay_results/independent_full_replay.json")
    compare(states, read(REF / "omos_r04/independent_full_replay.json"), "State replay")
    coupled, maps = [], []
    for index, (p, det, expected_maps) in enumerate(((1009, 340, [(365, 90), (940, 347)]),
                                                    (1093, 524, [(581, 815), (374, 869)]))):
        z, a, b = exact[index], operators[index], states[index]
        minor = z["two_time"]
        require(z["p"] == a["prime"] == b["p"] == p, "Prime order")
        require(minor["rank"] == 441 and minor["determinant_mod_p"] == a["det"] == b["det_two_time_minor"] == det,
                f"Two-time determinant {p}")
        require(a["matrix_sha256_matches"] and b["sha_matches_cert"], f"Jacobian hashes {p}")
        require(a["N_ranks_h_2h"] == [3, 3] and a["zero_anchor_ranks"] == [315, 403, 432],
                f"Block or exceptional ranks {p}")
        require(a["ENT441_rank_sequence"] == [423, 432, 423, 432, 432, 441], "Coupled ranks")
        require(b["n_rows_first"] == 432 and b["n_rows_second"] == 9, "Row composition")
        file = f"jacobian_mod_{p}.npz"
        info["matrix_max_abs_error"][file] = arrays(base / file, REF / "ent441" / file, integer=True)
        with np.load(base / file, allow_pickle=False) as npz:
            whole = np.vstack([npz["mean_h"], npz["mean_2h"]])
        digest = hashlib.sha256(whole.astype("<i8").tobytes()).hexdigest()
        require(whole.shape == (2592, 441) and digest == z["matrix_sha256"]
                == b["sha256_stacked_pi_mean_interleaved"], f"Full stacked digest {p}")
        coupled.append([p, *a["ENT441_rank_sequence"], a["det"]])
        for n in (1, 2):
            m = next(t for t in tri if t["p"] == p and t["time_multiple"] == n)
            d = (m["O"]["determinant_mod_p"], m["C"]["determinant_mod_p"])
            require((m["O"]["rank"], m["C"]["rank"]) == (648, 108)
                    and d == expected_maps[n-1] == tuple(a["triangular_dets_h_2h"][n-1])
                    == (b["triangular"][str(n)]["det_O"], b["triangular"][str(n)]["det_C"]),
                    f"Triangular maps {p}, {n}")
            maps.append([p, n, m["O"]["rank"], m["C"]["rank"], *d])
    table(lines, "Supplement §3 · Coupled witness",
          ["Prime", "Odd h", "Mean h", "Odd 2h", "Mean 2h", "Odd stack", "Mean stack", "det"], coupled)
    table(lines, "Supplement §4 · Conditional readout", ["Prime", "t/h", "Rank O", "Rank C", "det O", "det C"], maps)
    info["two_time_rank"] = exact[0]["two_time"]["rank"]
    info["two_time_determinants"] = {str(z["p"]): z["two_time"]["determinant_mod_p"] for z in exact}
    info["zero_anchor_ranks"] = operators[0]["zero_anchor_ranks"]
    info["selected_minors_checked"] = 6 + len(exact) + 2*len(tri)


def validate_lifts(run, info):
    independent = read(run / "10_kernel_replay/fresh_replay_results/verify_kernels_independent.json")
    compare(independent, read(REF / "omos_r04/verify_kernels_independent.json"), "Independent kernels")
    require("checked 1296 bad 0" in (run / "20_one_kernel/stdout.log").read_text(encoding="utf-8"),
            "Single kernel control")
    for typ, block, count in (("odd", "X", 9), ("mean", "XZ", 29)):
        src = read(REF / "kernels" / f"zero_anchor_{typ}_exact_kernels_{DATE}.json")
        expected = [{"free": v[f"free_local_{block}_column"],
                     "support": [[k, a, b, str(s)] for k, a, b, s in v["support"]]} for v in src]
        compare(read(run / "09_derive_kernels" / f"{typ}.json"), expected, f"Regenerated {typ} supports")
        test = independent[typ]
        require(test["vectors"] == test["rank_mod_1009"] == count and test["all_kernel_identities_zero"],
                f"{typ} kernel independence")
    info["regenerated_lifts"] = sum(x["vectors"] for x in independent.values())


def validate_synthetic(run, info, lines, noise):
    inverse = run / "12_inverse" / ENT
    file = "jacobian_hamiltonian_frechet.npz"
    info["matrix_max_abs_error"][file] = arrays(inverse / file, REF / "ent441" / file)
    truth = read(REF / "ent441/numerical_results.json")
    result = read(inverse / "numerical_results.json")
    compare(result, truth, "Recovery", rtol=2e-7, atol=1e-10)
    trials = result["runs"]
    require(len(trials) == 7 and trials[-1]["status"] == "RANK_DEFICIENT_K__REJECTED"
            and trials[-1]["W_error_op"] is None, "Decoupled inverse must reject")
    require(all(r["W_error_op"] < 1e-10 for r in trials[:-1:2]), "Noiseless recovery")
    require("DECOUPLED_NONIDENTIFIABLE" in read(ROOT / "history/initial_unguarded_negative_control.json")
            ["runs"][-1]["status"], "Historical negative control")
    info["zero_coupling"] = trials[-1]["status"]
    sv = result["frechet"][-1]
    lines.extend(["", f"Stacked Fréchet singular values range from {sv['s441']:.8g} to {sv['smax']:.8g}."])
    def fmt(number):
        return "rejected" if number is None else f"{number:.8g}"
    table(lines, "Supplement §5 · Sign-resolved synthetic inverse",
          ["Scale", "Shots per sign", "σ min K", "Hamiltonian error", "Held-out RMSE"],
          [[x["coupling_scale"], x["shots_per_setting_per_sign"] or "noiseless",
            fmt(x["sK"]), fmt(x["W_error_op"]), fmt(x["heldout_t_1p5_RMSE"])] for x in trials])
    design = read(run / "13_fisher_design/r04_replay/results/design_and_binomial.json")
    compare(design, read(REF / "audit/design_and_binomial.json"), "Design and binomial",
            rtol=2e-6, atol=1e-18)
    for x, y in zip(design["binomial"], noise["binomial_scans_all_n"].values()):
        require(x["all_smaller_n_rejected"] and [x["n"], x["k"]] == y["found_n_k"], "Binomial minimum")
    rows = design["design"]
    table(lines, "Supplement §6 · Uniform shots within each selected set",
          ["Design", "Rows", "Second time", "Rank", "Min eigenvalue", "Mean inverse"],
          [[key, v["settings"], v["second_time"], v["rank"], f"{v['E_min']:.8g}",
            f"{v['A_mean_inverse']:.8g}"] for key, v in rows.items()])
    extra = read(run / "17_spectra/claude/results/check_ranks_fisher.json")
    baseline = read(REF / "claude/check_ranks_fisher.json")
    compare(extra, baseline, "Independent spectra", rtol=2e-6, atol=1e-12)
    for key, x in rows.items():
        y = extra["fisher_design_two_time"]["full_2592" if key == "all_2592" else key]
        require(y["rank"] == x["rank"] == 441 and y["second_time"] == x["second_time"], key)
        compare(y["lambda_min"], x["E_min"], key, rtol=2e-6, atol=1e-18)
        compare(y["mean_inverse_eig"], x["A_mean_inverse"], key, rtol=2e-6)
    order = read(run / "18_ordering/claude/results/check_loewner.json")
    compare(order, read(REF / "claude/check_loewner.json"), "Fisher order")
    require(order["modular_pivot_rows_same_set"] and not order["modular_pivot_rows_identical_1009_1093"],
            "Expected the same pivot set in different orders")
    rep = read(run / "14_numeric_replay/result.json")
    compare(rep, read(REF / "omos_r03" / f"numeric_replay_{DATE}.out"), "Independent numerical replay")
    require(max(rep[k] for k in ("max_diff_odd_vs_saved", "max_diff_mean_vs_saved", "anchor_diff_vs_saved"))
            < 2e-12, "Saved r03 Jacobian")
    analytic = read(run / "19_analytic/fresh_replay_results/analytic_checks.json")
    require(len(analytic) == 18 and all(d["pass"] is True for d in analytic), "Analytic replay")
    expected = read(REF / "omos_r04/analytic_checks.json")
    require([x["name"] for x in analytic] == [x["name"] for x in expected], "Analytic check list")
    info["analytic_tests"] = len(analytic)
    info["fisher_min_ratios"] = [extra["fisher_XZ_t0.137"][k] for k in
                                  ("ratio_labeled_over_pooled_min", "ratio_labeled_over_pi_min")]


def evaluate(run, quick=False):
    info = {"matrix_max_abs_error": {}}
    lines = ["# " + ("Smoke checks" if quick else "Paper values from this Python run"),
             "", "The ranks in Table I are numerical. The final column varies with the linear algebra library."]
    witness = read(run / "01_witness/verification.json")
    compare(witness, read(FR / "verification.json"), "r03 witness")
    fp = "jacobian_r03.npz"
    info["matrix_max_abs_error"][fp] = arrays(run / "01_witness" / fp, FR / fp)
    for k, r in zip(READOUT, RANKS):
        require(witness[k]["ranks"] == [r]*3 and witness[k]["next"] < 1e-12, "Table I " + k)
    table(lines, "Table I · Exponential anchor",
          ["Readout", "Rank", "Last nonzero", "Next"],
          [(k, witness[k]["ranks"][1], f"{witness[k]['last']:.8g}", f"{witness[k]['next']:.3g}")
           for k in READOUT])
    symbolic = read(run / "04_operators/result.json")
    compare(symbolic, read(REF / "omos_r03" / f"p0_exact_checks_{DATE}.out"), "Symbolic checks")
    require(not symbolic["failed"] and all(symbolic["checks"].values()), "Symbolic identities")
    info["symbolic_checks"] = len(symbolic["checks"])
    kern = read(run / "08_kernels/r04_replay/results/zero_kernel_check.json")
    compare(kern, read(REF / "audit/zero_kernel_check.json"), "Operator kernels")
    info["verified_lifts"] = [kern[k]["independent_exact_kernel_vectors"] for k in ("odd", "mean")]
    require(info["verified_lifts"] == [9, 29], "Kernel counts")
    alg = read(run / "15_algebra/claude/results/check_algebra.json")
    compare(alg, read(REF / "claude/check_algebra.json"), "Independent algebra", atol=1e-10)
    require(alg["pair_gap_max_err"] < 1e-12 and alg["pair_odd_diff_max"] < 1e-12,
            "Equal odd records and finite-angle gap")
    if not quick:
        validate_exact(run, info, lines)
        validate_lifts(run, info)
    noise = read(run / "16_noise/claude/results/check_binomial_noise.json")
    compare(noise, read(REF / "claude/check_binomial_noise.json"), "Noise and binomial")
    scans = noise["binomial_scans_all_n"]
    require(noise["bracket_contains_Phi(-5)"] and
            all(d["match"] and not d["ambiguous_n_in_bracket"] for d in scans.values()),
            "Binomial thresholds")
    info["binomial_minima"] = [v["found_n_k"] for v in scans.values()]
    require(info["binomial_minima"] == [[385, 145], [91, 38], [523, 194], [104, 43]], "Table III")
    table(lines, "Table III · One-sided threshold tests",
          ["Case", "p0", "p1", "n", "k", "Size", "Power"],
          [[key, v["p0"], v["p1"], *v["found_n_k"], f"{v['size']:.7g}", f"{v['power']:.5f}"]
           for key, v in scans.items()])
    require(all(v["match"] for v in noise["tableIV"].values()), "Table IV")
    table(lines, "Table IV · Conditional visibility",
          ["Scenario", "η", "N at π/2", "n at π", "Total at π"],
          [[k, v["eta"], v["N_pi/2"], v["n_pi"], v["total_pi"]] for k, v in noise["tableIV"].items()])
    if not quick:
        validate_synthetic(run, info, lines, noise)
    table(lines, "Supplement §8 · Channel simulation",
          ["Parameters", "π/2 gap factor", "π gap factor", "Shift for W− at π"],
          [[key, f"{v['gap_pi/2_rel']:.7f}", f"{v['gap_pi_rel']:.7f}", f"{v['p(W-)_pi_shift']:.7f}"]
           for key, v in list(noise["nondepolarizing_sim"].items())[:2]])
    (run / "paper_values.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return info
