#!/usr/bin/env python3
"""Independent reconstruction of the r03 modular Jacobians and minors.

This script does not import or execute the supplied exact_rank_certificate.py.
It explicitly builds all 441 Hermitian basis matrices and contracts g^T E_k w
through an outer-product matrix multiplication, at both algebraic embeddings
(i, omega) and (i -> -i, omega -> omega^2).
"""
import itertools, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "audit_input_2026-12-16" / "QEG_PRA_r03"

def inv(x, p): return pow(int(x) % p, -1, p)

def mat_inv_gauss(A, p):
    n = A.shape[0]
    M = np.concatenate([A.copy() % p, np.eye(n, dtype=np.int64)], axis=1) % p
    for col in range(n):
        piv = None
        for r in range(col, n):
            if M[r, col] % p:
                piv = r; break
        if piv is None:
            raise ZeroDivisionError(f"singular at col {col}")
        if piv != col:
            M[[col, piv]] = M[[piv, col]]
        pivot = int(M[col, col]); invp = inv(pivot, p)
        M[col] = (M[col] * invp) % p
        for r in range(n):
            if r == col: continue
            fac = int(M[r, col])
            if fac:
                M[r] = (M[r] - fac * M[col]) % p
    return M[:, n:] % p

def det_mod(A, p):
    """Determinant by Gaussian elimination in the exact row/column order."""
    M = np.array(A, dtype=np.int64, copy=True) % p
    n = M.shape[0]
    assert M.shape[1] == n
    det = 1
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if M[r, col] % p:
                pivot = r; break
        if pivot is None:
            return 0
        if pivot != col:
            M[[col, pivot]] = M[[pivot, col]]
            det = (-det) % p
        piv = int(M[col, col]); det = (det * piv) % p
        invp = inv(piv, p)
        if col + 1 < n:
            facs = (M[col + 1:, col] * invp) % p
            M[col + 1:, col:] = (M[col + 1:, col:] - facs[:, None] * M[col, col:]) % p
    return det % p

def rank_mod(A, p):
    M = np.array(A, dtype=np.int64, copy=True) % p
    rows, cols = M.shape
    r = 0
    pivots = []
    for c in range(cols):
        if r >= rows: break
        nz = np.flatnonzero(M[r:, c])
        if len(nz) == 0: continue
        piv = r + int(nz[0])
        if piv != r:
            M[[r, piv]] = M[[piv, r]]
        invp = inv(int(M[r, c]), p)
        M[r] = (M[r] * invp) % p
        if r + 1 < rows:
            facs = M[r + 1:, c] % p
            M[r + 1:, c:] = (M[r + 1:, c:] - facs[:, None] * M[r, c:]) % p
        pivots.append(c)
        r += 1
    return r, pivots

def build_hermitian_basis(p, iroot, n=21):
    basis = []
    for a in range(n):
        E = np.zeros((n, n), dtype=np.int64); E[a, a] = 1; basis.append(E)
    for a in range(n):
        for b in range(a + 1, n):
            E = np.zeros((n, n), dtype=np.int64); E[a, b] = E[b, a] = 1; basis.append(E)
    for a in range(n):
        for b in range(a + 1, n):
            E = np.zeros((n, n), dtype=np.int64); E[a, b] = iroot % p; E[b, a] = (-iroot) % p; basis.append(E)
    return basis

def local_ops(p, omega):
    inv3 = inv(3, p)
    ops = []
    for m in range(3):
        for x in range(2):
            P = np.empty((3, 3), dtype=np.int64)
            for a in range(3):
                for b in range(3):
                    P[a, b] = (pow(omega, (-a + b) * x % 3, p) * inv3) % p
            mats = [np.eye(3, dtype=np.int64) for _ in range(3)]
            mats[m] = P
            ops.append(np.kron(np.kron(mats[0], mats[1]), mats[2]) % p)
    return ops

def run_prime(p, save_prefix=None):
    t0 = time.time()
    if p == 1009:
        iroot, omega = 469, 374
    else:
        cert = json.loads((SRC / f"exact_rank_certificate_{p}.json").read_text())
        iroot, omega = int(cert["i_root"]), int(cert["omega_root"])
    assert (iroot * iroot + 1) % p == 0
    assert (omega * omega + omega + 1) % p == 0
    omegac = pow(omega, 2, p)
    iconj = (-iroot) % p
    assert (iconj * iconj + 1) % p == 0
    assert (omegac * omegac + omegac + 1) % p == 0

    words = list(itertools.product(range(3), repeat=3))
    ix = {w: j for j, w in enumerate(words)}
    S = [j for j, w in enumerate(words) if len(set(w)) == 3]
    Bidx = [j for j, w in enumerate(words) if len(set(w)) == 2]
    Didx = [j for j, w in enumerate(words) if len(set(w)) == 1]
    Q = Bidx + Didx
    assert (len(S), len(Bidx), len(Didx), len(Q)) == (6, 18, 3, 21)
    e = np.eye(27, dtype=np.int64); V = e[:, S]
    def swap(a, b):
        M = np.zeros((27, 27), dtype=np.int64)
        for j, w in enumerate(words):
            x = list(w); x[a], x[b] = x[b], x[a]
            M[ix[tuple(x)], j] = 1
        return M
    R6 = np.diag(np.array([0, 1, 4, 7, 11, 16], dtype=np.int64) * inv(5, p) % p) % p
    R6 = (R6 + V.T @ swap(0, 1) @ V + (7 * inv(10, p)) * (V.T @ swap(1, 2) @ V)
          + inv(5, p) * (V.T @ swap(0, 2) @ V)) % p
    assert np.array_equal(R6.T % p, R6)
    I6 = np.eye(6, dtype=np.int64)
    det_plus = det_mod((I6 + iroot * R6) % p, p)
    det_minus = det_mod((I6 - iroot * R6) % p, p)
    assert det_plus != 0 and det_minus != 0
    U = ((I6 - iroot * R6) @ mat_inv_gauss(I6 + iroot * R6, p)) % p
    Ubar = ((I6 + iroot * R6) @ mat_inv_gauss(I6 - iroot * R6, p)) % p
    assert np.array_equal((Ubar.T @ U) % p, I6)
    assert np.array_equal((U.T @ Ubar) % p, I6)

    ops = local_ops(p, omega)
    opsc = local_ops(p, omegac)
    assert all(np.array_equal(a.T % p, ac) for a, ac in zip(ops, opsc))
    # check projector identities
    for a in ops:
        assert np.array_equal((a @ a) % p, a)
    assert all(np.array_equal(a.T % p, ac) for a, ac in zip(ops, opsc))

    vs, vcs = [], []
    for j in range(6):
        vs.append(I6[j].copy()); vcs.append(I6[j].copy())
    for j, k in itertools.combinations(range(6), 2):
        vs.append((I6[j] + I6[k]) % p)
        vcs.append((I6[j] + I6[k]) % p)
        vs.append((I6[j] + iroot * I6[k]) % p)
        vcs.append((I6[j] + iconj * I6[k]) % p)
    assert len(vs) == 36 and len(vcs) == 36

    basis = build_hermitian_basis(p, iroot, 21)
    basisc = build_hermitian_basis(p, iconj, 21)
    Eflat = np.stack([E.reshape(-1) for E in basis], axis=0) % p
    Eflatc = np.stack([E.reshape(-1) for E in basisc], axis=0) % p
    assert Eflat.shape == (441, 441) and Eflatc.shape == (441, 441)

    settings = list(itertools.product(range(36), range(6), range(6)))
    assert len(settings) == 1296
    inv2 = inv(2, p); inv3 = inv(3, p)
    O = np.zeros((1296, 441), dtype=np.int64)
    E = np.zeros((1296, 441), dtype=np.int64)
    for si, (prep_i, src_i, det_i) in enumerate(settings):
        v = vs[prep_i]; vc = vcs[prep_i]
        u = (V @ U @ v) % p
        uc = (V @ Ubar @ vc) % p
        w = ((ops[src_i] @ V @ v)[Q]) % p
        wc = ((opsc[src_i] @ V @ vc)[Q]) % p
        dps = []
        for s in (1, -1):
            z = (-1 - s * iroot) % p
            zc = (-1 + s * iroot) % p  # sigma1(conj z)
            psi = ((1 + z * inv3) * u) % p
            psic = ((1 + zc * inv3) * uc) % p
            psi[Q] = (psi[Q] + z * w) % p
            psic[Q] = (psic[Q] + zc * wc) % p
            # c = z*(-i) * (conj(A psi))^T E_k w, evaluated at embedding sigma1
            g = (opsc[det_i] @ psic)[Q] % p
            x = (Eflat @ np.outer(g, w).reshape(-1)) % p
            c = ((-iroot * z) % p * x) % p
            # conjugate contribution = zc*(+i) * (A psi)^T E_k(conj i) * (conj w)
            gc = (ops[det_i] @ psi)[Q] % p
            xc = (Eflatc @ np.outer(gc, wc).reshape(-1)) % p
            cbar = ((iroot * zc) % p * xc) % p
            dps.append((c + cbar) % p)
        O[si] = ((dps[0] - dps[1]) * inv2) % p  # alpha=pi/2, sin alpha=1
        E[si] = ((dps[0] + dps[1]) * inv2) % p
    J = np.vstack([O, E]) % p

    res = {
        "prime": p, "i_root": iroot, "omega_root": omega,
        "i_conj": iconj, "omega_conj": omegac,
        "denominator_inverses": {str(d): inv(d, p) for d in (2, 3, 5, 10)},
        "det_I_plus_iR6": det_plus, "det_I_minus_iR6": det_minus,
        "unitary_check": True,
    }
    # ranks by independent elimination
    rO, pivO = rank_mod(O, p)
    rE, pivE = rank_mod(E, p)
    rJ, pivJ = rank_mod(J, p)
    res["independent_ranks"] = {"odd": rO, "mean": rE, "joint": rJ}
    res["independent_pivots_first20"] = {"odd": pivO[:20], "mean": pivE[:20], "joint": pivJ[:20]}
    # check supplied selected minors using our independently built matrices
    cert = json.loads((SRC / f"exact_rank_certificate_{p}.json").read_text())
    res["supplied_minor_check"] = {}
    for key, M in (("odd", O), ("mean", E), ("joint", J)):
        rows = cert[key]["rows"]; cols = cert[key]["columns"]
        assert len(rows) == len(cols) == cert[key]["rank"]
        assert len(set(rows)) == len(rows) and len(set(cols)) == len(cols)
        assert all(0 <= r < M.shape[0] for r in rows) and all(0 <= c < M.shape[1] for c in cols)
        sub = M[np.ix_(rows, cols)]
        d = det_mod(sub, p)
        res["supplied_minor_check"][key] = {
            "size": len(rows),
            "selected_rows": rows,
            "selected_columns": cols,
            "reported_det": cert[key]["determinant_mod_p"],
            "independent_det": d,
            "match": d == cert[key]["determinant_mod_p"],
        }
        assert d == cert[key]["determinant_mod_p"]
    # Also find and check an independent minor from our own pivots (first r pivot columns; first r rows after elimination correspond to row selection not recorded)
    # Save full matrices for optional hash-based audit if desired
    if save_prefix is not None:
        np.savez_compressed(save_prefix, odd=O, mean=E, joint=J)
        res["matrix_sha256"] = {
            "odd": __import__("hashlib").sha256(O.tobytes()).hexdigest(),
            "mean": __import__("hashlib").sha256(E.tobytes()).hexdigest(),
            "joint": __import__("hashlib").sha256(J.tobytes()).hexdigest(),
        }
    res["elapsed_s"] = time.time() - t0
    return res

if __name__ == "__main__":
    allres = {"date": "2026-12-16", "method": "independent explicit-basis contraction; supplied certificate code not imported"}
    for p in (1009, 1093):
        print(f"running p={p}...", flush=True)
        allres[str(p)] = run_prime(p, save_prefix=None)
        print(json.dumps(allres[str(p)], indent=2), flush=True)
    outp = Path(__file__).resolve().parent / "independent_certificate_results_2026-12-16.json"
    outp.write_text(json.dumps(allres, indent=2) + "\n")
    print("wrote", outp)
