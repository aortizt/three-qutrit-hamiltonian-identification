"""Independent implementation of the r03 three-qutrit model (Claude, 2026-12-16).

Written from the manuscript definitions (Sec. III of QEG_PRA_manuscript_r03.tex),
NOT ported from verify_witness.py / exact_rank_certificate.py.

Conventions
-----------
* Word (r0,r1,r2) in {0,1,2}^3 has index 9*r0 + 3*r1 + r2 (lexicographic).
* Fourier ket on one register: f_x = 3^{-1/2} sum_p exp(-2 pi i p x/3) |p>.
* n_m(x) = |f_x><f_x| on register m, identity elsewhere (rank 9).
* Sector: the six permutations of 012 in lexicographic order.
* Complement ordering: bright words (exactly two distinct digits) in lexicographic
  order, then dark words 000,111,222.
* Kick U_s = exp(-i s alpha B) = I + z_s B, z_s = exp(-i s alpha) - 1.
* p_s = <psi_s|A|psi_s>, psi_s = exp(-i t H(W)) U_s V v.
"""
import itertools
import numpy as np
from scipy.linalg import expm

W3 = np.exp(2j * np.pi / 3)
WORDS = list(itertools.product(range(3), repeat=3))
IDX = {w: 9 * w[0] + 3 * w[1] + w[2] for w in WORDS}
SECTOR = sorted(w for w in WORDS if len(set(w)) == 3)
BRIGHT = sorted(w for w in WORDS if len(set(w)) == 2)
DARK = [(0, 0, 0), (1, 1, 1), (2, 2, 2)]
COMP = BRIGHT + DARK
assert len(SECTOR) == 6 and len(BRIGHT) == 18 and len(COMP) == 21


def embed(words):
    M = np.zeros((27, len(words)), complex)
    for j, w in enumerate(words):
        M[IDX[w], j] = 1
    return M


V = embed(SECTOR)          # 27 x 6
C = embed(COMP)            # 27 x 21 (bright first, then dark)
FB = embed(BRIGHT)
FD = embed(DARK)
PI = V @ V.conj().T
Q = np.eye(27) - PI


def fourier_ket(x):
    return np.array([np.exp(-2j * np.pi * p * x / 3) for p in range(3)]) / np.sqrt(3)


def local_op(op1, m):
    ops = [np.eye(3)] * 3
    ops[m] = op1
    return np.kron(np.kron(ops[0], ops[1]), ops[2])


def n_proj(m, x):
    f = fourier_ket(x)
    return local_op(np.outer(f, f.conj()), m)


def swap(i, j):
    S = np.zeros((27, 27))
    for w in WORDS:
        w2 = list(w)
        w2[i], w2[j] = w2[j], w2[i]
        S[IDX[tuple(w2)], IDX[w]] = 1
    return S


def anchor_R6():
    """Right-hand side of Eq. (anchor) as an exact-rational-valued float matrix."""
    return (np.diag([0, 1, 4, 7, 11, 16]) / 5
            + V.T @ (swap(0, 1) + 0.7 * swap(1, 2) + 0.2 * swap(0, 2)) @ V).astype(complex)


def H_full(H6, W):
    return V @ H6 @ V.conj().T + C @ W @ C.conj().T


def probs(H6, W, v, Bk, A, alpha, t):
    """Return (p_plus, p_minus) by full 27x27 exponentials."""
    U = expm(-1j * t * H_full(H6, W))
    out = []
    for s in (+1, -1):
        Us = expm(-1j * s * alpha * Bk)
        psi = U @ Us @ (V @ v)
        out.append(np.real(psi.conj() @ A @ psi))
    return out


# ---------- design: 36 preparations x 6 sources x 6 detectors ----------
def preparations():
    preps = []
    for j in range(6):
        e = np.zeros(6, complex); e[j] = 1; preps.append(("e%d" % j, e))
    for j, k in itertools.combinations(range(6), 2):
        e = np.zeros(6, complex); e[j] = 1; e[k] = 1
        preps.append(("e%d+e%d" % (j, k), e / np.sqrt(2)))
        e = np.zeros(6, complex); e[j] = 1; e[k] = 1j
        preps.append(("e%d+ie%d" % (j, k), e / np.sqrt(2)))
    return preps


LOCALS = [((m, x), n_proj(m, x)) for m in range(3) for x in (0, 1)]


def herm_basis(n=21):
    """Hilbert-Schmidt orthonormal Hermitian basis with labels and block tags."""
    basis, labels = [], []
    for j in range(n):
        E = np.zeros((n, n), complex); E[j, j] = 1
        basis.append(E); labels.append(("diag", j, j))
    for j, k in itertools.combinations(range(n), 2):
        E = np.zeros((n, n), complex); E[j, k] = E[k, j] = 1 / np.sqrt(2)
        basis.append(E); labels.append(("sym", j, k))
        E = np.zeros((n, n), complex); E[j, k] = -1j / np.sqrt(2); E[k, j] = 1j / np.sqrt(2)
        basis.append(E); labels.append(("asym", j, k))
    return basis, labels


def block_of(label, nb=18):
    _, j, k = label
    bj, bk = j < nb, k < nb
    if bj and bk:
        return "X"
    if not bj and not bk:
        return "Y"
    return "Z"


def jacobian_analytic(H6, alpha, t, preps=None):
    """d p_s / d W at W=0 via first-order Dyson term (derived independently):
    delta psi_s = -i t z_s Q dW Q B V v  (valid because H0 Q = 0, [H0,Q]=0)."""
    if preps is None:
        preps = preparations()
    basis, labels = herm_basis()
    Bfull = [C @ b @ C.conj().T for b in basis]          # 441 x (27x27)
    U0 = V @ expm(-1j * t * H6) @ V.conj().T + Q
    rows_p, rows_m, rlab = [], [], []
    for pl, v in preps:
        x0 = V @ v
        for sl, Bk in LOCALS:
            src = Q @ Bk @ x0
            for dl, A in LOCALS:
                for s, store in ((+1, rows_p), (-1, rows_m)):
                    z = np.exp(-1j * s * alpha) - 1
                    psi = U0 @ (x0 + z * Bk @ x0)
                    bra = psi.conj() @ A
                    store.append([2 * np.real(bra @ (z * (-1j * t) * (Bf @ src))) for Bf in Bfull])
                rlab.append((pl, sl, dl))
    Jp, Jm = np.array(rows_p), np.array(rows_m)
    return Jp, Jm, rlab, labels


def jacobian_analytic_fast(H6, alpha, t):
    """Vectorised version of jacobian_analytic (same formula)."""
    preps = preparations()
    basis, labels = herm_basis()
    Bst = np.array(basis)                                 # 441 x 21 x 21
    U0 = V @ expm(-1j * t * H6) @ V.conj().T + Q
    out = {+1: [], -1: []}
    for pl, v in preps:
        x0 = V @ v
        for sl, Bk in LOCALS:
            srcC = C.conj().T @ (Bk @ x0)                 # complement coords (Q B V v)
            dW_src = np.einsum('kij,j->ki', Bst, srcC)    # 441 x 21
            for dl, A in LOCALS:
                for s in (+1, -1):
                    z = np.exp(-1j * s * alpha) - 1
                    psi = U0 @ (x0 + z * Bk @ x0)
                    braC = (psi.conj() @ A) @ C          # 21
                    out[s].append(2 * np.real(z * (-1j * t) * (dW_src @ braC)))
    return np.array(out[+1]), np.array(out[-1]), labels
