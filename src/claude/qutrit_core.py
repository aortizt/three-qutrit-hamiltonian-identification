"""Independent three-qutrit model for the r04 paper-gate audit (Claude, 2026-12-16).

Written from the manuscript text only. Does not import any ENT441/OMOS/r03 code.
Conventions follow the manuscript:
  * words lexicographic over {0,1,2}^3, register 0 is the leftmost digit
  * sector = permutations of 012 (lexicographic), bright = exactly two distinct digits,
    dark = 000,111,222; complement order = bright (lex) then dark
  * Fourier ket |f_x> = 3^{-1/2} sum_p exp(-2 pi i p x/3) |p>; n_m(x) = projector on register m
  * preparations: 6 basis vectors, then for each lex pair j<k: (e_j+e_k)/sqrt2, (e_j+i e_k)/sqrt2
  * settings ordered (preparation, source, detector); source/detector = (register m, x) with m in 0..2, x in 0..1
"""
import itertools
import numpy as np

WORDS = [''.join(w) for w in itertools.product('012', repeat=3)]
IDX = {w: i for i, w in enumerate(WORDS)}
SECTOR = [w for w in WORDS if sorted(w) == ['0', '1', '2']]
BRIGHT = [w for w in WORDS if len(set(w)) == 2]
DARK = ['000', '111', '222']
COMP = BRIGHT + DARK
assert len(SECTOR) == 6 and len(BRIGHT) == 18 and len(COMP) == 21

def embed(words):
    M = np.zeros((27, len(words)), complex)
    for j, w in enumerate(words):
        M[IDX[w], j] = 1
    return M

V = embed(SECTOR); FB = embed(BRIGHT); FD = embed(DARK); C = embed(COMP)
E = np.zeros((21, 18), complex); E[:18, :18] = np.eye(18)
OMEGA = np.exp(2j * np.pi / 3)

def fourier_ket(x):
    return np.array([np.exp(-2j * np.pi * p * x / 3) for p in range(3)]) / np.sqrt(3)

def local(op, m):
    mats = [np.eye(3, dtype=complex)] * 3
    mats = list(mats); mats[m] = op
    return np.kron(np.kron(mats[0], mats[1]), mats[2])

def n_proj(m, x):
    f = fourier_ket(x)
    return local(np.outer(f, f.conj()), m)

def swap(i, j):
    S = np.zeros((27, 27))
    for w in WORDS:
        l = list(w); l[i], l[j] = l[j], l[i]
        S[IDX[''.join(l)], IDX[w]] = 1
    return S

def preparations():
    P = [np.eye(6, dtype=complex)[k] for k in range(6)]
    for j, k in itertools.combinations(range(6), 2):
        e = np.eye(6, dtype=complex)
        P.append((e[j] + e[k]) / np.sqrt(2)); P.append((e[j] + 1j * e[k]) / np.sqrt(2))
    return np.array(P)

PREPS = preparations()
LOCALS = [(m, x) for m in range(3) for x in (0, 1)]
PROJ = [n_proj(m, x) for (m, x) in LOCALS]

def R6():
    return (np.diag([0, 1, 4, 7, 11, 16]) / 5 +
            V.conj().T @ (swap(0, 1) + 0.7 * swap(1, 2) + 0.2 * swap(0, 2)) @ V).real

def Rcomp():
    R = np.zeros((21, 21))
    for j in range(21):
        for k in range(21):
            R[j, k] = ((17 * (min(j, k) + 1) + 31 * (max(j, k) + 1) + 7 * (j + 1) * (k + 1)) % 23 - 11) / 40
    return R

def cayley(R):
    n = R.shape[0]
    return (np.eye(n) - 1j * R) @ np.linalg.inv(np.eye(n) + 1j * R)

def herm_basis(n):
    """Hilbert-Schmidt orthonormal Hermitian basis: diagonals, then for j<k sym, antisym (interleaved)."""
    B = []
    for j in range(n):
        M = np.zeros((n, n), complex); M[j, j] = 1; B.append(M)
    for j, k in itertools.combinations(range(n), 2):
        M = np.zeros((n, n), complex); M[j, k] = M[k, j] = 1 / np.sqrt(2); B.append(M)
        M = np.zeros((n, n), complex); M[j, k] = -1j / np.sqrt(2); M[k, j] = 1j / np.sqrt(2); B.append(M)
    return np.array(B)

def full_U(Usec, Ucomp):
    return V @ Usec @ V.conj().T + C @ Ucomp @ C.conj().T

def kick(alpha, s, Bm):
    return np.eye(27) + (np.exp(-1j * s * alpha) - 1) * Bm

def states_and_probs(Usec, Ucomp, alpha, s):
    """Return psi[prep, src, 27] and probs[prep, src, det]."""
    U = full_U(Usec, Ucomp)
    psi = np.empty((36, 6, 27), complex)
    for b, Bm in enumerate(PROJ):
        K = U @ kick(alpha, s, Bm) @ V
        psi[:, b, :] = (K @ PREPS.T).T
    probs = np.einsum('pbi,dij,pbj->pbd', psi.conj(), np.array(PROJ), psi).real
    return psi, probs

def frechet_coeffs(W, h, n):
    """Eigen data and divided differences for d/dW exp(-i n h W)."""
    lam, S = np.linalg.eigh(W)
    f = np.exp(-1j * n * h * lam)
    L1, L2 = np.meshgrid(lam, lam, indexing='ij')
    F1, F2 = np.meshgrid(f, f, indexing='ij')
    with np.errstate(divide='ignore', invalid='ignore'):
        G = (F1 - F2) / (L1 - L2)
    diag = np.abs(L1 - L2) < 1e-12
    G[diag] = (-1j * n * h * F1)[diag]
    return S, G

def jacobian_hamiltonian(Usec, W, h, n, alpha, s, basis):
    """d p / d W (Hamiltonian coordinates, orthonormal basis) at time n*h. Returns rows [36*6*6, 441]."""
    Ucomp = __import__('scipy.linalg', fromlist=['expm']).expm(-1j * n * h * W)
    psi, probs = states_and_probs(Usec, Ucomp, alpha, s)
    S, G = frechet_coeffs(W, h, n)
    rows = []
    Bt = np.einsum('ij,bjk,kl->bil', S.conj().T, basis, S)  # basis in eigenframe, [441,21,21]
    dU = np.einsum('ij,bjk,kl->bil', S, G[None] * Bt, S.conj().T)  # d Ucomp along each basis dir
    J = np.empty((36, 6, 6, len(basis)))
    for b, Bm in enumerate(PROJ):
        q = C.conj().T @ kick(alpha, s, Bm) @ V @ PREPS.T  # [21, 36]
        dpsi = np.einsum('ij,ajk,kp->api', C, dU, q)  # [441, 36, 27]
        for d, A in enumerate(PROJ):
            Apsi = (A @ psi[:, b, :].T)  # [27,36]
            J[:, b, d, :] = 2 * np.real(np.einsum('ip,api->pa', Apsi.conj(), dpsi))
    return J.reshape(-1, len(basis)), probs.reshape(-1)

def jacobian_zero_completion(Usec, t, alpha, s, basis):
    """At W=0 the complement propagator is I and d/dW exp(-itW) = -it dW exactly."""
    psi, probs = states_and_probs(Usec, np.eye(21), alpha, s)
    J = np.empty((36, 6, 6, len(basis)))
    for b, Bm in enumerate(PROJ):
        q = C.conj().T @ kick(alpha, s, Bm) @ V @ PREPS.T
        dpsi = np.einsum('ij,ajk,kp->api', C, -1j * t * basis, q)
        for d, A in enumerate(PROJ):
            Apsi = A @ psi[:, b, :].T
            J[:, b, d, :] = 2 * np.real(np.einsum('ip,api->pa', Apsi.conj(), dpsi))
    return J.reshape(-1, len(basis)), probs.reshape(-1)

def numrank(M, rels=(1e-8, 1e-10, 1e-12)):
    s = np.linalg.svd(M, compute_uv=False)
    return [int(np.sum(s > r * s[0])) for r in rels], s
