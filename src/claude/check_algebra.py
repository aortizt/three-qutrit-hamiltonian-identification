"""Paper gate A: exact identities, witnesses, gate decomposition, prior-work sentence (Claude 2026-12-16)."""
import json, sys, itertools
from pathlib import Path
import numpy as np
from scipy.linalg import expm, logm
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qutrit_core import *

OUT = Path(__file__).resolve().parents[1] / 'results'; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261216)
res = {}

def rand_herm(n, scale=1.0):
    X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return scale * (X + X.conj().T) / 2

def H_full(H6, W):
    return V @ H6 @ V.conj().T + C @ W @ C.conj().T

# 1. exact angle identities (odd commutator, even double commutator) for random rho, H, alpha, t
err = 0
for trial in range(12):
    H = rand_herm(27); X = rand_herm(27); rho = X @ X.conj().T; rho /= np.trace(rho)
    m1, m2 = rng.integers(3, size=2); B = n_proj(m1, rng.integers(3)); A = n_proj(m2, rng.integers(3))
    a, t = rng.uniform(0.1, 3), rng.uniform(0.1, 3)
    Ut = expm(-1j * t * H); At = Ut.conj().T @ A @ Ut
    p = {s: np.trace(Ut @ expm(-1j * s * a * B) @ rho @ expm(1j * s * a * B) @ Ut.conj().T @ A).real for s in (1, -1)}
    p0 = np.trace(rho @ At).real
    odd = (p[1] - p[-1]) / (2 * np.sin(a)); odd_th = (1j * np.trace(rho @ (B @ At - At @ B))).real
    dc = B @ (B @ At - At @ B) - (B @ At - At @ B) @ B
    mean_th = p0 - (1 - np.cos(a)) * np.trace(rho @ dc).real
    err = max(err, abs(odd - odd_th), abs((p[1] + p[-1]) / 2 - mean_th))
res['angle_identities_max_err'] = err

# 1b. Dong-sentence check: which second-order pieces are separately accessible from projector kicks?
# p_s = Tr rho A + 2 Re(z_s Tr rho A B) + |z_s|^2 Tr rho B A B ; |z|^2 = -2 Re z  => features [1, Re z, Im z, |z|^2] have rank 3
alphas = np.linspace(0.05, 6.2, 40)
F = []
for a in alphas:
    for s in (1, -1):
        z = np.exp(-1j * s * a) - 1
        F.append([1, z.real, z.imag, abs(z) ** 2])
F = np.array(F)
res['kick_feature_rank_[1,Rez,Imz,|z|^2]'] = int(np.linalg.matrix_rank(F))
# explicit counterexample: two (rho,A,B,t) settings with equal double commutator but different Tr rho B A(t) B
# construct by direct search on random states: vary rho along direction keeping Tr rho A, Tr rho [B,A], Tr rho[B,[B,A]] fixed
H = rand_herm(27); t = 0.7; Ut = expm(-1j * t * H); A = n_proj(2, 0); B = n_proj(0, 0); At = Ut.conj().T @ A @ Ut
obs = [At, 1j * (B @ At - At @ B), B @ (B @ At - At @ B) - (B @ At - At @ B) @ B, np.eye(27)]
sand = B @ At @ B
# Hermitian perturbation D orthogonal (HS) to all observables in obs but not to sand
basisH = [m for m in herm_basis(27)]
def vec(M): return np.array([np.trace(M @ b).real for b in basisH])
Ob = np.array([vec(o) for o in obs]); sv = vec(sand)
Pn = np.eye(len(basisH)) - np.linalg.pinv(Ob) @ Ob
d = Pn @ sv; D = sum(c * b for c, b in zip(d, basisH))
psi0 = np.ones(27) / np.sqrt(27); rho0 = 0.5 * np.outer(psi0, psi0.conj()) + 0.5 * np.eye(27) / 27
eps = 0.5 * np.min(np.linalg.eigvalsh(rho0)) / np.linalg.norm(D, 2)
rho1 = rho0 + eps * D
res['dong_counterexample'] = {
    'min_eig_rho1': float(np.min(np.linalg.eigvalsh(rho1))),
    'delta_p_noKick': float(abs(np.trace((rho1 - rho0) @ obs[0]))),
    'delta_odd': float(abs(np.trace((rho1 - rho0) @ obs[1]))),
    'delta_doublecomm': float(abs(np.trace((rho1 - rho0) @ obs[2]))),
    'delta_Tr_rho_B_A_B': float(np.trace((rho1 - rho0) @ sand).real),
    'delta_Re_Tr_rho_B_A': float(np.trace((rho1 - rho0) @ (B @ At)).real)}

# 2. slope gap 2/3
B = n_proj(0, 0); A = n_proj(0, 1)
N0 = np.diag([w.count('0') for w in WORDS]).astype(float); D = 3 * (np.eye(27) - N0)
Pi = V @ V.conj().T
ket = np.zeros(27); ket[IDX['012']] = 1
gap = -(ket @ (B @ (D @ A - A @ D) - (D @ A - A @ D) @ B) @ ket).real
res['slope_gap'] = float(gap); res['D_Pi_zero'] = float(np.abs(D @ Pi).max())

# 3. exact pair gap and the H6=0 probabilities
def Wpm(sign):
    W = np.zeros((21, 21), complex); b = COMP.index('112'); d0 = COMP.index('111')
    W[d0, b] = sign * 1j; W[b, d0] = -sign * 1j
    return W
def pbar(H6, W, a, t, src=(0, 0), det=(2, 0)):
    Hf = H_full(H6, W); Ut = expm(-1j * t * Hf); Bm = n_proj(*src); Am = n_proj(*det)
    p = [np.abs(np.sqrt(np.vdot(Ut @ kick(a, s, Bm) @ ket, Am @ Ut @ kick(a, s, Bm) @ ket)))**2 for s in (1, -1)]
    p = [np.vdot(Ut @ kick(a, s, Bm) @ ket, Am @ Ut @ kick(a, s, Bm) @ ket).real for s in (1, -1)]
    return np.mean(p), (p[0] - p[1])
err = 0; odderr = 0
for trial in range(10):
    H6 = np.zeros((6, 6)) if trial == 0 else rand_herm(6)
    a, t = rng.uniform(0.1, 3), rng.uniform(0.1, 3)
    (m1, o1), (m2, o2) = pbar(H6, Wpm(1), a, t), pbar(H6, Wpm(-1), a, t)
    err = max(err, abs(m1 - m2 - 8 / 27 * np.sin(a / 2) ** 2 * np.sin(2 * t))); odderr = max(odderr, abs(o1 - o2))
res['pair_gap_max_err'] = err; res['pair_odd_diff_max'] = odderr
for a in (np.pi / 2, np.pi):
    pp, pm = pbar(np.zeros((6, 6)), Wpm(1), a, np.pi / 4)[0], pbar(np.zeros((6, 6)), Wpm(-1), a, np.pi / 4)[0]
    res[f'H6zero_p(W+),p(W-)_alpha={a:.4f}'] = [pp, pm, 1/3 + 4/27*np.sin(a/2)**2, 1/3 - 4/27*np.sin(a/2)**2]
res['gap_alpha0.04'] = 8 / 27 * np.sin(0.02) ** 2

# 4. even/odd closed forms (Eq. odd, even) at random coupled W, random anchor, all preparations/local pairs
err = 0
for trial in range(4):
    H6 = rand_herm(6); W = rand_herm(21, 0.7); a, t = rng.uniform(0.2, 3), rng.uniform(0.1, 2)
    Lt = expm(-1j * t * W) @ E; M, N = Lt[:18], Lt[18:]
    for (bm, bx), (am, ax) in itertools.product(LOCALS, LOCALS):
        Bm, Am = n_proj(bm, bx), n_proj(am, ax)
        ABB = FB.conj().T @ Am @ FB; G = FB.conj().T @ Am @ FD
        for v in PREPS[[0, 7, 20]]:
            u = expm(-1j * t * H6) @ v; w = FB.conj().T @ Bm @ V @ v; aa = FB.conj().T @ Am @ V @ u
            x = M @ w; d = N @ w
            Ut = expm(-1j * t * H_full(H6, W))
            p = [np.vdot(Ut @ kick(a, s, Bm) @ V @ v, Am @ Ut @ kick(a, s, Bm) @ V @ v).real for s in (1, -1)]
            q = 4 * np.sin(a / 2) ** 2
            err = max(err, abs((p[0] - p[1]) / (2 * np.sin(a)) - 2 * np.imag(np.vdot(aa, x))),
                      abs((np.mean(p) - 1 / 3) / q - (np.vdot(x, (ABB - np.eye(18) / 3) @ x).real - np.vdot(aa, x).real / 3 + 2 * np.vdot(x, G @ d).real)))
res['closed_form_odd_even_max_err'] = err

# 5. equal-marginal obstruction
def ptrace_keep(rho, keep):
    r = rho.reshape([3] * 6)
    traced = [k for k in range(3) if k not in keep]
    letters = 'abcdef'; ins = list('abc') + list('def')
    for k in traced: ins[3 + k] = ins[k]
    out = ''.join(ins[k] for k in keep) + ''.join(ins[3 + k] for k in keep)
    R = np.einsum(''.join(ins) + '->' + out, r)
    n = 3 ** len(keep); return R.reshape(n, n)
Hs = swap(0, 1) + 0.7 * swap(1, 2)
kp = np.zeros(27, complex); kp[IDX['012']] = 1; kp[IDX['120']] = 1j; kp /= np.sqrt(2)
km = np.zeros(27, complex); km[IDX['012']] = 1; km[IDX['120']] = -1j; km /= np.sqrt(2)
rp, rm = np.outer(kp, kp.conj()), np.outer(km, km.conj())
marg_eq = max(np.abs(ptrace_keep(rp - rm, keep)).max() for keep in [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)])
Dd = -1j * (Hs @ (rp - rm) - (rp - rm) @ Hs)
gaps = [float(np.linalg.norm(ptrace_keep(Dd, pair)) ** 2) for pair in [(1, 2), (0, 2), (0, 1)]]  # trace over 0,1,2
res['equal_marginal'] = {'max_marginal_diff_t0': float(marg_eq), 'sq_gaps_trace_over_0_1_2': gaps,
                         'pair_norm': float(np.sqrt(sum(gaps))), 'sqrt149_over_5': float(np.sqrt(149) / 5)}

# 6. Mori-Zwanzig identity numerically on a random linear generator
Gm = rng.normal(size=(8, 8)); P = np.diag([1, 1, 1, 0, 0, 0, 0, 0.]); Q = np.eye(8) - P
L, M_, R_, S_ = P @ Gm @ P, Q @ Gm @ Q, P @ Gm @ Q, Q @ Gm @ P
x0 = rng.normal(size=8); T = 1.3; ts = np.linspace(0, T, 2001)
pt = np.array([P @ expm(s * Gm) @ x0 for s in ts])
dp = P @ Gm @ expm(T * Gm) @ x0
integ = np.trapezoid(np.array([R_ @ expm((T - u) * M_) @ S_ @ pt[i] for i, u in enumerate(ts)]), ts, axis=0)
rhs = L @ pt[-1] + R_ @ expm(T * M_) @ Q @ x0 + integ
res['mori_zwanzig_residual'] = float(np.abs(dp - rhs).max())

# 7. ancilla-free gate decomposition  e^{-itW+-} = C0 G(+-t/3) X+ C1 G(-+t/3) X+ C1 G(-+t/3) X+ C1 G(+-2t/3)
def G_reg2(theta):
    g = np.eye(3); g[2, 2] = np.cos(theta); g[1, 2] = np.sin(theta); g[1, 1] = np.cos(theta); g[2, 1] = -np.sin(theta)
    return g
def controlled_on(reg, level, U):  # U acts on register 2
    M = np.zeros((27, 27), complex)
    for w in WORDS:
        if int(w[reg]) == level:
            col = np.zeros(27);
            for p in range(3):
                amp = U[p, int(w[2])]
                if amp != 0: M[IDX[w[:2] + str(p)], IDX[w]] += amp
        else:
            M[IDX[w], IDX[w]] = 1
    return M
Xp = np.zeros((27, 27))
for w in WORDS:
    w2 = w[0] + str((int(w[1]) + 1) % 3) + w[2] if w[0] == '1' else w
    Xp[IDX[w2], IDX[w]] = 1
dec = {}
for sign in (1, -1):
    for t in (0.37, np.pi / 4, 2.1):
        g = lambda th: G_reg2(th)
        U = (controlled_on(0, 1, g(sign * t / 3)) @ Xp @ controlled_on(1, 1, g(-sign * t / 3)) @ Xp @
             controlled_on(1, 1, g(-sign * t / 3)) @ Xp @ controlled_on(1, 1, g(sign * 2 * t / 3)))
        target = expm(-1j * t * H_full(np.zeros((6, 6)), Wpm(sign)))
        target_noH6 = C @ expm(-1j * t * Wpm(sign)) @ C.conj().T + V @ V.conj().T
        dec[f'sign{sign:+d}_t{t:.3f}'] = float(np.abs(U - target_noH6).max())
dec['ops_counted'] = '4 controlled rotations + 3 controlled increments = 7 two-qutrit gates'
res['gate_decomposition_max_err'] = dec

# 8. W_R one-time fiber: identical L_h, stays in band
h = 1.0; W0 = 2 * np.arctan(Rcomp()) / h
K = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); K = 0.05 * (K + K.conj().T)
Rm = np.eye(21, dtype=complex); Rm[18:, 18:] = expm(-1j * K)
UR = expm(-1j * h * W0) @ Rm
WR = 1j / h * logm(UR); WR = (WR + WR.conj().T) / 2
res['W_R_fiber'] = {'L_h_diff': float(np.abs((expm(-1j * h * WR) - expm(-1j * h * W0)) @ E).max()),
                    'h_norm_WR_over_pi': float(h * np.linalg.norm(WR, 2) / np.pi),
                    'W_R_minus_W0': float(np.linalg.norm(WR - W0))}

# 9. scalar gauge
H6 = rand_herm(6); W = rand_herm(21, 0.5); a, t = np.pi / 2, 0.8
def allp(H6, W):
    Ut = expm(-1j * t * H_full(H6, W))
    return np.array([[np.vdot(Ut @ kick(a, s, n_proj(*src)) @ V @ v, n_proj(*det) @ Ut @ kick(a, s, n_proj(*src)) @ V @ v).real
                      for s in (1, -1) for src in LOCALS[:3] for det in LOCALS[:3]] for v in PREPS[:8]])
p0 = allp(H6, W)
res['scalar_gauge'] = {'full_shift_maxdiff': float(np.abs(allp(H6 + 0.7 * np.eye(6), W + 0.7 * np.eye(21)) - p0).max()),
                       'W_only_shift_maxdiff': float(np.abs(allp(H6, W + 0.7 * np.eye(21)) - p0).max())}

# 10. over-rotation and five-SE counts
res['over_rotation_5pct'] = {'pi': float(np.sin(1.05 * np.pi / 2) ** 2 / np.sin(np.pi / 2) ** 2 - 1),
                             'pi/2': float(np.sin(1.05 * np.pi / 4) ** 2 / np.sin(np.pi / 4) ** 2 - 1)}
res['five_SE'] = {'N_pi/2_per_sign_per_model': int(np.ceil(25 / (4 * (4 / 27) ** 2))),
                  'n_pi_per_model': int(np.ceil(25 / (2 * (8 / 27) ** 2)))}

(OUT / 'check_algebra.json').write_text(json.dumps(res, indent=2, default=float))
print(json.dumps(res, indent=2, default=float))
