"""Paper gate B: independent floating-point replay of every rank/singular-value/Fisher number in r04
(Table I, the 43x / 11x Fisher sentence, H6=0 exceptional ranks, two-time witness ranks, stacked singular
values, sigma_min(K) at coupling scales, Fisher design table). Floating point only: the exact proof is the
modular certificate; this script tests the numbers the text quotes. (Claude 2026-12-16)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm, qr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qutrit_core import *

ROOT = Path(__file__).resolve().parents[1]
CERT = Path(sys.argv[1]) if len(sys.argv) > 1 else None   # optional path to inputs/exact_certificate.json
res = {}
basis = herm_basis(21)
def block(k):
    nz = np.argwhere(np.abs(basis[k]) > 0)[0]; j, l = nz
    return 'X' if (j < 18 and l < 18) else ('Y' if (j >= 18 and l >= 18) else 'Z')
blocks = np.array([block(k) for k in range(441)])
XZ = blocks != 'Y'

def fisher(J, p):
    A = J / np.sqrt(p * (1 - p))[:, None]
    ev = np.linalg.eigvalsh(A.T @ A / len(p))
    return ev

# ---- Table I: numerical exponential anchor H6 = R6, t = 0.137, alpha = pi/2
t = 0.137; Usec = expm(-1j * t * R6())
Jp, pp = jacobian_zero_completion(Usec, t, np.pi / 2, +1, basis)
Jm, pm = jacobian_zero_completion(Usec, t, np.pi / 2, -1, basis)
odd = (Jp - Jm) / (2 * np.sin(np.pi / 2)); mean = (Jp + Jm) / 2
tab = {}
for name, M in [('odd', odd), ('mean', mean), ('joint', np.vstack([odd, mean]))]:
    r, s = numrank(M); k = r[-1]
    tab[name] = {'ranks_1e-8_1e-10_1e-12': r, 'last_nonzero': float(s[k - 1]), 'next': float(s[k])}
res['tableI'] = tab
# Fisher on (X,Z): labeled pi/2 (p+ and p- rows), pooled-sign pi/2 mean, pi mean
Jpi, ppi = jacobian_zero_completion(Usec, t, np.pi, +1, basis)
ev_lab = fisher(np.vstack([Jp, Jm])[:, XZ], np.concatenate([pp, pm]))
ev_pool = fisher(mean[:, XZ], (pp + pm) / 2)
ev_pi = fisher(Jpi[:, XZ], ppi)
res['fisher_XZ_t0.137'] = {
    'lambda_min': {'labeled_pi/2': ev_lab[0], 'pooled_pi/2': ev_pool[0], 'pi': ev_pi[0]},
    'mean_log_eig': {'labeled_pi/2': float(np.mean(np.log(ev_lab))), 'pooled_pi/2': float(np.mean(np.log(ev_pool))), 'pi': float(np.mean(np.log(ev_pi)))},
    'ratio_labeled_over_pooled_min': float(ev_lab[0] / ev_pool[0]),
    'ratio_labeled_over_pi_min': float(ev_lab[0] / ev_pi[0]),
    'ratio_pi_over_pooled_min': float(ev_pi[0] / ev_pool[0]),
    'mean_pi_equals_2x_mean_pi/2': float(np.abs(Jpi - 2 * mean).max())}

# ---- exceptional anchor H6 = 0
J0p, _ = jacobian_zero_completion(np.eye(6), 1.0, np.pi / 2, +1, basis)
J0m, _ = jacobian_zero_completion(np.eye(6), 1.0, np.pi / 2, -1, basis)
o0, m0 = (J0p - J0m) / 2, (J0p + J0m) / 2
res['H6_zero_ranks_odd_mean_joint'] = [numrank(o0)[0], numrank(m0)[0], numrank(np.vstack([o0, m0]))[0]]

# ---- two-time coupled Cayley witness, h = 1
h = 1.0
lam, S = np.linalg.eigh(Rcomp()); W0 = (S * (2 * np.arctan(lam))) @ S.T
Uc = cayley(R6())
res['witness'] = {'h_normW_over_pi': float(np.linalg.norm(W0, 2) / np.pi),
                  'cayley_vs_expm': float(np.abs(expm(-1j * h * W0) - cayley(Rcomp())).max())}
J1, p1 = jacobian_hamiltonian(Uc, W0, h, 1, np.pi, +1, basis)
J2, p2 = jacobian_hamiltonian(Uc @ Uc, W0, h, 2, np.pi, +1, basis)
Jst = np.vstack([J1, J2]); pst = np.concatenate([p1, p2])
r1, _ = numrank(J1); r2, _ = numrank(J2); rs, ss = numrank(Jst)
res['two_time_mean_pi'] = {'rank_h': r1, 'rank_2h': r2, 'rank_stacked': rs,
                           'sigma_max': float(ss[0]), 'sigma_min': float(ss[440])}
# odd at pi/2
Jo = []
for n in (1, 2):
    Up = Uc if n == 1 else Uc @ Uc
    a, _ = jacobian_hamiltonian(Up, W0, h, n, np.pi / 2, +1, basis)
    b, _ = jacobian_hamiltonian(Up, W0, h, n, np.pi / 2, -1, basis)
    Jo.append((a - b) / 2)
res['two_time_odd_pi/2'] = {'rank_h': numrank(Jo[0])[0], 'rank_2h': numrank(Jo[1])[0], 'rank_stacked': numrank(np.vstack(Jo))[0]}
# N_h rank and sigma_min(K) for coupling scales (block of W scaled, as in the ENT441 script)
ks = {}
for sc in (1, .1, .01, 0):
    W = W0.copy(); W[18:, :18] *= sc; W[:18, 18:] *= sc
    L = expm(-1j * h * W) @ E; K = np.hstack([E, L])
    ks[str(sc)] = {'sigma_min_K': float(np.linalg.svd(K, compute_uv=False)[20]),
                   'sv_N_h': np.linalg.svd(L[18:], compute_uv=False).tolist()}
res['K_conditioning'] = ks

# ---- Fisher design table (pi kick, two times)
A = Jst / np.sqrt(pst * (1 - pst))[:, None]
def summarize(rows):
    s = np.linalg.svd(A[rows] / np.sqrt(len(rows)), compute_uv=False); e = s ** 2
    return {'rows': int(len(rows)), 'second_time': int(np.sum(np.asarray(rows) >= 1296)),
            'rank': int(np.sum(s > 1e-12 * s[0])), 'lambda_min': float(e[-1]), 'mean_inverse_eig': float(np.mean(1 / e))}
design = {'full_2592': summarize(np.arange(2592))}
if CERT is not None:
    cert = json.loads(CERT.read_text())
    for c in cert:
        design[f"modular_{c['p']}"] = summarize(np.array(c['two_time']['rows']))
_, _, perm1 = qr(A[:1296].T, pivoting=True, mode='economic'); r1q = perm1[:432]
_, _, vh = np.linalg.svd(A[r1q]); Nsp = vh[432:].T
_, _, perm2 = qr((A[1296:] @ Nsp).T, pivoting=True, mode='economic')
design['qr_432_plus_9'] = summarize(np.r_[r1q, 1296 + perm2[:9]])
_, _, pall = qr(A.T, pivoting=True, mode='economic')
design['qr_unrestricted_441'] = summarize(pall[:441])
res['fisher_design_two_time'] = design
res['probability_range_two_time'] = [float(pst.min()), float(pst.max())]

(ROOT / 'results').mkdir(exist_ok=True)
(ROOT / 'results' / 'check_ranks_fisher.json').write_text(json.dumps(res, indent=2, default=float))
print(json.dumps(res, indent=2, default=float))
