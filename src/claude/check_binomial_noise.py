"""Paper gate C: (i) exhaustive exact binomial minimum-n scans for Table III with a rigorous Phi(-5) bracket,
(ii) Table IV visibility scenarios, (iii) independent density-matrix re-simulation of the non-depolarizing
noise sentence ("3% amplitude damping and dephasing per gate ... pi/2 gap grows by 10%, p(W-) at pi shifts by 0.020").
Integer arithmetic only for (i). (Claude 2026-12-16)"""
import json, sys, math
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import mpmath as mp
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qutrit_core import *

ROOT = Path(__file__).resolve().parents[1]
res = {}

# ---------- (i) Phi(-5) bracket: high precision + independent rational series bound
mp.mp.dps = 50
alpha_hp = mp.erfc(5 / mp.sqrt(2)) / 2
LO, HI = F('0.00000028665157187'), F('0.00000028665157189')
res['Phi(-5)_50digits'] = mp.nstr(alpha_hp, 30)
res['bracket_contains_Phi(-5)'] = bool(mp.mpf(LO.numerator) / LO.denominator < alpha_hp < mp.mpf(HI.numerator) / HI.denominator)

def tail(n, k, p):
    """exact P(K>=k), K~Bin(n,p), as Fraction"""
    a, b = p.numerator, p.denominator
    if k <= 0: return F(1)
    if k > n: return F(0)
    s = sum(math.comb(n, j) * a ** j * (b - a) ** (n - j) for j in range(k, n + 1))
    return F(s, b ** n)

def kmin(n, p0):
    """smallest k with P_p0(K>=k) <= Phi(-5); classified robustly using the bracket.
    returns (k, ambiguous_flag)"""
    a, b = p0.numerator, p0.denominator
    terms = [math.comb(n, j) * a ** j * (b - a) ** (n - j) for j in range(n + 1)]
    den = b ** n; s = 0; ambiguous = False
    for k in range(n, -1, -1):
        s_new = s + terms[k]                      # tail at k
        # tail(k) <= alpha ?
        if s_new * LO.denominator <= LO.numerator * den: s = s_new; continue    # surely <= alpha
        if s_new * HI.denominator > HI.numerator * den: return k + 1, ambiguous  # surely > alpha
        ambiguous = True; s = s_new  # inside bracket -> cannot decide
    return 0, ambiguous

designs = [('pi/2', F(7, 27), F(11, 27), 385, 145), ('pi', F(5, 27), F(13, 27), 91, 38),
           ('pi/2,bound', F(7, 27) + F(1, 100), F(11, 27) - F(1, 100), 523, 194),
           ('pi,bound', F(5, 27) + F(1, 100), F(13, 27) - F(1, 100), 104, 43)]
scan = {}
for name, p0, p1, Nclaim, Kclaim in designs:
    first = None; amb = []; feasible_after = []
    for n in range(1, Nclaim + 61):
        k, a = kmin(n, p0)
        if a: amb.append(n)
        ok = tail(n, k, p1) >= F(9, 10)
        if ok and first is None: first = (n, k)
        if first is not None and n > first[0] and not ok: feasible_after.append(n)
    n0, k0 = first
    scan[name] = {'p0': str(p0), 'p1': str(p1), 'claimed_n_k': [Nclaim, Kclaim], 'found_n_k': [n0, k0],
                  'match': (n0, k0) == (Nclaim, Kclaim), 'ambiguous_n_in_bracket': amb,
                  'size': float(tail(n0, k0, p0)), 'power': float(tail(n0, k0, p1)),
                  'infeasible_n_above_minimum_within_+60': feasible_after}
res['binomial_scans_all_n'] = scan

# ---------- (ii) Table IV
def eta(e1, e2, r, T1, T2, tau, t=np.pi / 4):
    vt = 1.0 if tau == 0 else np.exp(-tau * t * (1 / T1 + 1 / T2))
    return (1 - 2 * r) * (1 - e1) ** 12 * (1 - e2) ** 4 * vt
tab = {}
for name, pars, claim in [('Ideal', (0, 0, 0, np.inf, np.inf, 0), (1, 285, 143, 286)),
                          ('Optimistic', (.001, .005, .01, 50, 30, 1), (.910149, 344, 172, 344)),
                          ('Moderate', (.005, .02, .03, 30, 20, 1), (.764689, 487, 244, 488)),
                          ('Stress', (.01, .05, .05, 20, 10, 2), (.513371, 1081, 541, 1082))]:
    e = eta(*pars)
    N = math.ceil(25 / (4 * (e * 4 / 27) ** 2)); n = math.ceil(25 / (2 * (e * 8 / 27) ** 2))
    tab[name] = {'eta': round(e, 6), 'N_pi/2': N, 'n_pi': n, 'total_pi': 2 * n, 'claimed': claim,
                 'match': (round(e, 6) == claim[0] or abs(e - claim[0]) < 5e-7) and (N, n, 2 * n) == claim[1:]}
res['tableIV'] = tab
res['calibration_shots_0.01_halfwidth'] = {'5sigma_worstcase_var': math.ceil((5 * 0.5 / 0.01) ** 2),
                                           '2sigma_p0.26': math.ceil((2 * math.sqrt(0.26 * 0.74) / 0.01) ** 2)}

# ---------- (iii) density-matrix simulation of the 7-gate circuit (independent re-implementation)
ket012 = np.zeros(27, complex); ket012[IDX['012']] = 1
def G2(theta):
    g = np.eye(3, dtype=complex); g[2, 2] = g[1, 1] = np.cos(theta); g[1, 2] = np.sin(theta); g[2, 1] = -np.sin(theta); return g
def ctrl_rot(reg, theta):
    M = np.zeros((27, 27), complex); g = G2(theta)
    for w in WORDS:
        if w[reg] == '1':
            for p in range(3):
                if g[p, int(w[2])] != 0: M[IDX[w[:2] + str(p)], IDX[w]] += g[p, int(w[2])]
        else: M[IDX[w], IDX[w]] = 1
    return M
Xp = np.zeros((27, 27), complex)
for w in WORDS:
    Xp[IDX[w[0] + str((int(w[1]) + 1) % 3) + w[2] if w[0] == '1' else w], IDX[w]] = 1
def circuit(t, sign):  # time order: rightmost operator first in the manuscript product
    return [(ctrl_rot(1, sign * 2 * t / 3), (1, 2)), (Xp, (0, 1)), (ctrl_rot(1, -sign * t / 3), (1, 2)), (Xp, (0, 1)),
            (ctrl_rot(1, -sign * t / 3), (1, 2)), (Xp, (0, 1)), (ctrl_rot(0, sign * t / 3), (0, 2))]
def chan(rho, m, g1, g2, phi):
    K0 = np.diag([1, np.sqrt(1 - g1), np.sqrt(1 - g2)]).astype(complex)
    K1 = np.zeros((3, 3), complex); K1[0, 1] = np.sqrt(g1); K2 = np.zeros((3, 3), complex); K2[1, 2] = np.sqrt(g2)
    out = sum(local(K, m) @ rho @ local(K, m).conj().T for K in (K0, K1, K2))
    dig = np.array([w[m] for w in WORDS]); mask = np.where(dig[:, None] == dig[None, :], 1.0, 1 - phi)
    return out * mask
def run(alpha, sign, s, g1, g2, phi):
    rho = np.outer(ket012, ket012.conj())
    K = kick(alpha, s, n_proj(0, 0)); rho = K @ rho @ K.conj().T; rho = chan(rho, 0, g1, g2, phi)
    for U, regs in circuit(np.pi / 4, sign):
        rho = U @ rho @ U.conj().T
        for m in regs: rho = chan(rho, m, g1, g2, phi)
    return float(np.trace(n_proj(2, 0) @ rho).real)
sim = {}
for label, (g1, g2, phi) in {'g1=g2=phi=0.03': (.03, .03, .03), 'g1=0.03,g2=0.06,phi=0.03 (r03 model)': (.03, .06, .03),
                             'g1=0.03,g2=0.06,phi=0': (.03, .06, 0), 'g=0,phi=0.03': (0, 0, .03)}.items():
    p2 = [np.mean([run(np.pi / 2, sg, s, g1, g2, phi) for s in (1, -1)]) for sg in (1, -1)]
    pp = [run(np.pi, sg, 1, g1, g2, phi) for sg in (1, -1)]
    sim[label] = {'gap_pi/2_rel': (p2[0] - p2[1]) / (4 / 27), 'gap_pi_rel': (pp[0] - pp[1]) / (8 / 27),
                  'p(W-)_pi_shift': pp[1] - 5 / 27, 'p(W+)_pi_shift': pp[0] - 13 / 27}
res['nondepolarizing_sim'] = sim

(ROOT / 'results').mkdir(exist_ok=True)
(ROOT / 'results' / 'check_binomial_noise.json').write_text(json.dumps(res, indent=2, default=float))
print(json.dumps(res, indent=2, default=float))
