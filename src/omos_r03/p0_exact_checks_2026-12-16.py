#!/usr/bin/env python3
"""Exact P0 algebra checks in Q(omega, i) using sympy."""
import itertools, json
from pathlib import Path
import sympy as sp

I = sp.I
sqrt3 = sp.sqrt(3)
omega = sp.Rational(-1, 2) + I * sqrt3 / 2
assert sp.simplify(omega**2 + omega + 1) == 0

words = list(itertools.product(range(3), repeat=3))
ix = {w: j for j, w in enumerate(words)}
S = [j for j, w in enumerate(words) if len(set(w)) == 3]
Bidx = [j for j, w in enumerate(words) if len(set(w)) == 2]
Didx = [j for j, w in enumerate(words) if len(set(w)) == 1]
Q = Bidx + Didx
n = 27
def e(j):
    v = sp.zeros(n, 1); v[j] = 1; return v
V = sp.zeros(n, 6)
for col, j in enumerate(S): V[j, col] = 1
F_B = sp.zeros(n, 18)
for col, j in enumerate(Bidx): F_B[j, col] = 1
F_D = sp.zeros(n, 3)
for col, j in enumerate(Didx): F_D[j, col] = 1
Emat = sp.zeros(n, 18) # embedding B into full 27
for col, j in enumerate(Bidx): Emat[j, col] = 1

def local_op(m, x):
    # |f_x> = 3^-1/2 sum_p omega^{-p x}|p>
    f = sp.Matrix([omega**(-p*x) for p in range(3)]) / sqrt3
    P = sp.simplify(f * f.conjugate().T)
    mats = [sp.eye(3) for _ in range(3)]
    mats[m] = P
    return sp.kronecker_product(mats[0], mats[1], mats[2])

ops = {(m, x): local_op(m, x) for m in range(3) for x in range(2)}
# Simplify all entries
for k in ops:
    ops[k] = sp.simplify(ops[k])

# Basic projector identities
checks = {}
for key, P in ops.items():
    checks[f"projector_{key}"] = sp.simplify(P*P - P) == sp.zeros(n)
    checks[f"VdagPV=I/3_{key}"] = sp.simplify(V.conjugate().T * P * V - sp.eye(6)/3) == sp.zeros(6)
    checks[f"FDdagPFD=I/3_{key}"] = sp.simplify(F_D.conjugate().T * P * F_D - sp.eye(3)/3) == sp.zeros(3)
    checks[f"FDdagPV=0_{key}"] = sp.simplify(F_D.conjugate().T * P * V) == sp.zeros(3, 6)

# Slope gap: B=n0(0), A=n0(1), D=3(I-N0)
B = ops[(0, 0)]
A_slope = ops[(0, 1)]
# N0 counts zeros across all three registers
P0one = sp.diag(1, 0, 0)
N0 = sp.zeros(n, n)
for m in range(3):
    mats = [sp.eye(3) for _ in range(3)]; mats[m] = P0one
    N0 += sp.kronecker_product(mats[0], mats[1], mats[2])
D = 3 * (sp.eye(n) - N0)
checks["D Pi=0"] = sp.simplify(D * V) == sp.zeros(n, 6)
psi012 = e(ix[(0, 1, 2)])
comm = lambda X, Y: X*Y - Y*X
# -<psi|[B,[D,A]]|psi>
slope = sp.simplify(-(psi012.conjugate().T * (comm(B, comm(D, A_slope)) * psi012))[0])
checks["slope_2/3"] = sp.simplify(slope - sp.Rational(2, 3)) == 0
# Also <012|[B,[D,A]]|012> = -2/3
checks["commutator_-2/3"] = sp.simplify((psi012.conjugate().T * (comm(B, comm(D, A_slope)) * psi012))[0] + sp.Rational(2, 3)) == 0

# Bright projection identities for arbitrary normalized v: w = FB^dag B V v
# Check ||w||^2 = 2/9 for all six basis v (and hence all normalized v? It is quadratic constant on unit sphere because Vdag Bdag FB FBdag B V = Vdag B V - Vdag B V? derive)
w2basis = []
for j in range(6):
    v = sp.zeros(6, 1); v[j] = 1
    w = F_B.conjugate().T * B * V * v
    w2basis.append(sp.simplify((w.conjugate().T * w)[0]))
checks["w2_basis_all_2/9"] = all(sp.simplify(x - sp.Rational(2, 9)) == 0 for x in w2basis)
# Operator identity ensuring constant: FBdag B V Vdag Bdag FB = (2/9) I_18? Not globally on B, only on range B V? Check action from S.
# P_B = F_B F_B^dag; Vdag B P_B B V = Vdag B V - Vdag B FD FDdag B V. FDdag B V =? B maps S to S+B+D? Actually B V has D component? local op can change one digit of permutation: results have at most two distinct digits, so no D (all equal) because other two distinct. Thus FDdag B V=0; so Vdag B P_B B V=Vdag B V=I/3; subtract V^dag B V V^dag B V=1/9 I ->2/9 I.
checks["FDdagBV=0_B"] = sp.simplify(F_D.conjugate().T * B * V) == sp.zeros(3,6)
checks["VdagB_PB_BV_2/9"] = sp.simplify(V.conjugate().T * B * (F_B * F_B.conjugate().T) * B * V - sp.Rational(2,9)*sp.eye(6)) == sp.zeros(6)

# Exact finite-angle gap at W± for |012>, B=n0(0), A=n2(0)
A_gap = ops[(2, 0)]
# w = FBdag B V e_012
v6 = sp.zeros(6,1); v6[S.index(ix[(0,1,2)])] = 1
w = sp.simplify(F_B.conjugate().T * B * V * v6) # 18x1, entries 1/3 at 112,212
# A_BB and G
A_BB = sp.simplify(F_B.conjugate().T * A_gap * F_B)
G = sp.simplify(F_B.conjugate().T * A_gap * F_D)
# Construct W± only on b=112,d=111: as 27x27 full Q operator
b_idx = ix[(1,1,2)]; d_idx = ix[(1,1,1)]
ketb = e(b_idx); ketd = e(d_idx)
Wp = I * (ketd * ketb.conjugate().T - ketb * ketd.conjugate().T)
Wm = -Wp
# Check W+ matrix is Hermitian (real antisymmetric times i)
# For Heisenberg? e^{-it Wp} on span b,d: cos t I + sin t J where J=[[0,-1],[1,0]] in (b,d)
# Instead of symbolic exp, build e^{-itWp} exactly as cos t I + sin(t)*Jfull where Jfull = -i Wp? Check Wp = i J, -i t Wp = t J => exp = cos t I + sin t J.
t = sp.symbols('t', real=True)
Jp = -I * Wp # real matrix, J^2=-I on span
assert sp.simplify(Jp*Jp + (ketb*ketb.conjugate().T + ketd*ketd.conjugate().T)) == sp.zeros(n)
Up = sp.cos(t)*sp.eye(n) + sp.sin(t)*Jp + (sp.eye(n) - ketb*ketb.conjugate().T - ketd*ketd.conjugate().T)*0 # careful identity on other states: cos t I + sin t J works? On states orthogonal, J=0, gives cos t not 1. Need projector onto span.
Pspan = ketb*ketb.conjugate().T + ketd*ketd.conjugate().T
Up = sp.cos(t)*Pspan + sp.sin(t)*Jp + (sp.eye(n) - Pspan)
Um = sp.cos(t)*Pspan - sp.sin(t)*Jp + (sp.eye(n) - Pspan)
# Check Up = exp(-itWp) at formal level via derivative at 0 and ODE? verify Up*Wp relation; enough.
# L_t = exp(-itW±) E, so x±=FBdag Up E w, d±=FDdag Up E w
x_p = sp.simplify(F_B.conjugate().T * Up * Emat * w)
d_p = sp.simplify(F_D.conjugate().T * Up * Emat * w)
x_m = sp.simplify(F_B.conjugate().T * Um * Emat * w)
d_m = sp.simplify(F_D.conjugate().T * Um * Emat * w)
checks["M_t_same_for_Wpm"] = sp.simplify(x_p - x_m) == sp.zeros(18,1)
# a = FBdag A V u; u=e^{-itH6}v; gap cross term independent of a; compute mean diff from Eq even:
# For normalized states, pbar-1/3 = q*[x†(A_BB-I/3)x - 1/3 Re(a†x)+2Re(x†Gd)]
alpha = sp.symbols('alpha', real=True)
q = 4*sp.sin(alpha/2)**2
# Terms independent of d are same since x_p=x_m; d appears only in 2Re(x†Gd)
cross_diff = sp.simplify(2*sp.re(x_p.conjugate().T * G * d_p)[0] - 2*sp.re(x_m.conjugate().T * G * d_m)[0])
# sympy re may not simplify; compute directly since entries rational/trig
gap = sp.simplify(q * (2*sp.re(x_p.conjugate().T * G * d_p)[0] - 2*sp.re(x_m.conjugate().T * G * d_m)[0]))
expected = sp.Rational(8,27)*sp.sin(alpha/2)**2*sp.sin(2*t)
checks["gap_formula"] = sp.simplify(sp.expand_trig(gap - expected)) == 0
# numerical special points exact
checks["gap_pi/2_t_pi/4_4/27"] = sp.simplify(gap.subs({alpha: sp.pi/2, t: sp.pi/4}) - sp.Rational(4,27)) == 0

# Equal-marginal derivative gap
psi_p = (e(ix[(0,1,2)]) + I*e(ix[(1,2,0)]))/sp.sqrt(2)
psi_m = (e(ix[(0,1,2)]) - I*e(ix[(1,2,0)]))/sp.sqrt(2)
rho_diff = psi_p*psi_p.conjugate().T - psi_m*psi_m.conjugate().T
def swap_full(a,b):
    M = sp.zeros(n,n)
    for j,wd in enumerate(words):
        x=list(wd); x[a],x[b]=x[b],x[a]
        M[ix[tuple(x)], j] = 1
    return M
H_marg = swap_full(0,1) + sp.Rational(7,10)*swap_full(1,2)
der = sp.simplify(-I * comm(H_marg, rho_diff))
# partial trace over register m: reshape 27 as (3,3,3) with row-major lexicographic; trace over m
# compute manually: rho indices (a0,a1,a2),(b0,b1,b2); trace set a_m=b_m sum
gaps2 = []
for m in range(3):
    T = sp.zeros(9,9)
    other = [r for r in range(3) if r != m]
    for a_other in itertools.product(range(3), repeat=2):
        for b_other in itertools.product(range(3), repeat=2):
            i0=[0,0,0]; j0=[0,0,0]
            i0[other[0]], i0[other[1]] = a_other
            j0[other[0]], j0[other[1]] = b_other
            val = 0
            for c in range(3):
                i0[m]=c; j0[m]=c
                val += der[ix[tuple(i0)], ix[tuple(j0)]]
            # map other coords to 0..8
            ri = a_other[0]*3 + a_other[1]
            rj = b_other[0]*3 + b_other[1]
            T[ri, rj] = sp.simplify(val)
    frob2 = sp.simplify(sum(T[i,j]*sp.conjugate(T[i,j]) for i in range(9) for j in range(9)))
    gaps2.append(frob2)
checks["marginal_sq_gaps"] = [sp.simplify(g - x)==0 for g,x in zip(gaps2, [sp.Integer(2), sp.Rational(149,50), sp.Rational(49,50)])]

# Gauge example: H6=0, prep 012, source=detector=n0(0); W=c I_Q changes odd to first order.
B0 = ops[(0,0)]
# w = FBdag B V e012
w0 = sp.simplify(F_B.conjugate().T * B0 * V * v6)
# a = FBdag B V v6 (u=v6), same w0
a0 = w0
# x(c)=e^{-ict} w0 for W=c I_Q, odd chi=2 Im(a0† x)=2 Im(e^{-ict} ||w0||^2)
c = sp.symbols('c', real=True)
chi_c = 2 * sp.im(a0.conjugate().T * (sp.exp(-I*c) * w0))[0]
# Note t time; set general t
chi_ct = 2 * sp.im(a0.conjugate().T * (sp.exp(-I*c*t) * w0))[0]
checks["gauge_Wplus_cI_odd_nonconstant"] = sp.simplify(sp.diff(chi_ct, c).subs(c,0) + sp.Rational(4,9)*t) == 0

# Summarize
failed = [k for k,v in checks.items() if v is not True and v is not False and not all(v)]
# normalize list bools
failed = []
for k,v in checks.items():
    ok = all(v) if isinstance(v, list) else bool(v)
    if not ok: failed.append(k)
result = {
    "date": "2026-12-16",
    "checks": {k: (all(v) if isinstance(v, list) else bool(v)) for k,v in checks.items()},
    "failed": failed,
    "slope": str(slope),
    "gap_formula": str(sp.simplify(gap)),
    "marginal_squared_gaps": [str(sp.simplify(x)) for x in gaps2],
    "gauge_odd_derivative_at_c0": str(sp.simplify(sp.diff(chi_ct, c).subs(c,0))),
    "w0_norm_sq": str(sp.simplify((a0.conjugate().T*a0)[0])),
}
print(json.dumps(result, indent=2))
assert not failed
