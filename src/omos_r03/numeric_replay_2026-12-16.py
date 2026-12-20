#!/usr/bin/env python3
"""Independent numerical replay of the r03 numerical claims (evidence only)."""
import itertools, json
from pathlib import Path
import numpy as np
from scipy.linalg import expm, svdvals, eigh

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "audit_input_2026-12-16" / "QEG_PRA_r03"
words = list(itertools.product(range(3), repeat=3)); ix = {w:i for i,w in enumerate(words)}
S = [i for i,w in enumerate(words) if len(set(w))==3]
Bidx = [i for i,w in enumerate(words) if len(set(w))==2]
Didx = [i for i,w in enumerate(words) if len(set(w))==1]
Q = Bidx + Didx
I27 = np.eye(27, dtype=complex)
V = I27[:, S]
def swap(a,b):
    M = np.zeros((27,27))
    for j,w in enumerate(words):
        x=list(w); x[a],x[b]=x[b],x[a]
        M[ix[tuple(x)], j]=1
    return M
def op(m,x):
    f = np.exp(-2j*np.pi*np.arange(3)*x/3)/np.sqrt(3)
    P = np.outer(f, f.conj())
    mats=[np.eye(3,dtype=complex) for _ in range(3)]; mats[m]=P
    return np.kron(np.kron(mats[0],mats[1]),mats[2])
ops=[op(m,x) for m in range(3) for x in range(2)]
H6 = np.diag(np.array([0,1,4,7,11,16])/5)
H6 = H6 + V.T @ (swap(0,1)+0.7*swap(1,2)+0.2*swap(0,2)) @ V
H6 = H6.real
# additive exact basis
vecs=[]
for j in range(6):
    v=np.zeros(6,complex); v[j]=1; vecs.append(v)
for j,k in itertools.combinations(range(6),2):
    v=np.zeros(6,complex); v[j]=1/np.sqrt(2); v[k]=1/np.sqrt(2); vecs.append(v)
    v=np.zeros(6,complex); v[j]=1/np.sqrt(2); v[k]=1j/np.sqrt(2); vecs.append(v)
# explicit Hermitian basis 21x21 normalized
basis=[]
for a in range(21):
    E=np.zeros((21,21),complex); E[a,a]=1; basis.append(E)
for a in range(21):
    for b in range(a+1,21):
        E=np.zeros((21,21),complex); E[a,b]=E[b,a]=1/np.sqrt(2); basis.append(E)
for a in range(21):
    for b in range(a+1,21):
        E=np.zeros((21,21),complex); E[a,b]=1j/np.sqrt(2); E[b,a]=-1j/np.sqrt(2); basis.append(E)
Eflat=np.stack([E.reshape(-1) for E in basis],axis=0)
def jac(t=0.137, alpha=np.pi/2, anchor=H6):
    U=expm(-1j*t*anchor)
    O=np.zeros((1296,441)); Emat=np.zeros((1296,441))
    idx=0
    for v in vecs:
        for B in ops:
            init=V@v; w=(B@init)[Q]; u=V@U@v
            gs=[]; zs=[]
            for s in (1,-1):
                z=np.exp(-1j*s*alpha)-1; zs.append(z)
                psi=(1+z/3)*u + z*I27[:,Q]@w
                g=(ops[0]@psi)[Q].conj() if False else None
                gs.append(psi)
            for A in ops:
                dps=[]
                for s,z,psi in zip((1,-1),zs,gs):
                    g=(A@psi)[Q].conj()
                    # contraction g^T E_k w = Eflat @ outer(g,w)
                    x=Eflat @ np.outer(g,w).reshape(-1)
                    # c=z*(-1j*t)*x ; derivative=2Re(c)
                    dps.append(2*np.real(z*(-1j*t)*x))
                # rows setting index order (v,B,A)
                O[idx]=(dps[0]-dps[1])/(2*np.sin(alpha))
                Emat[idx]=(dps[0]+dps[1])/2
                idx+=1
    return O,Emat
O,Emat=jac()
def spec(J):
    s=svdvals(J)
    ranks=[int(np.sum(s>s[0]*c)) for c in (1e-8,1e-10,1e-12)]
    r=ranks[1]
    return dict(ranks=ranks,max=float(s[0]),last=float(s[r-1]),next=float(s[r]))
out={'date':'2026-12-16','evidence_level':'numerical only (double precision SVD)','odd':spec(O),'mean':spec(Emat),'joint':spec(np.vstack([O,Emat]))}
# compare saved jacobian
z=np.load(SRC/'jacobian_r03.npz')
out['npz_shapes']={k:list(z[k].shape) for k in z.files}
out['max_diff_odd_vs_saved']=float(np.max(np.abs(O-z['odd'])))
out['max_diff_mean_vs_saved']=float(np.max(np.abs(Emat-z['mean'])))
out['anchor_diff_vs_saved']=float(np.max(np.abs(H6-z['anchor'])))
# Cayley anchor numerical
ev,R=eigh(H6)
Hc=(R*(2*np.arctan(ev)))@R.T
Oc,Ec=jac(t=1.0,anchor=Hc)
out['cayley_numerical']={'odd':spec(Oc),'mean':spec(Ec),'joint':spec(np.vstack([Oc,Ec]))}
print(json.dumps(out,indent=2))
