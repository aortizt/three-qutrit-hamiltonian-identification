"""Exact modular certificates for recovery of L_t from odd/mean records.

No floating point.  The retained propagator is the rational Cayley matrix
U=(I-iR)(I+iR)^(-1), t=1.  Preparation superpositions are unnormalized;
this only multiplies each measurement row by a nonzero constant.
J_M maps arbitrary complex M (real+imaginary entries) to the odd record.
J_N maps arbitrary complex N to the dark cross term in the mean record,
given M=I.  Nonzero minors prove characteristic-zero column ranks.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
P=int(sys.argv[1]) if len(sys.argv)>1 else 1009
I=next(x for x in range(1,P) if x*x%P==P-1)
OM=next(x for x in range(2,P) if (x*x+x+1)%P==0)
assert I*I%P==P-1 and (OM*OM+OM+1)%P==0

def inv(x): return pow(int(x)%P,-1,P)
def matinv(a):
    a=np.c_[a.copy()%P,np.eye(a.shape[0],dtype=np.int64)]; n=a.shape[0]
    for k in range(n):
        p=next(r for r in range(k,n) if a[r,k])
        a[[k,p]]=a[[p,k]]
        a[k]=a[k]*inv(a[k,k])%P
        c=a[:,k].copy();c[k]=0
        a=(a-c[:,None]*a[k])%P
    return a[:,n:]
words=list(itertools.product(range(3),repeat=3)); ix={w:i for i,w in enumerate(words)}
S=[j for j,w in enumerate(words) if len(set(w))==3]
Bi=[j for j,w in enumerate(words) if len(set(w))==2]
Di=[j for j,w in enumerate(words) if len(set(w))==1]
e=np.eye(27,dtype=np.int64); V=e[:,S]; FB=e[:,Bi]; FD=e[:,Di]
def swap(a,b):
    M=np.zeros((27,27),dtype=np.int64)
    for j,word in enumerate(words):
        z=list(word);z[a],z[b]=z[b],z[a];M[ix[tuple(z)],j]=1
    return V.T@M@V%P
R=(np.diag([0,1,4,7,11,16])*inv(5)+swap(0,1)+7*inv(10)*swap(1,2)+inv(5)*swap(0,2))%P
Id=np.eye(6,dtype=np.int64)
U=(Id-I*R)@matinv(Id+I*R)%P
Ub=(Id+I*R)@matinv(Id-I*R)%P
assert np.array_equal(Ub.T@U%P,Id)
def ops(om):
    out=[]
    for m in range(3):
        for x in range(2):
            pr=np.array([[pow(om,(b-a)*x%3,P)*inv(3)%P for b in range(3)] for a in range(3)],dtype=np.int64)
            fs=[np.eye(3,dtype=np.int64)]*3;fs[m]=pr
            out.append(np.kron(np.kron(*fs[:2]),fs[2])%P)
    return out
A=ops(OM); Ac=ops(OM*OM%P)
vs=[]; vc=[]
for j in range(6):vs.append(Id[j]);vc.append(Id[j])
for j,k in itertools.combinations(range(6),2):
    for c,cc in [(1,1),(I,-I)]:
        vs.append((Id[j]+c*Id[k])%P);vc.append((Id[j]+cc*Id[k])%P)
settings=list(itertools.product(range(36),range(6),range(6)))
JM=np.empty((1296,648),dtype=np.int64);JN=np.empty((1296,108),dtype=np.int64)
for r,(pv,b,a) in enumerate(settings):
    v,vbar=vs[pv],vc[pv]
    w=FB.T@A[b]@V@v%P; wbar=FB.T@Ac[b]@V@vbar%P
    av=FB.T@A[a]@V@U@v%P; avbar=FB.T@Ac[a]@V@Ub@vbar%P
    # c0=(a*)^T E_jk w; c0bar is its algebraic conjugate.
    c0=avbar[:,None]*w[None,:]%P; c0bar=av[:,None]*wbar[None,:]%P
    real=(-I*(c0-c0bar))%P; imag=(c0+c0bar)%P
    JM[r]=np.stack((real,imag),axis=2).reshape(-1)
    # At M=I, c0=w^* G E_dj w for the dark cross term.
    G=FB.T@A[a]@FD%P; Gbar=FB.T@Ac[a]@FD%P
    q0=(wbar@G)[:,None]*w[None,:]%P
    q0bar=(w@Gbar)[:,None]*wbar[None,:]%P
    real=(q0+q0bar)%P; imag=(I*(q0-q0bar))%P
    JN[r]=np.stack((real,imag),axis=2).reshape(-1)

def select_minor(M):
    a=M.copy()%P; rowids=np.arange(a.shape[0]); rows=[];cols=[];k=0
    for j in range(a.shape[1]):
        nz=np.flatnonzero(a[k:,j])
        if not len(nz):continue
        p=k+int(nz[0]);a[[k,p]]=a[[p,k]];rowids[[k,p]]=rowids[[p,k]]
        pivot=int(a[k,j]);a[k,j:]=a[k,j:]*inv(pivot)%P
        a[k+1:,j:]=(a[k+1:,j:]-a[k+1:,j,None]*a[k,j:])%P
        rows.append(int(rowids[k]));cols.append(j);k+=1
        if k==a.shape[1]:break
    return rows,cols

def det(M,rows,cols):
    a=M[np.ix_(rows,cols)].copy()%P;n=len(rows);d=1
    for k in range(n):
        nz=np.flatnonzero(a[k:,k]);assert len(nz)
        p=k+int(nz[0])
        if p!=k:a[[k,p]]=a[[p,k]];d=(-d)%P
        pivot=int(a[k,k]);assert pivot
        d=d*pivot%P
        a[k+1:,k:]=(a[k+1:,k:]-a[k+1:,k,None]*inv(pivot)*a[k,k:])%P
    return int(d)
out={'prime':P,'i_root':I,'omega_root':OM,'purpose':'probability-to-L linear recovery maps, not Hamiltonian Jacobians'}
for name,M in [('odd_to_M',JM),('mean_cross_to_N_at_M_equals_I',JN)]:
    rows,cols=select_minor(M);d=det(M,rows,cols)
    assert len(cols)==M.shape[1] and d
    out[name]={'rows':len(M),'columns':len(cols),'determinant_mod_p':d,'selected_rows':rows,'selected_columns':cols}
Path(f'p2_exact_recovery_certificate_{P}_2026-12-16.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:(v['columns'],v['determinant_mod_p']) for k,v in out.items() if isinstance(v,dict)})
