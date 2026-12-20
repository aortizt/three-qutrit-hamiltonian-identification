"""Exact finite-field lower-bound certificate for a rational Cayley anchor.
The coefficient field Q(i, omega) is reduced modulo p=1009 via chosen roots.
Nonzero modular minors certify characteristic-zero rank (denominators invertible).
No floating point arithmetic is used in certificate generation.
"""
import itertools,json,sys
from pathlib import Path
import numpy as np
P=int(sys.argv[1]) if len(sys.argv)>1 else 1009
assert P>3 and all(P%d for d in range(2,int(P**.5)+1)) and P%12==1
I=next(x for x in range(1,P) if x*x%P==P-1)
OMEGA=next(x for x in range(2,P) if (x*x+x+1)%P==0)
def inv(x):return pow(int(x)%P,-1,P)
def matinv(a):
    a=np.c_[a.copy()%P,np.eye(a.shape[0],dtype=np.int64)];n=a.shape[0]
    for k in range(n):
        piv=next(i for i in range(k,n) if a[i,k]);a[[k,piv]]=a[[piv,k]];a[k]=(a[k]*inv(a[k,k]))%P
        c=a[:,k].copy();c[k]=0;a=(a-c[:,None]*a[k])%P
    return a[:,n:]
words=list(itertools.product(range(3),repeat=3)); ix={w:i for i,w in enumerate(words)}
S=[j for j,w in enumerate(words) if len(set(w))==3];Q=[j for j,w in enumerate(words) if len(set(w))==2]+[j for j,w in enumerate(words) if len(set(w))==1]
e=np.eye(27,dtype=np.int64);V=e[:,S]
def swap(a,b):
    M=np.zeros((27,27),dtype=np.int64)
    for j,w in enumerate(words):
        x=list(w);x[a],x[b]=x[b],x[a];M[ix[tuple(x)],j]=1
    return V.T@M@V
H=(np.diag([0,1,4,7,11,16])*inv(5)+swap(0,1)+7*inv(10)*swap(1,2)+inv(5)*swap(0,2))%P
Id=np.eye(6,dtype=np.int64)
# Cayley U and entrywise conjugate Ubar.
U=((Id-I*H)@matinv(Id+I*H))%P; Ubar=((Id+I*H)@matinv(Id-I*H))%P
assert np.array_equal(Ubar.T@U%P,Id)
def ops(omega):
    out=[]
    for m in range(3):
        for x in range(2):
            proj=np.array([[pow(omega,(-a+b)*x%3,P)*inv(3)%P for b in range(3)] for a in range(3)],dtype=np.int64)
            f=[np.eye(3,dtype=np.int64)]*3;f[m]=proj;out.append(np.kron(np.kron(*f[:2]),f[2])%P)
    return out
A=ops(OMEGA);Ac=ops(pow(OMEGA,2,P))
assert all(np.array_equal(a.T,ac) for a,ac in zip(A,Ac))
# Use unnormalized superpositions. Their rows are twice those for normalized states.
vs=[]; vb=[]
for j in range(6):vs.append(Id[j]);vb.append(Id[j])
for j,k in itertools.combinations(range(6),2):
    for c,cc in [(1,1),(I,-I)]:vs.append((Id[j]+c*Id[k])%P);vb.append((Id[j]+cc*Id[k])%P)
ii,jj=np.triu_indices(21,1)
# Hermitian basis without sqrt(2) normalization: off-diagonal column scaling does not change rank.
def amplitudes(g,w,imag):
    a=g[ii]*w[jj];b=g[jj]*w[ii]
    return np.r_[g*w,a+b,imag*(a-b)]%P
O=[];E=[]
for p,b,a in itertools.product(range(36),range(6),range(6)):
    v,vc=vs[p],vb[p];u=V@U@v%P;uc=V@Ubar@vc%P;w=(A[b]@V@v)[Q]%P;wc=(Ac[b]@V@vc)[Q]%P
    rr=[]
    for s in (1,-1):
        z=(-1-s*I)%P;zc=(-1+s*I)%P
        psi=((1+z*inv(3))*u+z*e[:,Q]@w)%P;psic=((1+zc*inv(3))*uc+zc*e[:,Q]@wc)%P
        g=(Ac[a]@psic)[Q]%P;gc=(A[a]@psi)[Q]%P
        # derivative of probability = complex expression plus its algebraic conjugate, t=1
        r=(-I*z*amplitudes(g,w,I)+I*zc*amplitudes(gc,wc,-I))%P;rr.append(r)
    O.append((rr[0]-rr[1])*inv(2)%P);E.append((rr[0]+rr[1])*inv(2)%P)
O=np.array(O,dtype=np.int64);E=np.array(E,dtype=np.int64)
def certificate(M):
    a=M.copy()%P; rowids=np.arange(a.shape[0]); pivots=[];rows=[];det=1;k=0
    for j in range(a.shape[1]):
        loc=np.flatnonzero(a[k:,j]);
        if not len(loc):continue
        i=int(loc[0])+k
        a[[k,i]]=a[[i,k]];rowids[[k,i]]=rowids[[i,k]]
        v=int(a[k,j]);det=(det*v)%P;rows.append(int(rowids[k]));pivots.append(j)
        a[k,j:]=a[k,j:]*inv(v)%P
        a[k+1:,j:]=(a[k+1:,j:]-a[k+1:,j,None]*a[k,j:])%P;k+=1
        if k==a.shape[0]:break
    # det is determinant of selected minor in the reported row order, with ascending columns.
    return dict(rank=k,determinant_mod_p=det,rows=rows,columns=pivots)
results={'prime':P,'i_root':I,'omega_root':OMEGA,'anchor':'U=(I-iH)(I+iH)^-1; H is the rational H6 in the numerical example; time 1','odd':certificate(O),'mean':certificate(E),'joint':certificate(np.vstack([O,E]))}
def verify_minor(M,cert):
    a=M[np.ix_(cert['rows'],cert['columns'])].copy()%P
    det=1
    for k in range(len(a)):
        idx=np.flatnonzero(a[k:,k]);assert len(idx)
        i=k+int(idx[0]);
        if i!=k: a[[i,k]]=a[[k,i]];det=(-det)%P
        v=int(a[k,k]);det=det*v%P
        a[k+1:,k:]=(a[k+1:,k:]-((a[k+1:,k]*inv(v))%P)[:,None]*a[k,k:])%P
    assert det==cert['determinant_mod_p']
    return det
for key,m in [('odd',O),('mean',E),('joint',np.vstack([O,E]))]:
    results[key]['verified_selected_minor']=verify_minor(m,results[key])
assert results['odd']['rank']==324 and results['mean']['rank']==432 and results['joint']['rank']==432
out=Path(__file__).resolve().parent/f'exact_rank_certificate_{P}.json';out.write_text(json.dumps(results,indent=2)+'\n')
print({k:(v['rank'],v['determinant_mod_p']) for k,v in results.items() if isinstance(v,dict)})
