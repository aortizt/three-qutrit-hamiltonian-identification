"""Exact characteristic-zero check of all supplied zero-anchor kernel lifts.
Arithmetic in Z[i,omega] (basis 1,i,omega,i*omega), denominators cleared.
Independent kernel dimension checked by a nonzero modular minor of coefficients.
"""
from pathlib import Path
import json,hashlib,itertools,re
from fractions import Fraction
import numpy as np
from VERIFY_INDEPENDENT_Spyder import o,V,F,words,ROOT
D=ROOT/'omos_replay';OUT=ROOT/'results'
def const(a): return np.stack([a,np.zeros_like(a),np.zeros_like(a),np.zeros_like(a)])
def mul(a,b):
    result=None
    for j,k in itertools.product(range(4),repeat=2):
        if not np.any(a[j]) or not np.any(b[k]):continue
        # coefficients are integer matrices; all operations exact int64, modest magnitudes
        q=a[j]@b[k]; ai=(j%2)+(k%2); aw=j//2+k//2; sign=(-1)**(ai//2); ii=ai%2
        if result is None:result=np.zeros((4,*q.shape),dtype=np.int64)
        if aw==2:result[ii]-=sign*q;result[ii+2]-=sign*q
        else:result[ii+2*aw]+=sign*q
    if result is None:result=np.zeros((4,a.shape[1],b.shape[2]),np.int64)
    return result
def smul(a,c):
    # scalar ring multiplication, broadcast as a multiple of identity
    return mul(const(np.eye(a.shape[1],dtype=np.int64))*np.array(c)[:,None,None],a) if c[1:]==[0,0,0] else mul(np.array(c)[:,None,None]*np.eye(a.shape[1],dtype=np.int64),a)
def adj(a):
    x=a.transpose(0,2,1).copy(); y=x.copy();y[0]=x[0]-x[2];y[1]=-x[1]+x[3];y[2]=-x[2];y[3]=x[3];return y
ops=[]
for m in range(3):
 for x in (0,1):
    P=np.zeros((4,27,27),np.int64)
    for j,w in enumerate(words):
     for k in range(3):
        z=list(w);z[m]=k; r=words.index(tuple(z)); exponent=((w[m]-k)*x)%3
        if exponent==0:P[0,r,j]=1
        elif exponent==1:P[2,r,j]=1
        else:P[0,r,j]=P[2,r,j]=-1
    assert np.array_equal(adj(P),P);ops.append(P)
# 3 times coefficient: sqrt(3) = -i(1+2 omega).
def coef(s):
    s=str(s)
    if 'sqrt(3)' not in s:return [int(3*Fraction(s)),0,0,0]
    m=re.fullmatch(r'(-?)(?:(\d+)\*)?sqrt\(3\)(?:/(\d+))?',s); assert m,s
    a=Fraction((-1 if m[1] else 1)*int(m[2] or 1),int(m[3] or 1))*3; assert a.denominator==1
    return [0,-int(a),0,-2*int(a)]
def Wmatrix(v):
    W=np.zeros((4,21,21),np.int64)
    for kind,a,b,val in v['support']:
        c=np.array(coef(val));
        if kind=='A':c=np.array([-c[1],c[0],-c[3],c[2]])
        W[:,a,b]+=c
        if a!=b:W[:,b,a]+=(-c if kind=='A' else c)
    assert np.array_equal(adj(W),W);return mul(mul(const(F),W),const(F.T))
def verify():
    expected=json.loads((D/'zero_anchor_exact_ranks_2026-12-16.json').read_text()); out={}
    for typ in ('odd','mean'):
        file=D/f'zero_anchor_{typ}_exact_kernels_2026-12-16.json'; assert hashlib.sha256(file.read_bytes()).hexdigest()==expected['sha256'][typ+'_kernels'];vs=json.loads(file.read_text());coords=[]
        for v in vs:
            W=Wmatrix(v); coords.append([int(x) for x in (W[0]+469*W[1]+374*W[2]+469*374*W[3]).ravel()%1009]);
            for B in ops:
                Bv=mul(B,const(V)); WB=mul(W,Bv)
                states=[]
                for s in (1,-1):
                    P=3*const(V)+smul(Bv,[-1,-s,0,0]); dP=smul(WB,[-s,1,0,0]) # -i z = -s+i
                    states.append((P,dP))
                for A in ops:
                    diff=[]
                    for P,dP in states:
                        C=mul(mul(adj(P),A),dP);diff.append(C+adj(C))
                    res=diff[0]-diff[1] if typ=='odd' else diff[0]+diff[1]
                    assert not np.any(res),(typ,v['support'][0],np.max(abs(res)))
        rank=o.rank_mod(np.array(coords),1009)[0];assert rank==len(vs)
        out[typ]={'independent_exact_kernel_vectors':rank,'source_detector_operator_pairs_per_vector':36,'all_coefficients_zero':True,'sha256_matches':True}; print(typ,out[typ],flush=True)
    (OUT/'zero_kernel_check.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':verify()
