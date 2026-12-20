"""Independent operator-level replay of ENT441. OMOS helpers for basis, field elimination.
No import of ENT441 or Claude Jacobian implementations. All probabilities are
formed as 6x6 prepared-sector quadratic forms, then contracted with preparations.
"""
from pathlib import Path
import importlib.util, itertools, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
D=ROOT/'omos_replay'; OUT=ROOT/'results'
spec=importlib.util.spec_from_file_location('omos',D/'independent_modular_certificate_2026-12-16.py'); o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
words=list(itertools.product(range(3),repeat=3)); S=[j for j,w in enumerate(words) if len(set(w))==3]; Q=[j for j,w in enumerate(words) if len(set(w))==2]+[j for j,w in enumerate(words) if len(set(w))==1]
V=np.eye(27,dtype=np.int64)[:,S]; F=np.eye(27,dtype=np.int64)[:,Q]
I6=np.eye(6,dtype=np.int64); I21=np.eye(21,dtype=np.int64)
def swap(a,b):
    P=np.zeros((27,27),dtype=np.int64)
    for j,w in enumerate(words):
        z=list(w);z[a],z[b]=z[b],z[a];P[words.index(tuple(z)),j]=1
    return V.T@P@V
Rnum=np.array([[(17*(min(j,k)+1)+31*(max(j,k)+1)+7*(j+1)*(k+1))%23-11 for k in range(21)] for j in range(21)],dtype=np.int64)
def make(p,i,w,mode):
    def cay(R):
        I=np.eye(len(R),dtype=np.int64); plus=(I+i*R)%p; minus=(I-i*R)%p
        assert o.det_mod(plus,p) and o.det_mod(minus,p)
        return minus@o.mat_inv_gauss(plus,p)%p
    R6=(np.diag([0,1,4,7,11,16])*pow(5,-1,p)+swap(0,1)+7*pow(10,-1,p)*swap(1,2)+pow(5,-1,p)*swap(0,2))%p
    H=I6 if mode=='zero_anchor' else cay(R6); U=cay(Rnum*pow(40,-1,p)%p) if mode=='coupled' else I21
    G=np.array(o.build_hermitian_basis(p,i)); du=(-i*(U@G%p))%p
    vs=list(I6)+[v for a,b in itertools.combinations(range(6),2) for v in (I6[a]+I6[b],I6[a]+i*I6[b])]
    return H,U,du,np.array(vs)%p,o.local_ops(p,w)
# map interleaved ENT441 coordinates to OMOS grouped order
pairs=list(itertools.combinations(range(21),2)); perm=list(range(21))+[k for j in range(len(pairs)) for k in (21+j,21+len(pairs)+j)]
def jac(p,i,w,n,mode):
    H,U,du,v,ops=make(p,i,w,mode); Hb,Ub,dub,vb,opb=make(p,-i%p,w*w%p,mode)
    assert np.array_equal(Ub.T@U%p,I21) and np.array_equal(Hb.T@H%p,I6)
    if n==2:
        du=(du@U+U@du)%p; dub=(dub@Ub+Ub@dub)%p
        U=U@U%p; Ub=Ub@Ub%p; H=H@H%p; Hb=Hb@Hb%p
    total=(V@H@V.T+F@U@F.T)%p; totalb=(V@Hb@V.T+F@Ub@F.T)%p
    O=np.empty((36,6,6,441),np.int64); M=O.copy(); PI=O.copy()
    for b,B in enumerate(ops):
        Bv=B@V%p; Bvb=opb[b]@V%p
        tket=F@du@(F.T@Bv)%p; tbra=F@dub@(F.T@Bvb)%p
        for a,A in enumerate(ops):
            vals=[]
            for z,zb in ((-1-i,-1+i),(-1+i,-1-i),(-2,-2)):
                z%=p;zb%=p
                P=total@(V+z*Bv)%p; Pb=totalb@(V+zb*Bvb)%p
                # d(P^dagger A P), with algebraic conjugation before reduction.
                mat=(zb*(tbra.transpose(0,2,1)@A@P%p)+z*(Pb.T@A@tket%p))%p
                val=np.einsum('ri,kij,rj->rk',vb,mat,v,optimize=True)%p
                vals.append(val)
            O[:,b,a]=(vals[0]-vals[1])*pow(2,-1,p)%p
            M[:,b,a]=(vals[0]+vals[1])*pow(2,-1,p)%p
            PI[:,b,a]=vals[2]
    return [x.reshape(-1,441) for x in (O,M,PI)]
def triangular(p,i,w,n):
    H,U,_,v,ops=make(p,i,w,'coupled'); Hb,Ub,_,vb,opb=make(p,-i%p,w*w%p,'coupled')
    if n==2: H=H@H%p;Hb=Hb@Hb%p;U=U@U%p;Ub=Ub@Ub%p
    FB=F[:,:18]; FD=F[:,18:]; O=np.empty((36,6,6,648),np.int64); C=np.empty((36,6,6,108),np.int64)
    for b,B in enumerate(ops):
        W=FB.T@B@V@v.T%p; Wb=FB.T@opb[b]@V@vb.T%p
        X=U[:18,:18]@W%p; Xb=Ub[:18,:18]@Wb%p
        for a,A in enumerate(ops):
            a1=FB.T@A@V@H@v.T%p; a2=FB.T@opb[a]@V@Hb@vb.T%p
            c=np.einsum('ir,jr->rij',a2,W)%p; cb=np.einsum('ir,jr->rij',a1,Wb)%p
            O[:,b,a]=np.c_[(-i*(c-cb)%p).reshape(36,-1),((c+cb)%p).reshape(36,-1)]
            g=FB.T@A@FD%p;gb=FB.T@opb[a]@FD%p
            c=np.einsum('ri,ij,kr->rjk',Xb.T,g,W,optimize=True)%p;cb=np.einsum('ri,ij,kr->rjk',X.T,gb,Wb,optimize=True)%p
            C[:,b,a]=np.c_[((c+cb)%p).reshape(36,-1),(i*(c-cb)%p).reshape(36,-1)]
    return O.reshape(-1,648),C.reshape(-1,108)
def check():
    prior=json.loads((ROOT/'inputs/exact_certificate.json').read_text()); tri=json.loads((ROOT/'inputs/triangular_certificate.json').read_text()); out=[]
    for p,i,w in ((1009,469,374),(1093,530,151)):
        z=next(x for x in prior if x['p']==p); a=jac(p,i,w,1,'coupled');b=jac(p,i,w,2,'coupled'); J=np.vstack([a[2],b[2]])[:,perm]
        c=z['two_time'];det=o.det_mod(J[np.ix_(c['rows'],c['columns'])],p); assert det==c['determinant_mod_p']
        digest=hashlib.sha256(J.astype('<i8').tobytes()).hexdigest();assert digest==z['matrix_sha256']
        # Two-time odd and one-time mean ranks (all in grouped basis)
        ranks=[o.rank_mod(x,p)[0] for x in (a[0],a[2],b[0],b[2],np.vstack([a[0],b[0]]),J)]
        assert ranks==[423,432,423,432,432,441]
        a0=jac(p,i,w,1,'zero_anchor'); r0=[o.rank_mod(x,p)[0] for x in (a0[0],a0[1],np.vstack(a0[:2]))];assert r0==[315,403,432]
        z1=jac(p,i,w,1,'zero_completion');z2=jac(p,i,w,2,'zero_completion'); rz=o.rank_mod(np.vstack([z1[2],z2[2]]),p)[0];assert rz==432
        rt=[]
        for n in (1,2):
            t=next(x for x in tri if x['p']==p and x['time_multiple']==n)
            ds=[]
            for name,A in zip(('O','C'),triangular(p,i,w,n)):
                cert=t[name]; d=o.det_mod(A[np.ix_(cert['rows'],cert['columns'])],p);assert d==cert['determinant_mod_p'];ds.append(d)
            rt.append(ds)
        _,U,*_=make(p,i,w,'coupled'); rn=[o.rank_mod(U[18:,:18],p)[0],o.rank_mod((U@U%p)[18:,:18],p)[0]];assert rn==[3,3]
        info={'prime':p,'N_ranks_h_2h':rn,'ENT441_rank_sequence':ranks,'det':det,'matrix_sha256_matches':True,'zero_anchor_ranks':r0,'zero_completion_two_time_mean':rz,'triangular_dets_h_2h':rt};out.append(info); print(info,flush=True)
    (OUT/'independent_ENT441.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':check()
