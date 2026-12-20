"""Independent r03 replay: finite-angle witness and local Jacobian; no historical data."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import itertools, json
from pathlib import Path
import numpy as np
from scipy.linalg import expm, svdvals
from scipy.stats import binom, norm
from scipy.optimize import brentq
ROOT=Path(__file__).resolve().parent
words=list(itertools.product(range(3),repeat=3)); ix={w:i for i,w in enumerate(words)}
S=[i for i,w in enumerate(words) if len(set(w))==3]; Bidx=[i for i,w in enumerate(words) if len(set(w))==2]; Didx=[i for i,w in enumerate(words) if len(set(w))==1]; Q=Bidx+Didx
I=np.eye(27,dtype=complex); V=I[:,S]
def swap(a,b):
    u=np.zeros((27,27))
    for j,w in enumerate(words):
        x=list(w);x[a],x[b]=x[b],x[a];u[ix[tuple(x)],j]=1
    return u
H6=np.diag(np.array([0,1,4,7,11,16])/5)+V.T@(swap(0,1)+.7*swap(1,2)+.2*swap(0,2))@V
H6=H6.real
ops=[]
for m in range(3):
    for x in range(2):
        f=np.exp(-2j*np.pi*np.arange(3)*x/3)/np.sqrt(3); P=np.outer(f,f.conj()); factors=[np.eye(3)]*3; factors[m]=P
        ops.append(np.kron(np.kron(*factors[:2]),factors[2]))
vecs=list(np.eye(6,dtype=complex))
for i,j in itertools.combinations(range(6),2):
    e=np.eye(6,dtype=complex);vecs.extend([(e[i]+e[j])/np.sqrt(2),(e[i]+1j*e[j])/np.sqrt(2)])
# Orthonormal basis: diagonal, real symmetric, imaginary antisymmetric.
ii,jj=np.triu_indices(21,1)
def row(g,w,z,t):
    c=g.conj(); d=c*w; a=c[ii]*w[jj]; b=c[jj]*w[ii]
    return 2*np.real(z*(-1j*t)*np.r_[d,(a+b)/np.sqrt(2),1j*(a-b)/np.sqrt(2)])
def matrices(t=.137, alpha=np.pi/2, anchor=None):
    U=expm(-1j*t*(H6 if anchor is None else anchor)); odd=[];even=[]
    for v,B,A in itertools.product(vecs,ops,ops):
        initial=V@v; w=(B@initial)[Q]; u=V@U@v; r=[]
        for s in [1,-1]:
            z=np.exp(-1j*s*alpha)-1;psi=(1+z/3)*u+z*I[:,Q]@w
            r.append(row((A@psi)[Q],w,z,t))
        odd.append((r[0]-r[1])/(2*np.sin(alpha)));even.append((r[0]+r[1])/2)
    return np.array(odd),np.array(even)
def spec(J):
    s=svdvals(J);ranks=[int(np.sum(s>s[0]*x)) for x in (1e-8,1e-10,1e-12)];r=ranks[1]
    return dict(ranks=ranks,max=float(s[0]),last=float(s[r-1]),next=float(s[r]) if r<len(s) else None)
def probabilities(anchor, alpha,t,sgn):
    B,A=ops[0],ops[4];psi=I[:,ix[(0,1,2)]]; b,d=ix[(1,1,2)],ix[(1,1,1)]; W=sgn*1j*(np.outer(I[:,d],I[:,b])-np.outer(I[:,b],I[:,d])); H=V@anchor@V.T+W
    U=expm(-1j*t*H); ps=[]
    for s in (1,-1):
        y=U@(psi+(np.exp(-1j*s*alpha)-1)*B@psi);ps.append(float(np.vdot(y,A@y).real))
    return np.array(ps)
def exact_design(p0,p1,alpha=norm.sf(5),power=.9):
    for n in range(1,100000):
        k=int(binom.isf(alpha,n,p0))+1
        if binom.sf(k-1,n,p0)<=alpha and binom.sf(k-1,n,p1)>=power:return dict(n=n,k=k,size=float(binom.sf(k-1,n,p0)),power=float(binom.sf(k-1,n,p1)))
    raise RuntimeError('no design')
def main():
    O,E=matrices(); stats={'odd':spec(O),'mean':spec(E),'joint':spec(np.vstack([O,E]))}; assert stats['odd']['ranks']==[324]*3 and stats['joint']['ranks']==[432]*3
    np.savez_compressed(ROOT/'jacobian_r03.npz',odd=O,mean=E,anchor=H6)
    rng=np.random.default_rng(812);errs=[]
    for j in range(12):
        a=rng.normal(size=(6,6))+1j*rng.normal(size=(6,6)); a=(a+a.conj().T)/2; al=rng.uniform(.02,np.pi);t=rng.uniform(.1,2);p=probabilities(a,al,t,1);m=probabilities(a,al,t,-1);errs.append([abs((p-m).mean()-8/27*np.sin(al/2)**2*np.sin(2*t)),abs((p-m)[0]-(p-m)[1])])
    stats['max_gap_odd_errors']=np.max(errs,axis=0).tolist()
    # Exact identities independently evaluated with full 27-dimensional matrices.
    A,B=ops[1],ops[0]; psi=I[:,ix[(0,1,2)]]
    D=np.diag([3*(1-w.count(0)) for w in words]);comm=lambda a,b:a@b-b@a
    slope=float(-np.vdot(psi,comm(B,comm(D,A))@psi).real)
    assert abs(slope-2/3)<1e-14;stats['derivative_gap']=slope
    p=(I[:,ix[(0,1,2)]]+1j*I[:,ix[(1,2,0)]])/np.sqrt(2)
    m=(I[:,ix[(0,1,2)]]-1j*I[:,ix[(1,2,0)]])/np.sqrt(2)
    delta=np.outer(p,p.conj())-np.outer(m,m.conj());der=-1j*comm(swap(0,1)+.7*swap(1,2),delta)
    gaps=[float(np.linalg.norm(np.trace(der.reshape((3,)*6),axis1=j,axis2=j+3))**2) for j in range(3)]
    assert np.allclose(gaps,[2,149/50,49/50]);stats['equal_marginal_squared_gaps']=gaps
    # Cayley anchor in characteristic zero, as a check distinct from the exact modular calculation.
    ev,R=np.linalg.eigh(H6); cayley_anchor=(R*(2*np.arctan(ev)))@R.T
    Oc,Ec=matrices(t=1.,anchor=cayley_anchor);stats['cayley_numerical']={'odd':spec(Oc),'mean':spec(Ec),'joint':spec(np.vstack([Oc,Ec]))}
    assert stats['cayley_numerical']['mean']['ranks']==[432]*3
    for label,alpha in [('pi_over_2',np.pi/2),('pi',np.pi)]:
        p=probabilities(np.zeros((6,6)),alpha,np.pi/4,1);m=probabilities(np.zeros((6,6)),alpha,np.pi/4,-1);p0,p1=m.mean(),p.mean();stats[label]={'plus':p.tolist(),'minus':m.tolist(),'gap':float(p1-p0),'exact_fixed_null':exact_design(p0,p1),'bounded_null_plus_0.01_alt_minus_0.01':exact_design(p0+.01,p1-.01)}
    # replay r02 conservative visibility scenarios and rounded fixed-point nulls
    stats['noise']=[]
    for name,e1,e2,r,T1,T2,tau in [('ideal',0,0,0,np.inf,np.inf,0),('optimistic',.001,.005,.01,50,30,1),('moderate',.005,.02,.03,30,20,1),('stress',.01,.05,.05,20,10,2)]:
        vg=(1-e1)**12*(1-e2)**4;vt=np.exp(-tau*np.pi/4*(1/T1+1/T2));eta=(1-2*r)*vg*vt
        delta=eta*4/27; n5=int(np.ceil(25/(4*delta**2))); p0=r+(1-2*r)*(vg*vt*.33375+(1-vg*vt)/3); p1=r+(1-2*r)*(vg*vt*.40747+(1-vg*vt)/3)
        stats['noise'].append(dict(name=name,eta=eta,N5=n5,N_pi_per_model=int(np.ceil(25/(2*(2*delta)**2))),archived_rounded_fixed=exact_design(p0,p1)))
    (ROOT/'verification.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
