"""ENT441 synthetic recovery from raw probability records. No true propagator input to inverse.
Uses Claude's original model definitions; new inverse and Frechet cross-check.
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import expm, expm_frechet, eigh, svdvals, polar, logm, lstsq
from claude_qutrit_model import V,C,FB,FD,LOCALS,preparations,herm_basis,anchor_R6
OUT=Path(__file__).resolve().parent/'results'; OUT.mkdir(exist_ok=True)

def matfun(A,f):
    d,Q=eigh(A); return (Q*f(d))@Q.conj().T
R=np.array([[((17*(min(j,k)+1)+31*(max(j,k)+1)+7*(j+1)*(k+1))%23)-11 for k in range(21)] for j in range(21)])/40
H6=matfun(anchor_R6(),lambda x:2*np.arctan(x))
W0=matfun(R,lambda x:2*np.arctan(x))
E=np.eye(21)[:,:18]
A=np.array([x[1] for x in LOCALS]); v=np.array([x[1] for x in preparations()]); init=v@V.T
# 216 preparation/source pairs; detector axis 6
kicked=np.einsum('bij,vj->vbi',A,init).reshape(-1,27)
initial=np.repeat(init,6,axis=0)
w=kicked@FB.conj(); G=FB.conj().T@A@FD; ABB=FB.conj().T@A@FB-np.eye(18)/3

def probs(W,t,alpha):
    U=V@expm(-1j*t*H6)@V.conj().T+C@expm(-1j*t*W)@C.conj().T
    return np.array([np.einsum('vi,aij,vj->va',psi.conj(),A,psi).real for s in (1,-1) for psi in [(initial+(np.exp(-1j*s*alpha)-1)*kicked)@U.T]])

def rowmap(coeff):
    z=coeff.reshape(len(coeff),-1); return np.concatenate((z.real,-z.imag),axis=1)
def ascomplex(z,n,m):
    return (z[:n*m]+1j*z[n*m:]).reshape(n,m)

def readout(P,t):
    # alpha=pi/2, q=2.  Readouts use only probabilities and known anchor/design.
    u=(initial@V.conj())@expm(-1j*t*H6).T
    a=np.einsum('aij,vj->vai',FB.conj().T@A@V,u)
    O=rowmap((-2j*a.conj()[:,:,:,None]*w[:,None,None,:]).reshape(1296,18,18))
    om=(P[0]-P[1]).ravel()/2
    msol,_,rankO,sO=lstsq(O,om,lapack_driver='gelsd'); M=ascomplex(msol,18,18)
    x=w@M.T
    coeff=2*np.einsum('vi,aij,vk->vajk',x.conj(),G,w).reshape(1296,3,18)
    L=rowmap(coeff)
    base=np.einsum('vi,aij,vj->va',x.conj(),ABB,x).real-np.einsum('vai,vi->va',a.conj(),x).real/3
    rhs=((P.mean(axis=0)-1/3)/2-base).ravel()
    nsol,_,rankN,sN=lstsq(L,rhs,lapack_driver='gelsd'); N=ascomplex(nsol,3,18)
    return np.vstack((M,N)),dict(rankO=int(rankO),rankN=int(rankN),sO=float(sO[-1]),sN=float(sN[-1]))

def recover(Ps):
    L1,d1=readout(Ps[0],1); L2,d2=readout(Ps[1],2)
    K=np.hstack((E,L1)); T=np.hstack((L1,L2)); sk=svdvals(K)
    if sk[-1] <= 1e-12*sk[0]:
        return None,dict(readout=[d1,d2],sK=float(sk[-1]),status='RANK_DEFICIENT_K__REJECTED')
    Uhat=T@np.linalg.pinv(K); Up,_=polar(Uhat)
    W=1j*logm(Up); W=(W+W.conj().T)/2
    return W,dict(readout=[d1,d2],sK=float(svdvals(K)[-1]),unitarity_defect=float(np.linalg.norm(Uhat.conj().T@Uhat-np.eye(21),2)),residual=float(np.linalg.norm(T-Up@K,2)),branch_gap=float(np.pi-max(abs(np.angle(np.linalg.eigvals(Up))))))

def frechet():
    G=np.array(herm_basis()[0]); out=[]
    for t in (1,2):
        U=V@expm(-1j*t*H6)@V.conj().T+C@expm(-1j*t*W0)@C.conj().T
        s=initial-2*kicked; psi=s@U.T
        d=np.array([expm_frechet(-1j*t*W0,-1j*t*g,compute_expm=False) for g in G])
        dr=-2*np.einsum('kij,vj->vki',d,kicked@C.conj())
        bra=np.einsum('vi,aij->vaj',psi.conj(),A)@C
        J=2*np.einsum('vai,vki->vak',bra,dr).real.reshape(1296,441); out.append(J)
    ss=[svdvals(x) for x in out+[np.vstack(out)]]
    np.savez_compressed(OUT/'jacobian_hamiltonian_frechet.npz',h=out[0],two_h=out[1])
    return [dict(rank=[int(sum(s>r*s[0])) for r in (1e-8,1e-10,1e-12)],smax=float(s[0]),s432=float(s[431]),s441=float(s[-1])) for s in ss]

def main():
    result={'frechet':frechet(),'runs':[]}; print(result['frechet'],flush=True)
    rng=np.random.default_rng(441)
    for scale in (1,.1,.01,0):
        W=W0.copy(); W[18:,:18]*=scale; W[:18,18:]*=scale
        P=np.array([probs(W,t,np.pi/2) for t in (1,2)])
        for shots in (None,1000000):
            if shots is not None and scale==0: continue
            pp=P if shots is None else rng.binomial(shots,np.clip(P,0,1))/shots
            Wh,d=recover(pp); d.update(coupling_scale=scale,shots_per_setting_per_sign=shots)
            if Wh is None: d.update(W_error_op=None,heldout_t_1p5_RMSE=None)
            else: d.update(W_error_op=float(np.linalg.norm(Wh-W,2)),heldout_t_1p5_RMSE=float(np.sqrt(np.mean((probs(Wh,1.5,np.pi/2)-probs(W,1.5,np.pi/2))**2))),status='synthetic_only')
            result['runs'].append(d); print(d,flush=True)
    (OUT/'numerical_results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
