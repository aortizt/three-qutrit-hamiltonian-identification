"""Independent from-scratch finite-field replay of r04 exact rank certificates.
No import of ENT441 or OMOS helper code. All arithmetic is int64 mod p.
"""
import itertools, json, hashlib, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'r04_replay'
OUT = ROOT/'fresh_replay_results'
OUT.mkdir(exist_ok=True)

def inv(a,p): return pow(int(a)%p, p-2, p)
def mm(A,B,p): return (A@B)%p

def matinv(A,p):
    n=A.shape[0]
    M=np.concatenate([A.copy()%p, np.eye(n,dtype=np.int64)],axis=1)
    for c in range(n):
        piv=None
        for r in range(c,n):
            if M[r,c]%p: piv=r; break
        if piv is None: raise ZeroDivisionError('singular')
        if piv!=c: M[[c,piv]]=M[[piv,c]]
        M[c]=(M[c]*inv(M[c,c],p))%p
        for r in range(n):
            if r!=c and M[r,c]%p:
                M[r]=(M[r]-M[r,c]*M[c])%p
    return M[:,n:]%p

def rank_mod(A,p):
    M=np.array(A,dtype=np.int64,copy=True)%p
    m,n=M.shape; r=0
    for c in range(n):
        if r>=m: break
        nz=np.flatnonzero(M[r:,c])
        if len(nz)==0: continue
        piv=r+int(nz[0])
        if piv!=r: M[[r,piv]]=M[[piv,r]]
        M[r]=(M[r]*inv(M[r,c],p))%p
        if r+1<m:
            fac=M[r+1:,c].copy()
            M[r+1:,c:]=(M[r+1:,c:]-fac[:,None]*M[r,c:])%p
        r+=1
    return r

def det_mod(A,p):
    M=np.array(A,dtype=np.int64,copy=True)%p
    n=M.shape[0]; assert M.shape[1]==n
    d=1
    for c in range(n):
        nz=np.flatnonzero(M[c:,c])
        if len(nz)==0: return 0
        piv=c+int(nz[0])
        if piv!=c: M[[c,piv]]=M[[piv,c]]; d=(-d)%p
        pivv=int(M[c,c]); d=d*pivv%p
        if c+1<n:
            fac=(M[c+1:,c]*inv(pivv,p))%p
            M[c+1:,c:]=(M[c+1:,c:]-fac[:,None]*M[c,c:])%p
    return d%p

WORDS=list(itertools.product(range(3),repeat=3))
IDX={w:i for i,w in enumerate(WORDS)}
SECTOR=sorted(w for w in WORDS if len(set(w))==3)
BRIGHT=sorted(w for w in WORDS if len(set(w))==2)
DARK=[(0,0,0),(1,1,1),(2,2,2)]
COMP=BRIGHT+DARK
assert len(SECTOR)==6 and len(BRIGHT)==18 and len(DARK)==3
V=np.zeros((27,6),dtype=np.int64)
for j,w in enumerate(SECTOR): V[IDX[w],j]=1
F=np.zeros((27,21),dtype=np.int64)
for j,w in enumerate(COMP): F[IDX[w],j]=1

def local_fourier(p, om, m, x):
    P=np.empty((3,3),dtype=np.int64)
    inv3=inv(3,p)
    for a in range(3):
        for b in range(3):
            P[a,b]=(pow(om,((b-a)*x)%3,p)*inv3)%p
    mats=[np.eye(3,dtype=np.int64) for _ in range(3)]
    mats[m]=P
    return np.kron(np.kron(mats[0],mats[1]),mats[2])%p

def perm27(a,b):
    S=np.zeros((27,27),dtype=np.int64)
    for w in WORDS:
        z=list(w); z[a],z[b]=z[b],z[a]
        S[IDX[tuple(z)],IDX[w]]=1
    return S

R6_num=np.diag([0,1,4,7,11,16]).astype(np.int64)
# We construct R6 mod p using swaps restricted to V
S01=perm27(0,1); S12=perm27(1,2); S02=perm27(0,2)

def build(p, I, OM, mode):
    """Returns Uc (6x6 or I6 if zero_anchor), U (21x21), basis dU_n for n=1,2 (2,441,21,21),
       conjugate counterparts, local ops, preparations, R6 etc."""
    r5, r10 = inv(5,p), inv(10,p)
    R6=(R6_num*r5 + (V.T@(S01 + 7*S12 + 2*S02)%p)@V*r5)%p
    # wait 7/10 = 7*r10, 0.2=1/5=r5; redo accurately:
    R6=(R6_num*r5 + (V.T@(S01%p@V)%p) + (7*r10)%p*(V.T@S12%p@V)%p + r5*(V.T@S02%p@V)%p)%p
    if mode=='zero_anchor':
        Uc=np.eye(6,dtype=np.int64)
    else:
        Uc=mm((np.eye(6,dtype=np.int64)*(1) - I*R6)%p, matinv((np.eye(6,dtype=np.int64) + I*R6)%p,p),p)
    if mode=='coupled':
        num=np.array([[(17*(min(j,k)+1)+31*(max(j,k)+1)+7*(j+1)*(k+1))%23-11 for k in range(21)] for j in range(21)],dtype=np.int64)%p
        # U = (40I - i num)(40I + i num)^{-1}
        U=mm((40*np.eye(21,dtype=np.int64)-I*num)%p, matinv((40*np.eye(21,dtype=np.int64)+I*num)%p,p),p)
    else:
        U=np.eye(21,dtype=np.int64)
    # Hermitian tangent basis, grouped order: 21 diag, 210 real sym, 210 i*antisym
    G=[]
    for a in range(21):
        E=np.zeros((21,21),dtype=np.int64); E[a,a]=1; G.append(E)
    for a in range(21):
        for b in range(a+1,21):
            E=np.zeros((21,21),dtype=np.int64); E[a,b]=E[b,a]=1; G.append(E)
    for a in range(21):
        for b in range(a+1,21):
            E=np.zeros((21,21),dtype=np.int64); E[a,b]=I%p; E[b,a]=(-I)%p; G.append(E)
    G=np.array(G,dtype=np.int64)
    dU1=(-I*np.einsum('ij,kjl->kil',U,G))%p  # U@G_k
    dU2=(np.einsum('kij,jl->kil',dU1,U)+np.einsum('ij,kjl->kil',U,dU1))%p
    U2=mm(U,U,p)
    Uc2=mm(Uc,Uc,p)
    # conjugate
    Ic=(-I)%p; Oc=(OM*OM)%p
    R6c=R6%p  # same real matrix? over finite field algebraic conjugation fixes rationals
    # Uc conjugate is built with I -> -I, same R6
    if mode=='zero_anchor':
        Ucc=np.eye(6,dtype=np.int64)
    else:
        Ucc=mm((np.eye(6,dtype=np.int64) - Ic*R6)%p, matinv((np.eye(6,dtype=np.int64)+Ic*R6)%p,p),p)
    if mode=='coupled':
        numc=np.array([[(17*(min(j,k)+1)+31*(max(j,k)+1)+7*(j+1)*(k+1))%23-11 for k in range(21)] for j in range(21)],dtype=np.int64)%p
        Ucpl=mm((40*np.eye(21,dtype=np.int64)-Ic*numc)%p, matinv((40*np.eye(21,dtype=np.int64)+Ic*numc)%p,p),p)
    else:
        Ucpl=np.eye(21,dtype=np.int64)
    Gc=[]
    for a in range(21):
        E=np.zeros((21,21),dtype=np.int64); E[a,a]=1; Gc.append(E)
    for a in range(21):
        for b in range(a+1,21):
            E=np.zeros((21,21),dtype=np.int64); E[a,b]=E[b,a]=1; Gc.append(E)
    for a in range(21):
        for b in range(a+1,21):
            E=np.zeros((21,21),dtype=np.int64); E[a,b]=Ic%p; E[b,a]=(-Ic)%p; Gc.append(E)
    Gc=np.array(Gc,dtype=np.int64)
    dU1c=(-Ic*np.einsum('ij,kjl->kil',Ucpl,Gc))%p
    dU2c=(np.einsum('kij,jl->kil',dU1c,Ucpl)+np.einsum('ij,kjl->kil',Ucpl,dU1c))%p
    U2c=mm(Ucpl,Ucpl,p)
    Ucc2=mm(Ucc,Ucc,p)
    ops=[local_fourier(p,OM,m,x) for m in range(3) for x in (0,1)]
    opsc=[local_fourier(p,Oc,m,x) for m in range(3) for x in (0,1)]
    # preparations: 6 basis + pairs (e_j+e_k, e_j+i e_k)
    vs=[]
    for j in range(6):
        e=np.zeros(6,dtype=np.int64); e[j]=1; vs.append(e)
    for j,k in itertools.combinations(range(6),2):
        e=np.zeros(6,dtype=np.int64); e[j]=1; e[k]=1; vs.append(e)
        e=np.zeros(6,dtype=np.int64); e[j]=1; e[k]=I%p; vs.append(e)
    vc=[]
    for j in range(6):
        e=np.zeros(6,dtype=np.int64); e[j]=1; vc.append(e)
    for j,k in itertools.combinations(range(6),2):
        e=np.zeros(6,dtype=np.int64); e[j]=1; e[k]=1; vc.append(e)
        e=np.zeros(6,dtype=np.int64); e[j]=1; e[k]=Ic%p; vc.append(e)
    return dict(Uc=Uc,U=U,U2=U2,Ucc=Ucc,Uc2=Uc2,Ucc2=Ucc2,Ucpl=Ucpl,Ucpl2=U2c,
                dU1=dU1,dU2=dU2,dU1c=dU1c,dU2c=dU2c,ops=ops,opsc=opsc,
                v=np.array(vs,dtype=np.int64),vc=np.array(vc,dtype=np.int64),G=G,I=I,OM=OM,p=p)

def jac_all(p,I,OM,mode,n):
    D=build(p,I,OM,mode)
    if n==1:
        Un,Ucn,dUn,dUnc,Ucf= D['U'],D['Uc'],D['dU1'],D['dU1c'],D['Ucc']
    else:
        Un,Ucn,dUn,dUnc,Ucf= D['U2'],D['Uc2'],D['dU2'],D['dU2c'],D['Ucc2']
    ops=D['ops']; opsc=D['opsc']; v=D['v']; vc=D['vc']
    total=(V@Ucn@V.T + F@Un@F.T)%p
    totalc=(V@Ucf@V.T + F@(D['Ucpl2'] if n==2 else D['Ucpl'])@F.T)%p
    nrow=36*6*6
    O=np.empty((nrow,441),dtype=np.int64); M=np.empty((nrow,441),dtype=np.int64); PI=np.empty((nrow,441),dtype=np.int64)
    zvals=[(-1-I)%p, (-1+I)%p, (-2)%p]  # z_+, z_-, pi kick
    zcvals=[(-1+I)%p, (-1-I)%p, (-2)%p]
    row=0
    for ip in range(36):
        x0=(V@v[ip])%p; x0c=(V@vc[ip])%p
        for b in range(6):
            B=ops[b]; Bc=opsc[b]
            Bx0=(B@x0)%p; Bcx0c=(Bc@x0c)%p
            # For each z, compute derivative for all a
            vals=np.empty((3,6,441),dtype=np.int64)
            for zi,z in enumerate([0,1,2]):
                ket=(x0 + zvals[z]*Bx0)%p; ketc=(x0c + zcvals[z]*Bcx0c)%p
                comp=(F.T@ket)%p; compc=(F.T@ketc)%p
                dket=np.einsum('kij,j->ki',dUn,comp)@F.T%p  # 441x27
                dketc=np.einsum('kij,j->ki',dUnc,compc)@F.T%p
                psi=(total@ket)%p; psic=(totalc@ketc)%p
                for a in range(6):
                    A=ops[a]; Ac=opsc[a]
                    bra=(psic@A)%p; brac=(psi@Ac)%p
                    c=(bra@dket.T)%p
                    cc=(brac@dketc.T)%p
                    vals[zi,a]=(c+cc)%p
            for a in range(6):
                v0=vals[0,a]; v1=vals[1,a]; vp=vals[2,a]
                O[row]=(v0-v1)*inv(2,p)%p
                M[row]=(v0+v1)*inv(2,p)%p
                PI[row]=vp
                row+=1
    return O,M,PI

def triangular_all(p,I,OM,n):
    D=build(p,I,OM,'coupled')
    if n==1:
        Un,Ucn=D['U'],D['Uc']; Unc,Ucnc=D['Ucpl'],D['Ucc']
    else:
        Un,Ucn=D['U2'],D['Uc2']; Unc,Ucnc=D['Ucpl2'],D['Ucc2']
    ops=D['ops']; opsc=D['opsc']; v=D['v']; vc=D['vc']
    FB=F[:,:18]; FD=F[:,18:]
    nrow=36*6*6
    O=np.empty((nrow,648),dtype=np.int64); C=np.empty((nrow,108),dtype=np.int64)
    row=0
    # X = top 18 rows of U^n E (18x21) @ E? M_t = (U^n)[:18,:18]
    X=Un[:18,:18]; Xc=(Unc[:18,:18])%p
    for ip in range(36):
        # w_r = FB^T B V v (18x6) columns for b
        for b in range(6):
            w=(FB.T@ops[b]@V@v[ip])%p  # 18
            wc=(FB.T@opsc[b]@V@vc[ip])%p
            x=(X@w)%p; xc=(Xc@wc)%p
            for a in range(6):
                av=(FB.T@ops[a]@V@Ucn@v[ip])%p
                avc=(FB.T@opsc[a]@V@Ucnc@vc[ip])%p
                c=np.outer(avc,w)%p  # conj(a) outer w
                cb=np.outer(av,wc)%p
                real=(-I*(c-cb))%p
                imag=(c+cb)%p
                O[row]=np.concatenate([real.reshape(-1),imag.reshape(-1)])%p
                g=(FB.T@ops[a]@FD)%p
                gc=(FB.T@opsc[a]@FD)%p
                xG=(xc@g)%p  # 3-vector, xc = conj(x)
                xGc=(x@gc)%p  # conjugate
                cg=np.outer(xG,w)%p  # 3x18
                cgc=np.outer(xGc,wc)%p
                realC=((cg+cgc)%p)
                imagC=(I*(cg-cgc))%p
                C[row]=np.concatenate([realC.reshape(-1),imagC.reshape(-1)])%p
                row+=1
    return O,C

def main():
    exact=json.loads((BUNDLE/'inputs/exact_certificate.json').read_text())
    tri=json.loads((BUNDLE/'inputs/triangular_certificate.json').read_text())
    out=[]
    for p,I,OM in [(1009,469,374),(1093,530,151)]:
        rec={'p':p,'i':I,'omega':OM}
        # coupled mean (pi kick) and odd (pi/2)
        Oh,Mh,PIh=jac_all(p,I,OM,'coupled',1)
        O2,M2,PI2=jac_all(p,I,OM,'coupled',2)
        J=np.vstack([PIh,PI2])
        pairs=list(itertools.combinations(range(21),2))
        perm=list(range(21))+[k for j in range(len(pairs)) for k in (21+j,21+len(pairs)+j)]
        Jent=J[:,perm]
        rec['sha256_stacked_pi_mean_grouped']=hashlib.sha256(J.astype('<i8').tobytes()).hexdigest()
        rec['sha256_stacked_pi_mean_interleaved']=hashlib.sha256(Jent.astype('<i8').tobytes()).hexdigest()
        z=next(x for x in exact if x['p']==p)
        rec['sha_matches_cert']=(rec['sha256_stacked_pi_mean_interleaved']==z['matrix_sha256'])
        rec['rank_mean_h']=rank_mod(PIh,p); rec['rank_mean_2h']=rank_mod(PI2,p); rec['rank_mean_stack']=rank_mod(J,p)
        rec['rank_odd_h']=rank_mod(Oh,p); rec['rank_odd_2h']=rank_mod(O2,p); rec['rank_odd_stack']=rank_mod(np.vstack([Oh,O2]),p)
        c=z['two_time']; rec['det_two_time_minor']=det_mod(Jent[np.ix_(c['rows'],c['columns'])],p)
        rows=c['rows']; rec['n_rows_first']=sum(1 for r in rows if r<1296); rec['n_rows_second']=sum(1 for r in rows if r>=1296)
        rec['n_rows_total']=len(rows); rec['cols_increasing']=all(c['columns'][i]<c['columns'][i+1] for i in range(len(c['columns'])-1))
        # non-redundant determinant check: also det of rows sorted? report
        # zero completion two-time mean
        _,Mzh,PIzh=jac_all(p,I,OM,'zero_completion',1)
        _,Mz2,PIz2=jac_all(p,I,OM,'zero_completion',2)
        rec['rank_zero_completion_mean_stack']=rank_mod(np.vstack([PIzh,PIz2]),p)
        # zero anchor
        Oah,Mah,PIah=jac_all(p,I,OM,'zero_anchor',1)
        rec['zero_anchor_ranks']=[rank_mod(Oah,p),rank_mod(PIah,p),rank_mod(np.vstack([Oah,PIah]),p)]
        # N_h, N_2h rank
        D=build(p,I,OM,'coupled')
        rec['rank_N_h']=rank_mod(D['U'][18:,:18],p); rec['rank_N_2h']=rank_mod(D['U2'][18:,:18],p)
        # triangular
        tds={}
        for n in (1,2):
            O,C=triangular_all(p,I,OM,n)
            t=next(x for x in tri if x['p']==p and x['time_multiple']==n)
            dO=det_mod(O[np.ix_(t['O']['rows'],t['O']['columns'])],p)
            dC=det_mod(C[np.ix_(t['C']['rows'],t['C']['columns'])],p)
            tds[str(n)]={'rank_O':rank_mod(O,p),'rank_C':rank_mod(C,p),'det_O':dO,'det_C':dC,
                         'cert_O':t['O']['determinant_mod_p'],'cert_C':t['C']['determinant_mod_p']}
        rec['triangular']=tds
        out.append(rec); print(json.dumps(rec,indent=2),flush=True)
    (OUT/'independent_full_replay.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()
