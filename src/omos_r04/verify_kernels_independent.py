"""Independent exact verification of the 9 odd and 29 mean zero-anchor kernel lifts.
Arithmetic in Z[i,omega] basis (1,i,omega,i*omega), with denominators 3 cleared in the
reduced formulas. No import of OMOS/ENT helper code.
"""
import json, itertools, re, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/'r04_replay'
OUT = ROOT/'fresh_replay_results'
OUT.mkdir(exist_ok=True)

# ring table: basis 1,i,w,iw
def rmul(x,y):
    a,b,c,d=x; e,f,g,h=y
    # expanded from (a+bi+cw+diw)(e+fi+gw+hiw), w^2=-1-w, i^2=-1
    return (
        a*e - b*f - c*g + d*h,
        a*f + b*e + c*h + d*g - d*g,  # placeholder; compute via table below
        a*g + c*e - c*g + d*h,
        a*h + b*g + c*f + d*e - c*h - d*g
    ) if False else None
# Correct multiplication table
TAB={}
def _add(acc, coeff, idx): acc[idx]+=coeff
# e0=1,e1=i,e2=w,e3=iw
_relations={ (0,0):[(1,0)],(0,1):[(1,1)],(0,2):[(1,2)],(0,3):[(1,3)],
 (1,0):[(1,1)],(1,1):[(-1,0)],(1,2):[(1,3)],(1,3):[(-1,2)],
 (2,0):[(1,2)],(2,1):[(1,3)],(2,2):[(-1,0),(-1,2)],(2,3):[(-1,1),(-1,3)],
 (3,0):[(1,3)],(3,1):[(-1,2)],(3,2):[(-1,1),(-1,3)],(3,3):[(1,0),(1,2)]}
def radd(x,y): return tuple(x[k]+y[k] for k in range(4))
def rsub(x,y): return tuple(x[k]-y[k] for k in range(4))
def rmul(x,y):
    out=[0,0,0,0]
    for j in range(4):
        for k in range(4):
            if x[j] and y[k]:
                for c,idx in _relations[(j,k)]: out[idx]+=c*x[j]*y[k]
    return tuple(out)
def rconj(x):
    a,b,c,d=x
    return (a-c, -b+d, -c, d)
def rscale(x,c): return tuple(c*v for v in x)
ZERO=(0,0,0,0); ONE=(1,0,0,0); II=(0,1,0,0); WW=(0,0,1,0)
def iszero(x): return all(v==0 for v in x)

# Parse support coefficient strings into 3*value in Z[i,omega]
def parse_val(s):
    s=str(s)
    # rational or +/- rational * sqrt(3)
    m=re.fullmatch(r'(-?)(?:(\d+)\*)?sqrt\(3\)(?:/(\d+))?',s)
    if m:
        num=int(m.group(2) or 1); den=int(m.group(3) or 1)
        a=(-num if m.group(1) else num)
        # 3 * (a/den)*sqrt3 = (3a/den)*(-i-2iw)
        assert (3*a)%den==0
        k=(3*a)//den
        return (0,-k,0,-2*k)
    # integer or fraction
    from fractions import Fraction
    fr=Fraction(s)
    assert (3*fr).denominator==1
    return (int(3*fr),0,0,0)

def support_to_W(v):
    W=[[ZERO for _ in range(21)] for _ in range(21)]
    for kind,a,b,val in v['support']:
        c=parse_val(val)
        if kind=='A':
            c=rmul(II,c)  # i*val
            W[a][b]=radd(W[a][b],c)
            if a!=b: W[b][a]=radd(W[b][a],rscale(c,-1))  # -i*val (conj)
        elif kind=='S':
            W[a][b]=radd(W[a][b],c)
            if a!=b: W[b][a]=radd(W[b][a],c)
        elif kind=='D':
            assert a==b
            W[a][a]=radd(W[a][a],c)
        else: raise ValueError(kind)
    # verify Hermitian W = W^\dagger
    for a in range(21):
        for b in range(21):
            assert W[b][a]==rconj(W[a][b]), (a,b,W[a][b],W[b][a])
    return W

def matvec_ring(M, vec):
    # M list of rows of ring elements; vec list ring
    n=len(M); m=len(vec)
    return [tuple(sum((rmul(M[i][j],vec[j])[k] for j in range(m)),0) for k in range(4)) for i in range(n)]

def build_ops():
    words=list(itertools.product(range(3),repeat=3))
    ix={w:i for i,w in enumerate(words)}
    ops=[]
    for m in range(3):
        for x in (0,1):
            P=[[ZERO for _ in range(27)] for _ in range(27)]
            for j,w in enumerate(words):
                for k in range(3):
                    z=list(w); z[m]=k; r=ix[tuple(z)]
                    e=((w[m]-k)*x)%3
                    # 3*n_m(x) entry = omega^e
                    if e==0: c=ONE
                    elif e==1: c=WW
                    else: c=(-1,0,-1,0)
                    P[r][j]=radd(P[r][j],c)
            ops.append(P)
    return words,ix,ops

def main():
    words,ix,ops=build_ops()
    # sector and complement orderings
    S=[j for j,w in enumerate(words) if len(set(w))==3]
    B=[j for j,w in enumerate(words) if len(set(w))==2]
    Dk=[ix[(0,0,0)],ix[(1,1,1)],ix[(2,2,2)]]
    Q=[j for j,w in enumerate(words) if len(set(w))==2]+Dk
    V=[[ONE if j==S[k] else ZERO for k in range(6)] for j in range(27)]
    FB=[[ONE if j==B[k] else ZERO for k in range(18)] for j in range(27)]
    FD=[[ONE if j==Dk[k] else ZERO for k in range(3)] for j in range(27)]
    # preparations v: 6 basis + (e_j+e_k, e_j+i e_k)
    vs=[]
    for j in range(6):
        e=[ZERO]*6; e[j]=ONE; vs.append(e)
    for j,k in itertools.combinations(range(6),2):
        e=[ZERO]*6; e[j]=ONE; e[k]=ONE; vs.append(e)
        e=[ZERO]*6; e[j]=ONE; e[k]=II; vs.append(e)
    # precompute P_ABB (18x18) and P_G (18x3) per detector a
    P_ABB=[]; P_G=[]; a3=[]
    for a in range(6):
        A=ops[a]
        abb=[[A[B[i]][B[j]] for j in range(18)] for i in range(18)]
        P_ABB.append(abb)
        pg=[[A[B[i]][Dk[d]] for d in range(3)] for i in range(18)]
        P_G.append(pg)
        M=[[A[B[i]][S[l]] for l in range(6)] for i in range(18)]
        a3.append(M)
    # precompute w3=FB^T Bop V v for each prep b and source b
    w3=[]; # [prep][source] -> 18 vector
    for ip,v in enumerate(vs):
        row=[]
        for b in range(6):
            Bop=ops[b]
            # x0 = V v (27-vector ring)
            x0=[ZERO]*27
            for j in range(6): x0[S[j]]=v[j]
            Bv=matvec_ring(Bop,x0)
            w=[Bv[B[i]] for i in range(18)]
            row.append(w)
        w3.append(row)
    # precompute a3_vec[prep][detector]
    a3v=[[None]*6 for _ in range(36)]
    for ip,v in enumerate(vs):
        for a in range(6):
            a3v[ip][a]=matvec_ring(a3[a],v)
    # binomial/mean kernel checks
    def check_vector(vec, typ):
        W=support_to_W(vec)
        X=[[W[i][j] for j in range(18)] for i in range(18)]
        Z=[[W[18+r][j] for j in range(18)] for r in range(3)]
        # assert dark-dark zero
        for r in range(3):
            for s in range(3):
                assert iszero(W[18+r][18+s])
        for ip in range(36):
            for b in range(6):
                w=w3[ip][b]
                for a in range(6):
                    # helper: conjugation wbar = [rconj(x) for x in w]
                    wb=[rconj(x) for x in w]
                    if typ=='odd':
                        aa=[rconj(x) for x in a3v[ip][a]]
                        # Z_odd = a3^dag X w3 = sum_i,j conj(a_i) X_ij w_j
                        z=ZERO
                        for i in range(18):
                            if iszero(aa[i]): continue
                            for j in range(18):
                                if not iszero(X[i][j]) and not iszero(w[j]):
                                    z=radd(z,rmul(rmul(aa[i],X[i][j]),w[j]))
                        tot=radd(z,rconj(z))
                        assert iszero(tot), ('odd fail',ip,b,a,tot)
                    else:
                        # y = (P_ABB-I) w
                        y=[ZERO]*18
                        for i in range(18):
                            s=ZERO
                            for j in range(18):
                                s=radd(s,rmul(P_ABB[a][i][j],w[j]))
                            y[i]=rsub(s,w[i])
                        # Z1 = i w^dag X y
                        z1=ZERO
                        for i in range(18):
                            for j in range(18):
                                if not iszero(X[i][j]) and not iszero(y[j]):
                                    t=rmul(rmul(wb[i],X[i][j]),y[j])
                                    z1=radd(z1,rmul(II,t))
                        # Z2 = -i a^dag X w
                        aa=[rconj(x) for x in a3v[ip][a]]
                        z2=ZERO
                        for i in range(18):
                            if iszero(aa[i]): continue
                            for j in range(18):
                                if not iszero(X[i][j]) and not iszero(w[j]):
                                    t=rmul(rmul(aa[i],X[i][j]),w[j])
                                    z2=radd(z2,rmul((0,-1,0,0),t))  # -i
                        # Z3 = -i w^dag P_G Z w; u_d = sum_i conj(w_i) P_G[i,d]
                        u=[ZERO]*3
                        for d in range(3):
                            s=ZERO
                            for i in range(18):
                                s=radd(s,rmul(wb[i],P_G[a][i][d]))
                            u[d]=s
                        z3=ZERO
                        for d in range(3):
                            for j in range(18):
                                if not iszero(Z[d][j]) and not iszero(w[j]):
                                    t=rmul(rmul(u[d],Z[d][j]),w[j])
                                    z3=radd(z3,rmul((0,-1,0,0),t))
                        # 2(Z1+adj) - (Z2+adj) + 2(Z3+adj) = 0
                        tot=ZERO
                        tot=radd(tot,rscale(radd(z1,rconj(z1)),2))
                        tot=rsub(tot,radd(z2,rconj(z2)))
                        tot=radd(tot,rscale(radd(z3,rconj(z3)),2))
                        assert iszero(tot), ('mean fail',ip,b,a,tot)
        return True
    # load and check
    out={}
    for typ in ('odd','mean'):
        fn=BUNDLE/f'omos_replay/zero_anchor_{typ}_exact_kernels_2026-12-16.json'
        vs=json.load(open(fn))
        coords=[]
        for idx,v in enumerate(vs):
            check_vector(v,typ)
            W=support_to_W(v)
            # coefficient vector in basis (1,i,w,iw) over integers; flatten 441 entries
            arr=[]
            for i in range(21):
                for j in range(21):
                    arr.extend(W[i][j])
            coords.append(arr)
        # rank mod 1009 of coordinate matrix (over Q rank >= mod p rank)
        M=np.array(coords,dtype=np.int64)%1009
        # rank
        r=0; nrow,ncol=M.shape
        for c in range(ncol):
            if r>=nrow: break
            nz=np.flatnonzero(M[r:,c])
            if len(nz)==0: continue
            piv=r+int(nz[0]); M[[r,piv]]=M[[piv,r]]
            M[r]=(M[r]*pow(int(M[r,c]),1007,1009))%1009
            if r+1<nrow:
                fac=M[r+1:,c].copy()
                M[r+1:,c:]=(M[r+1:,c:]-fac[:,None]*M[r,c:])%1009
            r+=1
        out[typ]={'vectors':len(vs),'all_kernel_identities_zero':True,'rank_mod_1009':r,'sha256':hashlib.sha256(open(fn,'rb').read()).hexdigest()}
        print(typ,out[typ],flush=True)
    (OUT/'verify_kernels_independent.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__': main()
