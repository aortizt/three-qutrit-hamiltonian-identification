from pathlib import Path
"""Exact/numerical checks of the r04 analytic identities and circuit/gate claims.
SymPy for exact algebra; numpy for the 27-dim circuit and partial traces.
"""
import itertools, json, math
from fractions import Fraction as F
from math import comb
import numpy as np
import sympy as sp

OUT=[]
def check(name, ok, detail=""):
    OUT.append((name,bool(ok),detail)); print(("PASS" if ok else "FAIL"), name, detail)

# 1. 2/3 slope witness
s3=sp.sqrt(3); w=-sp.Rational(1,2)+sp.I*s3/2
u=sp.Matrix([1,1,1])/s3; v=sp.Matrix([1,w**2,w])/s3
B=u*u.H; A=v*v.H; K=sp.diag(0,3,3)
M=-(B*(K*A-A*K)-(K*A-A*K)*B)
M=sp.simplify(M)
diag=[sp.simplify(M[i,i]) for i in range(3)]
check("slope 2/3 entry", sp.simplify(M[0,0]-sp.Rational(2,3))==0, f"diag={diag}")
check("slope diag (2/3,-1/3,-1/3)", diag==[sp.Rational(2,3),-sp.Rational(1,3),-sp.Rational(1,3)], str(diag))

# 2. 8/27 gap and angle values
alpha,t=sp.symbols('alpha t', real=True)
gap=sp.Rational(8,27)*sp.sin(alpha/2)**2*sp.sin(2*t)
check("gap at (pi/2,pi/4)", sp.simplify(gap.subs({alpha:sp.pi/2,t:sp.pi/4})-sp.Rational(4,27))==0)
check("gap at (pi,pi/4)", sp.simplify(gap.subs({alpha:sp.pi,t:sp.pi/4})-sp.Rational(8,27))==0)
a04=float(gap.subs({alpha:0.04,t:math.pi/4}))
check("gap alpha=0.04 approx 1.19e-4", abs(a04-1.19e-4)<1e-6, f"{a04:.6e}")
g_pi=float(gap.subs({alpha:math.pi*1.05,t:math.pi/4}))/float(gap.subs({alpha:math.pi,t:math.pi/4}))-1
g_pi2=float(gap.subs({alpha:math.pi/2*1.05,t:math.pi/4}))/float(gap.subs({alpha:math.pi/2,t:math.pi/4}))-1
check("5% overrotation pi -0.6%", abs(g_pi-(-0.00616))<2e-4, f"{g_pi*100:.4f}%")
check("5% overrotation pi/2 +7.8%", abs(g_pi2-0.07846)<2e-4, f"{g_pi2*100:.4f}%")

# 3. equal-marginal obstruction
words=list(itertools.product(range(3),repeat=3)); ix={x:i for i,x in enumerate(words)}
def vec(x):
    v=np.zeros(27,dtype=complex); v[ix[x]]=1; return v
pp=(vec((0,1,2))+1j*vec((1,2,0)))/np.sqrt(2); pm=(vec((0,1,2))-1j*vec((1,2,0)))/np.sqrt(2)
rp=np.outer(pp,pp.conj()); rm=np.outer(pm,pm.conj())
def swap(a,b):
    M=np.zeros((27,27),dtype=complex)
    for j,x in enumerate(words):
        z=list(x); z[a],z[b]=z[b],z[a]; M[ix[tuple(z)],j]=1
    return M
H=swap(0,1)+0.7*swap(1,2)
dr=-1j*(H@(rp-rm)-(rp-rm)@H)
def ptrace(rho,keep):
    keep=list(keep); other=[k for k in range(3) if k not in keep]
    d=3**len(keep); out=np.zeros((d,d),dtype=complex)
    for iw in itertools.product(range(3),repeat=3):
        for jw in itertools.product(range(3),repeat=3):
            if all(iw[k]==jw[k] for k in other):
                ii=sum(iw[k]*3**(len(keep)-1-idx) for idx,k in enumerate(keep))
                jj=sum(jw[k]*3**(len(keep)-1-idx) for idx,k in enumerate(keep))
                out[ii,jj]+=rho[ix[iw],ix[jw]]
    return out
# trace out register 0,1,2 -> keep pairs (1,2),(0,2),(0,1)
gaps=[np.linalg.norm(ptrace(dr,(1,2)),'fro')**2, np.linalg.norm(ptrace(dr,(0,2)),'fro')**2, np.linalg.norm(ptrace(dr,(0,1)),'fro')**2]
check("equal-marginal squared gaps 2,149/50,49/50", np.allclose(gaps,[2,149/50,49/50],atol=1e-12), str(gaps))
check("pair norm sqrt(149)/5", abs(math.sqrt(sum(gaps))-math.sqrt(149)/5)<1e-12, f"{math.sqrt(sum(gaps)):.12f}")

# 4. circuit identity Eq (27) on all 27 words
I27=np.eye(27,dtype=complex)
def op_on(m,U3):
    mats=[np.eye(3,dtype=complex)]*3; mats[m]=U3
    return np.kron(np.kron(mats[0],mats[1]),mats[2])
def G(th):
    c,s=np.cos(th),np.sin(th)
    U=np.eye(3,dtype=complex); U[1,1]=c; U[1,2]=s; U[2,1]=-s; U[2,2]=c; return U
def ctrlG(m,th):
    P=np.zeros((3,3),dtype=complex); P[1,1]=1; P1=op_on(m,P)
    return P1@op_on(2,G(th))+(I27-P1)
def Xplus():
    M=np.zeros((27,27),dtype=complex)
    for x in words:
        if x[0]==1:
            z=list(x); z[1]=(z[1]+1)%3; M[ix[tuple(z)],ix[x]]=1
        else: M[ix[x],ix[x]]=1
    return M
def Wpm(sign):
    b=ix[(1,1,2)]; d=ix[(1,1,1)]
    M=np.zeros((27,27),dtype=complex); M[d,b]=1j*sign; M[b,d]=-1j*sign; return M
from scipy.linalg import expm
maxerr=0.0
for sign in (1,-1):
    for tt in (0.3,0.7,1.1,1.7):
        W=Wpm(sign); target=expm(-1j*tt*W)
        seq=[ctrlG(0,sign*tt/3),Xplus(),ctrlG(1,-sign*tt/3),Xplus(),ctrlG(1,-sign*tt/3),Xplus(),ctrlG(1,sign*2*tt/3)]
        P=np.eye(27,dtype=complex)
        for U in seq: P=P@U
        maxerr=max(maxerr,float(np.max(np.abs(P-target))))
check("circuit Eq (27) exact all 27 words", maxerr<1e-13, f"maxerr={maxerr:.3e}")

# 5. binomial table exact
lo=F('0.00000028665157187'); hi=F('0.00000028665157189')
def tail(n,k,p):
    a,b=p.numerator,p.denominator
    if k<=0: return F(1)
    if k>n: return F(0)
    return F(sum(comb(n,j)*a**j*(b-a)**(n-j) for j in range(k,n+1)), b**n)
rows=[(F(7,27),F(11,27),385,145,F('0.90033')),(F(5,27),F(13,27),91,38,F('0.90771')),
      (F(7,27)+F(1,100),F(11,27)-F(1,100),523,194,F('0.90040')),
      (F(5,27)+F(1,100),F(13,27)-F(1,100),104,43,F('0.90068'))]
for idx,(p0,p1,N,K,pw_rep) in enumerate(rows):
    sz=tail(N,K,p0); pw=tail(N,K,p1)
    ok=sz<=lo and pw>=F(9,10) and abs(float(pw)-float(pw_rep))<5e-5
    # minimality: no n<N passes with its minimal critical k
    for n in range(1,N):
        kk=None
        for k in range(1,n+2):
            if tail(n,k,p0)<=lo: kk=k; break
        if kk is not None and tail(n,kk,p1)>=F(9,10): ok=False
    check(f"binomial row {idx+1} n={N},k={K},size={float(sz):.6e},power={float(pw):.6f}", ok, str((float(sz),float(pw))))

# 6. noise scenario table
sc=[("Ideal",(0,0,0,math.inf,math.inf,0),1.0,285,143),("Optimistic",(.001,.005,.01,50,30,1),.910149,344,172),
    ("Moderate",(.005,.02,.03,30,20,1),.764689,487,244),("Stress",(.01,.05,.05,20,10,2),.513371,1081,541)]
for name,(e1,e2,r,T1,T2,tau),eta_rep,N_rep,n_rep in sc:
    vg=(1-e1)**12*(1-e2)**4
    vt=1.0 if (math.isinf(T1) and math.isinf(T2)) else math.exp(-tau*(math.pi/4)*(1/T1+1/T2))
    eta=(1-2*r)*vg*vt
    N=math.ceil(25/(4*(4/27*eta)**2)); n=math.ceil(25/(2*(8/27*eta)**2))
    check(f"noise scenario {name}", abs(eta-eta_rep)<1e-5 and N==N_rep and n==n_rep, f"eta={eta:.6f},N={N},n={n}")
print('ALL ANALYTIC CHECKS PASSED' if all(x[1] for x in OUT) else 'FAILURES PRESENT')
json.dump([{'name':n,'pass':ok,'detail':d} for n,ok,d in OUT], open(Path(__file__).resolve().parents[1]/'fresh_replay_results'/'analytic_checks.json','w'), indent=2)
