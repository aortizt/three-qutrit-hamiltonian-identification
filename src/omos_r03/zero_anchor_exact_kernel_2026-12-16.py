#!/usr/bin/env python3
"""Exact Q(i,omega) verification that a specific diagonal X lies in the kernel
of the odd Jacobian at H6=0, t=1, alpha=pi/2."""
import itertools
from fractions import Fraction as F

class QW:
    __slots__=('a','b')
    def __init__(self,a=0,b=0):
        self.a=a if isinstance(a,F) else F(a)
        self.b=b if isinstance(b,F) else F(b)
    def __add__(self,o):
        o=o if isinstance(o,QW) else QW(o); return QW(self.a+o.a,self.b+o.b)
    __radd__=__add__
    def __neg__(self): return QW(-self.a,-self.b)
    def __sub__(self,o): return self+(-(o if isinstance(o,QW) else QW(o)))
    def __rsub__(self,o): return (o if isinstance(o,QW) else QW(o))+(-self)
    def __mul__(self,o):
        o=o if isinstance(o,QW) else QW(o)
        return QW(self.a*o.a-self.b*o.b, self.a*o.b+self.b*o.a-self.b*o.b)
    __rmul__=__mul__
    def conj(self): return QW(self.a-self.b,-self.b)
    def inv(self):
        norm=self.a*self.a-self.a*self.b+self.b*self.b
        c=self.conj(); return QW(c.a/norm,c.b/norm)
    def __truediv__(self,o): return self*(o if isinstance(o,QW) else QW(o)).inv()
    def __eq__(self,o):
        o=o if isinstance(o,QW) else QW(o); return self.a==o.a and self.b==o.b
    def zero(self): return self.a==0 and self.b==0
    def __repr__(self): return f"({self.a}+{self.b}w)"

class QIW:
    # a + b i, with a,b in Q(omega)
    __slots__=('a','b')
    def __init__(self,a=None,b=None):
        self.a=a if isinstance(a,QW) else QW(0 if a is None else a)
        self.b=b if isinstance(b,QW) else QW(0 if b is None else b)
    def __add__(self,o):
        o=o if isinstance(o,QIW) else QIW(o); return QIW(self.a+o.a,self.b+o.b)
    __radd__=__add__
    def __neg__(self): return QIW(-self.a,-self.b)
    def __sub__(self,o): return self+(-(o if isinstance(o,QIW) else QIW(o)))
    def __rsub__(self,o): return (o if isinstance(o,QIW) else QIW(o))+(-self)
    def __mul__(self,o):
        o=o if isinstance(o,QIW) else QIW(o)
        # (a+bi)(c+di)=(ac-bd)+(ad+bc)i
        return QIW(self.a*o.a-self.b*o.b, self.a*o.b+self.b*o.a)
    __rmul__=__mul__
    def conj(self): return QIW(self.a.conj(), -self.b.conj())
    def inv(self):
        # (a+bi)^-1 = (a-bar? actually conj / (a^2+b^2)) in commutative field
        den=self.a*self.a+self.b*self.b # wait i^2=-1, norm (a+bi)(a-bi)=a^2+b^2 where a,b commute
        c=self.conj(); return QIW(c.a/den,c.b/den)
    def __truediv__(self,o): return self*(o if isinstance(o,QIW) else QIW(o)).inv()
    def zero(self): return self.a.zero() and self.b.zero()
    def __eq__(self,o):
        o=o if isinstance(o,QIW) else QIW(o); return self.a==o.a and self.b==o.b
    def __repr__(self): return f"[{self.a}+i {self.b}]"

Z0=QIW(0,0); O1=QIW(1,0); Iunit=QIW(0,1); INV3=QIW(QW(F(1,3),0),QW(0,0))
w0=QW(0,1); w2=QW(-1,-1) # omega^2 = -1 - omega
# omega powers in QW/QIW
def wp(k): return QIW(QW(1,0),QW(0,0)) if k%3==0 else (QIW(w0,QW(0,0)) if k%3==1 else QIW(w2,QW(0,0)))

words=list(itertools.product(range(3),repeat=3)); ix={w:i for i,w in enumerate(words)}
S=[i for i,w in enumerate(words) if len(set(w))==3]
Bidx=[i for i,w in enumerate(words) if len(set(w))==2]
Bwords=[words[i] for i in Bidx]
# A word index in full 27 and local apply function
def apply_local(op_index, vec):
    m,x=op_index
    out=[Z0]*27
    # 3x3 matrix P[a,b]
    P=[[None]*3 for _ in range(3)]
    for a in range(3):
        for b in range(3):
            exp=((-a+b)*x)%3
            P[a][b]=wp(exp)*INV3
    for idx,word in enumerate(words):
        c=vec[idx]
        if c.zero(): continue
        b=word[m]
        for a in range(3):
            coeff=P[a][b]
            if coeff.zero(): continue
            nw=list(word); nw[m]=a
            ni=ix[tuple(nw)]
            out[ni]=out[ni]+coeff*c
    return out

def vec_from_S(v6):
    out=[Z0]*27
    for col,j in enumerate(S):
        out[j]=v6[col]
    return out

# prep vectors: unnormalized basis, e_j+e_k, e_j+i e_k
preps=[]
for j in range(6):
    v=[Z0]*6; v[j]=O1; preps.append(v)
for j,k in itertools.combinations(range(6),2):
    v=[Z0]*6; v[j]=O1; v[k]=O1; preps.append(v)
    v=[Z0]*6; v[j]=O1; v[k]=Iunit; preps.append(v)
assert len(preps)==36

# diagonal signs extracted from numerical null vector
sign_pattern=[1,-1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,1,-1]
# Verify sign aligns with Bwords order
assert len(sign_pattern)==18
signs={Bwords[j]:sign_pattern[j] for j in range(18)}
# For each prep/source/detector: w=F_B^dag B_source V v (18), a=F_B^dag A_det V v (18)
# Check Re(a^dag X w)=0 exactly.
bad=[]; checked=0
for pi,v6 in enumerate(preps):
    Vv=vec_from_S(v6)
    # source w for 6 sources
    ws=[]
    for src in [(m,x) for m in range(3) for x in range(2)]:
        Bv=apply_local(src,Vv)
        w=[Bv[Bidx[j]] for j in range(18)]
        ws.append(w)
    # detector a for 6 detectors
    dets=[(m,x) for m in range(3) for x in range(2)]
    # compare all combos
    for src_i,w in enumerate(ws):
        for det in dets:
            Av=apply_local(det,Vv)
            a=[Av[Bidx[j]] for j in range(18)]
            val=Z0
            for j in range(18):
                # a_j^* * X_jj * w_j
                val = val + a[j].conj() * QIW(signs[Bwords[j]],0) * w[j]
            # Need Re(val)= (val+val.conj())/2 in QIW, i.e. imaginary part QW b should be zero
            # val = A + i B, Re= A (where A in Q(omega), B in Q(omega))
            # But "Re" of complex number after embedding omega? a_j^* w_j can still have omega; physical real part is (val+conj)/2, which in QIW has b=0 but a may be nonzero in Q(omega) whose complex value may not be real? Wait val+conj cancels i component, leaves 2*Re_i, which is in Q(omega), not necessarily rational but physical complex conjugation sends omega too. Need full complex conjugation of omega and i. Our QIW.conj only conjugates i? I defined QIW.conj as QW.conj for a and -b, which conjugates omega too! Good. So val.conj() conjugates both i and omega. Then (val+conj)/2 is in QW component a' with zero b'. Physical Re must be zero in C -> a' must be zero in Q(omega).
            rec=(val+val.conj())
            # Should equal 0 in QIW if Re=0
            if not rec.zero():
                bad.append((pi,src_i,det,str(val),str(rec)))
                if len(bad)>5: break
            checked+=1
        if len(bad)>5: break
    if len(bad)>5: break
print('checked',checked,'bad',len(bad))
for b in bad[:5]: print(b)
assert not bad
print('EXACT KERNEL CHECK PASSED: Re(a^dagger X w)=0 for all',checked,'settings')
