"""Numerical design audit at the exact witness, equal total shots.
This is NOT an optimal design proof or a robustness guarantee. QR selection uses
known witness and is a local benchmark; no held-out W claimed.
"""
from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import qr,svdvals
from scipy.stats import binom,norm
from fractions import Fraction as F
from math import comb
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'ENT441_r01'))
import RUN_ENT441_Numerical_Spyder as m
z=np.load(ROOT/'ENT441_r01/results/jacobian_hamiltonian_frechet.npz');J=np.vstack([z['h'],z['two_h']]);p=np.concatenate([m.probs(m.W0,t,np.pi)[0].ravel() for t in (1,2)])
assert np.all((p>0)&(p<1)); A=J/np.sqrt(p*(1-p))[:,None]
# 432 first-time + 9 second-time with selection based on residual nullspace
_,_,perm1=qr(A[:1296].T,pivoting=True,mode='economic'); r1=perm1[:432]; _,_,vh=np.linalg.svd(A[r1],full_matrices=True); N=vh[432:].T
_,_,perm2=qr((A[1296:]@N).T,pivoting=True,mode='economic'); r2=1296+perm2[:9]
_,_,perm_all=qr(A.T,pivoting=True,mode='economic')
cert=json.loads((ROOT/'inputs/exact_certificate.json').read_text())
sets={'all_2592':np.arange(2592),'modular_1009':np.array(cert[0]['two_time']['rows']),'modular_1093':np.array(cert[1]['two_time']['rows']),'qr_432_plus_9':np.r_[r1,r2],'qr_unrestricted_441':perm_all[:441]}
out={}
for name,rows in sets.items():
    s=svdvals(A[rows]/np.sqrt(len(rows)));eig=s*s
    out[name]={'settings':len(rows),'second_time':int(sum(rows>=1296)),'rank':int(sum(s>1e-12*s[0])),'E_min':float(eig[-1]),'A_mean_inverse':float(np.mean(1/eig)),'D_mean_log':float(np.mean(np.log(eig))),'cond':float(s[0]/s[-1]),'rows':rows.tolist()}
    print(name,{k:v for k,v in out[name].items() if k!='rows'},flush=True)
# exact rational verification of binomial threshold with rigorous decimal bracket for Phi(-5)
# Bracket used as stated assumption, independently checked with high precision mpmath.
import mpmath as mp
mp.mp.dps=60; alpha=mp.erfc(5/mp.sqrt(2))/2
lo=F('0.00000028665157187');hi=F('0.00000028665157189');assert mp.mpf(lo.numerator)/lo.denominator<alpha<mp.mpf(hi.numerator)/hi.denominator
# SciPy proposes the critical count; exact integer comparisons certify each n.
def tail_num(n,k,p):
    a,b=p.numerator,p.denominator
    if k>n:return 0,b**n
    if k<=0:return b**n,b**n
    # descending recursion to avoid repeated exponentiation
    term=a**n;s=term
    for j in range(n,k,-1):
        num=term*j*(b-a);den=(n-j+1)*a;assert num%den==0;term=num//den;s+=term
    return s,b**n
def cmp_tail(n,k,p,q):
    a,b=tail_num(n,k,p);return a*q.denominator-b*q.numerator
bresults=[]
for a,b,N,K in [(F(7,27),F(11,27),385,145),(F(5,27),F(13,27),91,38),(F(7,27)+F(1,100),F(11,27)-F(1,100),523,194),(F(5,27)+F(1,100),F(13,27)-F(1,100),104,43)]:
    for n in range(1,N+1):
        k=int(binom.isf(float(alpha),n,float(a)))+1
        assert cmp_tail(n,k,a,lo)<=0 and cmp_tail(n,k-1,a,hi)>0
        ok=cmp_tail(n,k,b,F(9,10))>=0
        assert ok==(n==N),(n,k)
    assert k==K
    bresults.append({'p0':str(a),'p1':str(b),'n':N,'k':K,'all_smaller_n_rejected':True,'size':float(binom.sf(k-1,N,float(a))),'power':float(binom.sf(k-1,N,float(b)))})
print('Exact binomial minimum checks',bresults,flush=True)
(ROOT/'results/design_and_binomial.json').write_text(json.dumps({'design':out,'binomial':bresults,'note':'Witness-local Fisher design. No independent held-out W, no optimality guarantee; binomial integer comparisons use stated high-precision normal-tail bracket.'},indent=2))
