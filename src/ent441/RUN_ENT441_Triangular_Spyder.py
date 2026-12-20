"""Exact two-time triangular readout ranks at the same Cayley witness.
Uses the model/finite-field functions of RUN_ENT441_Spyder; no external data.
"""
import numpy as np, json
import RUN_ENT441_Spyder as e

def coeffs(d,n):
    U=d['U1'] if n==1 else d['U1']@d['U1']%e.p
    H=d['Uc'] if n==1 else d['Uc']@d['Uc']%e.p
    V=d['V']; F=d['C'][:,:18]; D=d['C'][:,18:]; rowsO=[]; rowsC=[]
    for v in d['preps']:
        for B in d['locs']:
            w=F.T@B@V@v%e.p; x=U[:18,:18]@w%e.p
            for A in d['locs']:
                # return a and w separately so conjugation can be applied across embeddings
                a=F.T@A@V@H@v%e.p
                rowsO.append((a,w)); rowsC.append((x,F.T@A@D%e.p,w))
    return rowsO,rowsC

def main():
    res=[]
    for p,i,w in [(1009,469,374),(1093,530,151)]:
        e.p=p
        for n in (1,2):
            d=e.build(i,w,n,True); dc=e.build(-i%p,w*w%p,n,True)
            (O,C),(Oc,Cc)=coeffs(d,n),coeffs(dc,n)
            o=[]; c=[]
            for (a,b),(ac,bc) in zip(O,Oc):
                z=np.outer(ac,b)%p; zc=np.outer(a,bc)%p
                o.append(np.r_[((z-zc)*pow(i,-1,p)).ravel(),(z+zc).ravel()]%p)
            for (x,G,b),(xc,Gc,bc) in zip(C,Cc):
                z=np.outer(xc@G%p,b)%p; zc=np.outer(x@Gc%p,bc)%p
                c.append(np.r_[(z+zc).ravel(),(i*(z-zc)).ravel()]%p)
            record={'p':p,'time_multiple':n}
            for label,M in [('O',np.array(o)),('C',np.array(c))]:
                cert=e.select_minor(M); assert e.detmod(M[np.ix_(cert['rows'],cert['columns'])])==cert['determinant_mod_p']!=0
                record[label]=cert
            print(p,n,[(k,record[k]['rank'],record[k]['determinant_mod_p']) for k in ('O','C')],flush=True)
            res.append(record)
    (e.OUT/'triangular_certificate.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':main()
