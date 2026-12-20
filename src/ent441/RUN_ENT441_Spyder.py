"""ENT441 exact modular certificate. Adapted from Claude c1_modular.py, with new unitary tangent and two-time derivative. Run F5. No external input required."""
import sys, itertools, json
import numpy as np

p=1009
from pathlib import Path
import hashlib
OUT=Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def inv(a):
    return pow(int(a) % p, p - 2, p)


def matinv(M):
    n = M.shape[0]
    A = np.concatenate([M % p, np.eye(n, dtype=np.int64)], 1)
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r, c] % p)
        A[[c, piv]] = A[[piv, c]]
        A[c] = A[c] * inv(A[c, c]) % p
        for r in range(n):
            if r != c and A[r, c]:
                A[r] = (A[r] - A[r, c] * A[c]) % p
    return A[:, n:]


def rank_mod(M):
    A = M.copy() % p
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        nz = np.nonzero(A[r:, c])[0]
        if len(nz) == 0:
            continue
        piv = r + nz[0]
        A[[r, piv]] = A[[piv, r]]
        A[r] = A[r] * inv(A[r, c]) % p
        col = A[:, c].copy(); col[r] = 0
        A = (A - np.outer(col, A[r])) % p
        r += 1
        if r == rows:
            break
    return r


WORDS = list(itertools.product(range(3), repeat=3))
IDX = {w: 9 * w[0] + 3 * w[1] + w[2] for w in WORDS}
SECTOR = sorted(w for w in WORDS if len(set(w)) == 3)
COMP = sorted(w for w in WORDS if len(set(w)) == 2) + [(0, 0, 0), (1, 1, 1), (2, 2, 2)]



def build(I, Wm, n, coupled):
    """Evaluate all needed matrices under the embedding i->I, omega->Wm."""
    r5,r10=inv(5),inv(10)
    # local Fourier projector n(x)_{pq} = omega^{(q-p)x}/3
    def n1(x):
        return np.array([[pow(Wm, ((q - pp) * x) % 3, p) * inv(3) % p for q in range(3)] for pp in range(3)], dtype=np.int64)
    def local(op, m):
        ops = [np.eye(3, dtype=np.int64)] * 3; ops[m] = op
        return np.kron(np.kron(ops[0], ops[1]), ops[2]) % p
    locs = [local(n1(x), m) for m in range(3) for x in (0, 1)]
    V = np.zeros((27, 6), np.int64)
    for j, w in enumerate(SECTOR): V[IDX[w], j] = 1
    Cm = np.zeros((27, 21), np.int64)
    for j, w in enumerate(COMP): Cm[IDX[w], j] = 1
    def swap(a, b):
        S = np.zeros((27, 27), np.int64)
        for w in WORDS:
            w2 = list(w); w2[a], w2[b] = w2[b], w2[a]; S[IDX[tuple(w2)], IDX[w]] = 1
        return S
    R6 = (np.diag([0, r5, 4 * r5, 7 * r5, 11 * r5, 16 * r5]) +
          V.T @ (swap(0, 1) + 7 * r10 * swap(1, 2) + r5 * swap(0, 2)) @ V) % p
    Id = np.eye(6, dtype=np.int64)
    Uc = (Id - I * R6) % p @ matinv((Id + I * R6) % p) % p
    R = np.array([[((17*(min(j,k)+1)+31*(max(j,k)+1)+7*(j+1)*(k+1))%23)-11 for k in range(21)] for j in range(21)],dtype=np.int64) if coupled else np.zeros((21,21),dtype=np.int64)
    Id21 = np.eye(21,dtype=np.int64)
    U1 = (40*Id21-I*R)%p @ matinv((40*Id21+I*R)%p)%p
    Un = U1 if n==1 else U1@U1%p
    Ucn = Uc if n==1 else Uc@Uc%p
    U = (V @ Ucn @ V.T + Cm @ Un @ Cm.T) % p
    preps = []
    for j in range(6):
        e = np.zeros(6, np.int64); e[j] = 1; preps.append(e)
    for j, k in itertools.combinations(range(6), 2):
        e = np.zeros(6, np.int64); e[j] = 1; e[k] = 1; preps.append(e)
        e = np.zeros(6, np.int64); e[j] = 1; e[k] = I; preps.append(e)
    basis = []
    for j in range(21):
        E = np.zeros((21, 21), np.int64); E[j, j] = 1; basis.append(E)
    for j, k in itertools.combinations(range(21), 2):
        E = np.zeros((21, 21), np.int64); E[j, k] = E[k, j] = 1; basis.append(E)
        E = np.zeros((21, 21), np.int64); E[j, k] = I; E[k, j] = (-I) % p; basis.append(E)
    z = {+1: (-1 - I) % p, -1: (-1 + I) % p}   # z_s = e^{-i s pi/2} - 1
    G=np.array(basis)%p
    dU=(-I*(U1@G%p))%p
    dUn=dU if n==1 else (dU@U1+U1@dU)%p
    return dict(locs=locs, V=V, C=Cm, U=U, U1=U1, Uc=Uc, preps=preps, basis=dUn, z=z, I=I)


def pieces(E, pi_kick):
    """Return state and tangent ket vectors z*d(U^n)*C^T*B*V*v."""
    if pi_kick: E["z"]={1:-2%p,-1:-2%p}
    psi, rhs = {}, {}
    for ip_, v in enumerate(E["preps"]):
        x0 = E["V"] @ v % p
        for isrc, B in enumerate(E["locs"]):
            Bx = B @ x0 % p
            srcC = E["C"].T @ Bx % p
            dWs = np.einsum('kij,j->ki', E["basis"], srcC) % p   # 441 x 21
            for s in (+1, -1):
                psi[(ip_, isrc, s)] = E["U"] @ ((x0 + E["z"][s] * Bx) % p) % p
                rhs[(ip_, isrc, s)] = dWs * E["z"][s] % p
    return psi, rhs



def jac(ip,wp,n,coupled,pi_kick):
    E1=build(ip,wp,n,coupled); E2=build(-ip%p,wp*wp%p,n,coupled)
    assert np.array_equal(E2['U1'].T@E1['U1']%p,np.eye(21,dtype=int))
    assert np.array_equal(E2['Uc'].T@E1['Uc']%p,np.eye(6,dtype=int))
    psi1,rhs1=pieces(E1,pi_kick); psi2,rhs2=pieces(E2,pi_kick)
    rows={1:[],-1:[]}
    for v in range(36):
        for b in range(6):
            for a in range(6):
                for sign in ([1] if pi_kick else [1,-1]):
                    key=(v,b,sign)
                    bra=psi2[key]@E1['locs'][a]%p@E1['C']%p
                    brac=psi1[key]@E2['locs'][a]%p@E2['C']%p
                    rows[sign].append((rhs1[key]@bra+rhs2[key]@brac)%p)
    return np.array(rows[1]) if pi_kick else (np.array(rows[1])-np.array(rows[-1]))%p

def select_minor(M):
    A=M.copy()%p; order=np.arange(len(A)); rows=[]; cols=[]; d=1; r=0
    for c in range(A.shape[1]):
        nz=np.flatnonzero(A[r:,c]);
        if not len(nz): continue
        k=r+int(nz[0]); A[[r,k]]=A[[k,r]]; order[[r,k]]=order[[k,r]]
        v=int(A[r,c]); d=d*v%p; rows.append(int(order[r])); cols.append(c)
        A[r,c:]=A[r,c:]*inv(v)%p
        A[r+1:,c:]=(A[r+1:,c:]-A[r+1:,c,None]*A[r,c:])%p
        r+=1
        if r==len(A): break
    return dict(rank=r,rows=rows,columns=cols,determinant_mod_p=int(d))
def detmod(M):
    A=M.copy()%p; d=1
    for j in range(len(A)):
        nz=np.flatnonzero(A[j:,j]);
        if not len(nz): return 0
        k=j+int(nz[0]);
        if k!=j: A[[j,k]]=A[[k,j]]; d=-d
        v=int(A[j,j]); d=d*v%p
        A[j+1:,j:]=(A[j+1:,j:]-A[j+1:,j,None]*inv(v)%p*A[j,j:])%p
    return int(d%p)
def main():
    global p
    results=[]
    for p,ip,wp in [(1009,469,374),(1093,530,151)]:
        assert (ip*ip+1)%p==0 and (wp*wp+wp+1)%p==0
        J=[jac(ip,wp,n,True,True) for n in (1,2)]; stack=np.vstack(J)
        cert=select_minor(stack); d=detmod(stack[np.ix_(cert['rows'],cert['columns'])]); assert d==cert['determinant_mod_p']!=0
        item=dict(p=p,i=ip,omega=wp,single=[select_minor(x)['rank'] for x in J],two_time=cert,rank_Nh=select_minor(build(ip,wp,1,True)['U1'][18:,:18])['rank'],matrix_sha256=hashlib.sha256(stack.astype('<i8').tobytes()).hexdigest())
        O=[jac(ip,wp,n,True,False) for n in (1,2)]; item['odd_single']=[select_minor(x)['rank'] for x in O]; item['odd_two_time']=select_minor(np.vstack(O))['rank']
        Z=[jac(ip,wp,n,False,True) for n in (1,2)]; item['zero_mean_two_time']=select_minor(np.vstack(Z))['rank']
        print(p,{k:v for k,v in item.items() if k!='two_time'},'rank/det',cert['rank'],d,flush=True)
        np.savez_compressed(OUT/f'jacobian_mod_{p}.npz',mean_h=J[0],mean_2h=J[1]); results.append(item)
    (OUT/'exact_certificate.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__': main()
