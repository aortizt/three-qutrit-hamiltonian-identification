"""Regenerate the exceptional-anchor supports, without reading a saved vector.

Uses the operator-level Jacobian from the PRA audit. This additional check was
written during repository curation. It does not replace either exact verifier.
"""
import itertools
import json
from pathlib import Path

import numpy as np

from VERIFY_INDEPENDENT_Spyder import jac


def kernel(A, p):
    """Nullspace in free-coordinate order from forward elimination and backsolve."""
    A = A.copy() % p
    pivots = []
    for j in range(A.shape[1]):
        r = len(pivots)
        candidates = np.flatnonzero(A[r:, j])
        if not candidates.size:
            continue
        i = r + int(candidates[0])
        A[[r, i]] = A[[i, r]]
        A[r, j:] = A[r, j:] * pow(int(A[r, j]), -1, p) % p
        block = A[r+1:, j:]
        block[:] = (block - block[:, :1] * A[r, j:]) % p
        pivots.append(j)
    free = sorted(set(range(A.shape[1])).difference(pivots))
    V = np.zeros((A.shape[1], len(free)), dtype=np.int64)
    V[free] = np.eye(len(free), dtype=np.int64)
    for r, j in reversed(list(enumerate(pivots))):
        V[j] = (-A[r, j+1:] @ V[j+1:]) % p
    return free, V


def small_surd(a, b):
    """Encode (a + b sqrt(3))/3. This witness uses pure terms only."""
    if a and b:
        raise ValueError("Mixed coefficient outside the witness format")
    if a:
        if a % 3:
            raise ValueError("Unexpected rational denominator")
        return str(int(a // 3))
    if b:
        n = abs(int(b))
        num, den = (n // 3, "") if n % 3 == 0 else (n, "/3")
        return ("-" if b < 0 else "") + (f"{num}*" if num != 1 else "") + "sqrt(3)" + den
    return None


def main():
    p, i, w = 1009, 469, 374
    # The two real-field embeddings send sqrt(3) = -i(1 + 2*omega) to ±s.
    s = -i * (1 + 2*w) % p
    if (s*s - 3) % p:
        raise ValueError("Invalid embedding")
    plus, minus = [jac(p, i, z, 1, "zero_anchor")[:2] for z in (w, w*w % p)]
    labels = [("D", j, j) for j in range(21)]
    labels += [(k, j, l) for k in ("S", "A") for j, l in itertools.combinations(range(21), 2)]
    for which, name in enumerate(("odd", "mean")):
        # Odd acts on X. Mean acts on X and Z. Neither depends on Y.
        cols = [c for c, (_, j, k) in enumerate(labels) if j < 18 and (which or k < 18)]
        A, B = plus[which][:, cols], minus[which][:, cols]
        free, U = kernel(A, p)
        other, V = kernel(B, p)
        if free != other or np.any(A @ U % p) or np.any(B @ V % p):
            raise ValueError("Inconsistent null bases")
        # The short lift is a candidate. A modular zero alone is insufficient.
        def center(x):
            return (x + p//2) % p - p//2
        rational = center(3*(U+V)*pow(2, -1, p))
        radical = center(3*(U-V)*pow(2*s, -1, p))
        records = []
        for j, index in enumerate(free):
            support = []
            for k, c in enumerate(cols):
                value = small_surd(rational[k, j], radical[k, j])
                if value is not None:
                    support.append([*labels[c], value])
            records.append({"free": index, "support": support})
        Path(f"{name}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        print(name, len(cols), "columns,", len(free), "candidate lifts")


if __name__ == "__main__":
    main()
