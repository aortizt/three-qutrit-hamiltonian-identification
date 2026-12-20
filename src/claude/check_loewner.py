"""Is 'dominated' in the main-text Fisher sentence a Loewner-order statement? (Claude 2026-12-16)"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm
sys.path.insert(0, str(Path(__file__).resolve().parent))
from qutrit_core import *
basis = herm_basis(21)
XZ = np.array([not (np.argwhere(np.abs(b) > 0)[0] >= 18).all() for b in basis])
t = 0.137; Us = expm(-1j * t * R6())
Jp, pp = jacobian_zero_completion(Us, t, np.pi / 2, 1, basis); Jm, pm = jacobian_zero_completion(Us, t, np.pi / 2, -1, basis)
Jpi, ppi = jacobian_zero_completion(Us, t, np.pi, 1, basis)
def F(J, p): A = J[:, XZ] / np.sqrt(p * (1 - p))[:, None]; return A.T @ A / len(p)
Fl, Fp, Fpi = F(np.vstack([Jp, Jm]), np.r_[pp, pm]), F((Jp + Jm) / 2, (pp + pm) / 2), F(Jpi, ppi)
out = {'min_eig(F_labeled - F_pooled)': float(np.linalg.eigvalsh(Fl - Fp)[0]),
       'max_eig(F_labeled - F_pooled)': float(np.linalg.eigvalsh(Fl - Fp)[-1]),
       'min_eig(F_pi - F_pooled)': float(np.linalg.eigvalsh(Fpi - Fp)[0]),
       'min_eig(F_labeled - F_pi)': float(np.linalg.eigvalsh(Fl - Fpi)[0]),
       'max_eig(F_labeled - F_pi)': float(np.linalg.eigvalsh(Fl - Fpi)[-1])}
c = json.load(open(sys.argv[1]))
out['modular_pivot_rows_identical_1009_1093'] = c[0]['two_time']['rows'] == c[1]['two_time']['rows']
out['modular_pivot_rows_same_set'] = sorted(c[0]['two_time']['rows']) == sorted(c[1]['two_time']['rows'])
print(json.dumps(out, indent=1)); (Path(__file__).resolve().parents[1] / 'results/check_loewner.json').write_text(json.dumps(out, indent=1))
