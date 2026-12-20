"""Run all r03 independent checks locally; no network, no scheduling."""
from pathlib import Path
import subprocess, sys
root=Path(__file__).resolve().parent
for args in [('verify_witness.py',),('exact_rank_certificate.py','1009'),('exact_rank_certificate.py','1093')]:
    subprocess.run([sys.executable,str(root/args[0]),*args[1:]],check=True,cwd=root)
print('All r03 numerical and exact certificate checks passed. This does not rerun the historical B/C archive.')
