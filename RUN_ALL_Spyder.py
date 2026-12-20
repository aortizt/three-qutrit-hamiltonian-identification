"""Open this root file in Spyder and press F5 for the complete Python replay."""
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    subprocess.run([sys.executable, "-u", str(folder / "reproduce.py"), "--full"],
                   cwd=folder, check=True)
