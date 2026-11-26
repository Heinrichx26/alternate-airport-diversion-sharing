"""Run the main allocation experiment and its sensitivity settings one after another."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = {
    "main": [],
    "beta_lo": ["--beta-scale", "0.855"],
    "beta_hi": ["--beta-scale", "1.145"],
    "cand_history": ["--cand-mode", "history"],
    "min5": ["--min-size", "5"],
    "within": ["--beta-scale", "0.658", "--tarmac-coefs", "0.0047,0.0062,0.0236,0.0564"],
}

if __name__ == "__main__":
    selected = sys.argv[1:] or list(RUNS)
    for name in selected:
        print("running", name, flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "allocation.py"), "--out", f"alloc_{name}", *RUNS[name]],
                       check=True, cwd=HERE, stdout=subprocess.DEVNULL)
        print("done", name, flush=True)
