"""Run the whole pipeline:  python code/run_all.py   (about 7 minutes on 4 cores; step 03 alone takes ~10 s)."""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
for step in ["01_prepare.py", "02_fit_models.py", "03_export.py"]:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, step)], check=True)
print(f"\nall done in {(time.time()-t0)/60:.1f} min")
