"""Recompute every table from the released per-map metrics and compare it with the released tables (CPU).

Example
-------
    python scripts/verify_reproduction.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    released = ROOT / "results" / "tables"
    with tempfile.TemporaryDirectory() as tmp:
        print("Recomputing every table from results/attributions and results/validity (a few minutes) ...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_analyses.py"), "--results", str(ROOT / "results"),
                        "--out", tmp], check=True, stdout=subprocess.DEVNULL)
        files = sorted(released.glob("*.csv"))
        failures = 0
        for f in files:
            a, b = pd.read_csv(f), pd.read_csv(Path(tmp) / f.name)
            ok = a.shape == b.shape and list(a.columns) == list(b.columns)
            diff = 0.0
            if ok:
                num = a.select_dtypes("number").columns
                if len(num):
                    diff = float(np.nanmax(np.abs(a[num].values.astype(float) - b[num].values.astype(float))))
                    ok = diff < 1e-9 and (a[num].isna().values == b[num].isna().values).all()
                txt = [c for c in a.columns if c not in num]
                ok = ok and a[txt].fillna("").astype(str).equals(b[txt].fillna("").astype(str))
            failures += not ok
            print(f"{'OK  ' if ok else 'DIFF'}  {f.name}  (max |difference| {diff:.1e})")
    print(f"\n{len(files) - failures} of {len(files)} tables reproduced exactly.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
