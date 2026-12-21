"""Compare the numbers printed in the paper's Tables 1-4, S3 and S4 with the tables in results/tables.

results/reported_in_paper.csv lists each number as printed in the paper. Each value computed by run_analyses.py
is rounded to the same number of decimals and compared as text.

Example
-------
    python scripts/run_analyses.py
    python scripts/check_paper_values.py
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABEL = {"Grad-CAM": "Grad-CAM", "ShapleyCAM": "ShapleyCAM", "Grad-CAM++": "Grad-CAM++", "KPCA-CAM": "KPCA-CAM",
         "LayerCAM ($28\\times28$)": "LayerCAM (28 x 28)", "Grad-CAM, full consensus": "Grad-CAM, full consensus",
         "LayerCAM, full consensus": "LayerCAM, full consensus"}
CONS_LABEL = {"gradcam": "Grad-CAM", "layercam": "LayerCAM (28 x 28)"}


def formatted(value, reported):
    """The computed value written the way the paper writes the reported one."""
    if reported in ("n.c.", "--"):
        return reported if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value}"
    if reported.startswith("<"):
        return reported if value < float(reported[1:]) else f"{value:.3f}"
    pct = reported.endswith("%")
    digits = len(reported.rstrip("%").split(".")[1]) if "." in reported else 0
    v = value * 100 if pct else value
    text = f"{v:.{digits}f}"
    if re.fullmatch(r"-0\.?0*", text):
        text = text[1:]
    if re.fullmatch(r"-0\.?0*", reported.rstrip("%")):
        text = "-" + text if not text.startswith("-") else text
    return text + ("%" if pct else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=ROOT / "results" / "tables")
    args = ap.parse_args()
    T = {p.stem: pd.read_csv(p) for p in args.tables.glob("*.csv")}
    vbm = pd.read_csv(ROOT / "results" / "validity" / "validity_by_method.csv")
    rep = pd.read_csv(ROOT / "results" / "reported_in_paper.csv", dtype=str).fillna("")

    def one(r):
        if r.table == "Table 1":
            row = T["table1_test_rois"].set_index("category").loc[r.finding]
            return row[{"rois": "rois", "lesion_brighter": "lesion_brighter", "median_lesion_area": "median_lesion_area"}[r.quantity]]
        if r.table == "Table 2":
            row = T["table2_entropy_models"].set_index("method").loc[LABEL[r.method]]
            return row[r.quantity]
        if r.table == "Table 3":
            if r.quantity in ("randomisation_head", "randomisation_all", "input_invariance"):
                d = vbm[(vbm.method == r.method) & (vbm.backbone == r.backbone) & (vbm.finding == r.finding)]
                return d[{"randomisation_head": "head_random_r", "randomisation_all": "full_random_r",
                          "input_invariance": "input_invariance"}[r.quantity]].iloc[0]
            if r.quantity == "seed_stability":
                d = T["seed_stability_cbis"]
                col = "single_model_r"
            else:
                d = T["methods_summary_cbis"]
                col = {"deletion_gain": "del_gain", "deletion_gain_lo": "del_gain_lo", "deletion_gain_hi": "del_gain_hi",
                       "pointing": "pointing_hit", "pointing_chance": "pointing_chance"}[r.quantity]
            return d[(d.method == r.method) & (d.backbone == r.backbone) & (d.finding == r.finding)][col].iloc[0]
        if r.table == "Table 4":
            d = T["table4_consensus"]
            return d[(d.method == CONS_LABEL[r.method]) & (d.backbone == r.backbone) & (d.finding == r.finding)][r.quantity].iloc[0]
        if r.table == "Table S3":
            d = T["tableS3_inbreast"]
            col = {"deletion_gain": "del_gain", "deletion_gain_lo": "del_gain_lo", "deletion_gain_hi": "del_gain_hi",
                   "pointing": "pointing_hit", "pointing_chance": "pointing_chance", "seed_stability": "seed_stability"}[r.quantity]
            return d[(d.method == r.method) & (d.backbone == r.backbone) & (d.finding == r.finding)][col].iloc[0]
        if r.table == "Table S4":
            d = T["tableS4_invariance_sensitivity"]
            return d[(d.backbone == r.backbone) & (d.finding == r.finding)][r.quantity].iloc[0]
        raise KeyError(r.table)

    rows = []
    for r in rep.itertuples():
        value = one(r)
        try:
            value = float(value)
        except (TypeError, ValueError):
            pass
        got = formatted(value, r.reported)
        rows.append({**r._asdict(), "computed": got, "match": got == r.reported})
    out = pd.DataFrame(rows).drop(columns="Index")
    bad = out[~out.match]
    for t, d in out.groupby("table", sort=False):
        print(f"{t:<9} {d.match.sum():>4} of {len(d):>3} numbers match")
    if len(bad):
        print("\nDifferences:")
        print(bad[["table", "method", "backbone", "finding", "quantity", "reported", "computed"]].to_string(index=False))
    print(f"\n{out.match.sum()} of {len(out)} numbers printed in the paper match the recomputed tables.")
    sys.exit(1 if len(bad) else 0)


if __name__ == "__main__":
    main()
