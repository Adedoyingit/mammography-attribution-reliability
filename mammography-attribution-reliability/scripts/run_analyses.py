"""Compute every table of the paper and its supplement from the released per-map metrics (CPU, a few minutes).

Writes CSV files to --out, named after the table they reproduce:
    table1_test_rois.csv                 Table 1   test ROIs and lesion-mask alignment
    table2_entropy_models.csv            Table 2   finding effect on entropy, every method (mixed models)
    table3_methods.csv                   Table 3   five methods: validity, faithfulness, pointing, seed stability
    table4_consensus.csv                 Table 4   consensus attribution
    tableS1_consensus_intervals.csv      Table S1  consensus attribution with 95% intervals
    tableS2_localisation.csv             Table S2  Grad-CAM and LayerCAM localisation and faithfulness
    tableS3_inbreast.csv                 Table S3  INbreast
    tableS4_invariance_sensitivity.csv   Table S4  what the input-invariance test detects
    figS4_positional_baseline.csv        Fig. S4   pointing-game hit rate by distance of the map's peak from the centre
and supporting tables for numbers given in the text (test AUCs, HiResCAM = Grad-CAM, validity, correctness,
share of central peaks, how much of the flip-averaging gain is symmetry alone).

Example
-------
    python scripts/run_analyses.py --results results --out results/tables
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing the package

import argparse  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mammo_attribution import analysis as an  # noqa: E402

warnings.filterwarnings("ignore")  # statsmodels convergence messages; non-converged models are marked in the tables


def load_maps(path):
    z = np.load(path)
    return {k.replace("__", "/"): z[k].astype(np.float32) for k in z.files}


def ci(est, lo, hi, digits=3):
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/tables"))
    args = ap.parse_args()
    res, out = args.results, args.out
    out.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(res / "attributions" / "attribution_metrics.csv.gz")
    stability = pd.read_csv(res / "attributions" / "seed_stability_per_roi.csv.gz")
    invariance = pd.read_csv(res / "validity" / "input_invariance.csv")
    randomisation = pd.read_csv(res / "validity" / "randomisation.csv")
    by_method = pd.read_csv(res / "validity" / "validity_by_method.csv")
    alignment = pd.read_csv(res / "validity" / "mask_alignment.csv")
    maps = {"gradcam": load_maps(res / "attributions" / "gradcam_maps.npz"),
            "layercam": load_maps(res / "attributions" / "layercam_maps.npz")}

    valid = an.valid_backbones(invariance)
    print("Backbones passing the validity gate:", valid)
    A = an.per_roi(metrics)
    tables = {}

    # Step 1: validity gate (Grad-CAM, all four backbones), with faithfulness against the random map
    faith = an.summary_table(A, metrics, ["gradcam", "layercam"], "cbis", an.BACKBONES)
    gate = invariance.merge(randomisation, on=["finding", "backbone"])
    gate = gate.merge(faith[faith.method == "gradcam"].rename(columns={"finding": "finding"})
                      [["backbone", "finding", "del_gain", "del_gain_lo", "del_gain_hi"]], on=["backbone", "finding"])
    tables["validity_gradcam_all_backbones"] = gate
    tables["faithfulness_gradcam_layercam"] = faith

    # Table 1, and the specialists' test AUCs (Section 2.2)
    tables["table1_test_rois"] = an.mask_alignment_summary(alignment)
    tables["specialist_test_auc"] = an.specialist_test_auc(metrics)
    tables["hirescam_vs_gradcam"] = an.hirescam_vs_gradcam(metrics)

    # Table 2: finding effect on entropy for every method and the two full-consensus maps
    mm = an.entropy_models(A, an.METHODS + ["gradcam_fullcons", "layercam_fullcons"], valid)
    tables["entropy_models_long"] = mm
    tables["entropy_models_roi_intercept"] = an.entropy_models_roi_intercept(A, an.METHODS, valid)
    wide = []
    for m in an.METHODS + ["gradcam_fullcons", "layercam_fullcons"]:
        d = mm[mm.method == m].set_index("adjusted_for")
        adj = d.loc["lesion area + correctness"]
        wide.append({"method": an.LABEL[m],
                     "unadjusted": d.loc["none", "finding_effect_bits"], "p_unadjusted": d.loc["none", "p"],
                     "lesion_area": d.loc["lesion area", "finding_effect_bits"], "p_lesion_area": d.loc["lesion area", "p"],
                     "area_correctness": adj.finding_effect_bits, "p_area_correctness": adj.get("p", np.nan),
                     "interaction_chi2": adj.interaction_chi2,
                     "densenet121_only": d.loc["densenet121 only (lesion area + correctness)", "finding_effect_bits"],
                     "p_densenet121_only": d.loc["densenet121 only (lesion area + correctness)", "p"]})
    tables["table2_entropy_models"] = pd.DataFrame(wide)
    tables["correctness_summary"] = an.correctness_summary(A, valid)

    # Table 3: five methods
    summ = an.summary_table(A, metrics, an.METHODS + ["random"], "cbis", valid)
    stab = an.stability_table(stability, an.METHODS + ["gradcam_flip", "layercam_flip"], "cbis", valid)
    t3 = (summ[summ.method.isin(an.METHODS)]
          .merge(by_method.rename(columns={"finding": "finding"}), on=["method", "backbone", "finding"], how="left")
          .merge(stab[["method", "backbone", "finding", "single_model_r"]], on=["method", "backbone", "finding"], how="left"))
    t3["Method"] = t3.method.map(an.LABEL)
    t3["Randomisation (head / all)"] = [f"{h:.2f} / {f:.2f}" if np.isfinite(f) else f"{h:.2f} / --"
                                        for h, f in zip(t3.head_random_r, t3.full_random_r)]
    t3["Deletion gain"] = [ci(e, lo, hi) for e, lo, hi in zip(t3.del_gain, t3.del_gain_lo, t3.del_gain_hi)]
    t3["Pointing (chance)"] = [f"{p:.2f} ({c:.2f})" for p, c in zip(t3.pointing_hit, t3.pointing_chance)]
    tables["table3_methods"] = t3[["Method", "backbone", "finding", "Randomisation (head / all)", "input_invariance",
                                   "Deletion gain", "Pointing (chance)", "single_model_r"]].round(2)
    tables["methods_summary_cbis"] = summ
    tables["seed_stability_cbis"] = stab
    raw_maps = dict(np.load(res / "attributions" / "gradcam_maps.npz"))
    tables["consensus_symmetrisation"] = an.symmetrisation_check(
        {k.replace("__", "/"): v for k, v in raw_maps.items()}, stability, valid)

    # Table 4 and Table S1: consensus attribution
    cons = an.summary_table(A, metrics, an.CONSENSUS, "cbis", valid)
    tables["tableS1_consensus_intervals"] = cons.merge(
        stab[["method", "backbone", "finding", "single_model_r", "single_lo", "single_hi",
              "consensus_r", "consensus_lo", "consensus_hi"]], on=["method", "backbone", "finding"], how="left")
    rows = []
    for base in ("gradcam", "layercam"):
        for b in valid:
            for f in an.FINDING_TYPES:
                def st(method, col):
                    d = stab[(stab.method == method) & (stab.backbone == b) & (stab.finding == f)]
                    return d[col].iloc[0] if len(d) else np.nan

                def cs(method, col):
                    d = cons[(cons.method == method) & (cons.backbone == b) & (cons.finding == f)]
                    return d[col].iloc[0]
                rows.append({"method": an.LABEL[base], "backbone": b, "finding": f,
                             "stability_single": st(base, "single_model_r"),
                             "stability_flip": st(f"{base}_flip", "single_model_r"),
                             "stability_seed_consensus": st(base, "consensus_r"),
                             "stability_full_consensus": st(f"{base}_flip", "consensus_r"),
                             "spearman_brown_3": st(base, "spearman_brown_3"),
                             "deletion_gain_single": cs(base, "del_gain"),
                             "deletion_gain_full_consensus": cs(f"{base}_fullcons", "del_gain"),
                             "pointing_single": cs(base, "pointing_hit"),
                             "pointing_full_consensus": cs(f"{base}_fullcons", "pointing_hit")})
    tables["table4_consensus"] = pd.DataFrame(rows)

    # Table S2: Grad-CAM and LayerCAM localisation
    tables["tableS2_localisation"] = faith[faith.backbone.isin(valid)][
        ["method", "backbone", "finding", "pointing_hit", "pointing_hit_lo", "pointing_hit_hi", "pointing_chance",
         "lift", "del_gain", "del_gain_lo", "del_gain_hi"]]

    # Table S3: INbreast
    inb = an.summary_table(A, metrics, an.METHODS + ["gradcam_fullcons", "layercam_fullcons"], "inbreast", valid)
    inb_stab = an.stability_table(stability, an.METHODS + ["gradcam_flip", "layercam_flip"], "inbreast", valid)
    s = inb_stab.copy()
    s["method"] = s.method.replace({"gradcam_flip": "gradcam_fullcons", "layercam_flip": "layercam_fullcons"})
    s["seed_stability"] = np.where(s.method.str.endswith("_fullcons"), s.consensus_r, s.single_model_r)
    tables["tableS3_inbreast"] = inb.merge(s[["method", "backbone", "finding", "seed_stability"]],
                                           on=["method", "backbone", "finding"], how="left")

    # Table S4 and Fig. S4
    tables["tableS4_invariance_sensitivity"] = an.invariance_sensitivity(metrics, maps["gradcam"], valid)
    pos, central = an.positional_baseline(metrics, maps, valid)
    tables["figS4_positional_baseline"] = pos
    tables["share_central_peaks"] = central

    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    print(f"Wrote {len(tables)} tables to {out}")


if __name__ == "__main__":
    main()
