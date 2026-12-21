"""Attribution maps, consensus maps and their metrics for every test ROI (GPU).

Each ROI is explained by the three specialists (seeds) of its own finding type, for each backbone, with respect
to the ground-truth class. For every model this gives:
    Grad-CAM, HiResCAM, Grad-CAM++, ShapleyCAM, KPCA-CAM (7 x 7) and LayerCAM (28 x 28);
    flip-averaged Grad-CAM and LayerCAM (identity + three flips);
    a random 7 x 7 map (faithfulness baseline).
For every ROI and backbone it also gives the consensus maps of the three seed models (seed consensus) and of
the three seed models x four flips (full consensus); these are evaluated on each member model.
Backbones that failed the validity gate get Grad-CAM, LayerCAM and the random map only.

Outputs (in --out):
    attribution_metrics.csv.gz   one row per dataset x ROI x backbone x seed x map
    gradcam_maps.npz, layercam_maps.npz   normalised CBIS-DDSM maps, keyed '<roi path, / as __>|<backbone>|<seed>'
    seed_stability_per_roi.csv.gz         agreement between the three seed models, per ROI, backbone and map

Example
-------
    python scripts/compute_attributions.py --data data/cbis --inbreast data/inbreast \
        --models runs/specialists/models --validity results/validity --out results/attributions
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing the package

import argparse  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mammo_attribution.analysis import stability_per_roi, valid_backbones  # noqa: E402
from mammo_attribution.attribution import all_maps, deletion_insertion, flip_averaged, gradient_maps  # noqa: E402
from mammo_attribution.config import BACKBONES, FINDING_TYPES, SEEDS, specialist_tag  # noqa: E402
from mammo_attribution.data import eval_transform, load_splits  # noqa: E402
from mammo_attribution.inbreast import load_mask  # noqa: E402
from mammo_attribution.masks import aligned_mask  # noqa: E402
from mammo_attribution.metrics import localisation, normalise, spatial_entropy  # noqa: E402
from mammo_attribution.models import load_specialist  # noqa: E402
from mammo_attribution.reproducibility import DEVICE, free_memory  # noqa: E402

TFM = eval_transform(224, clip=4.0)


def tensor(path):
    img = cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB)
    return TFM(image=img)["image"].unsqueeze(0)


def relative(path):
    p = str(path)
    for folder in ("cbis_rois/", "inbreast_rois/"):
        if folder in p:
            return folder + p.split(folder)[-1]
    return p


def random_maps(cbis, inbreast, valid):
    """One random 7 x 7 map per finding, backbone, seed and ROI, drawn in a fixed order."""
    out, rng = {}, np.random.default_rng(2026)
    for f in FINDING_TYPES:
        for b in BACKBONES:
            for s in SEEDS:
                for r in cbis[cbis.category == f].itertuples():
                    out[(f, b, s, relative(r.roi_path))] = rng.random((7, 7))
    if inbreast is not None:
        rng = np.random.default_rng(2027)
        for f in FINDING_TYPES:
            for b in valid:
                for s in SEEDS:
                    for r in inbreast[inbreast.category == f].itertuples():
                        out[(f, b, s, r.roi_path)] = rng.random((7, 7))
    return out


def run(dataset, df, image_root, masks, finding, backbone, full, models_dir, rand, rows, saved, stab_maps, limit=None):
    """All maps and metrics for one dataset x finding x backbone, using the three seed models together."""
    models = {s: load_specialist(models_dir / f"{specialist_tag(finding, backbone, s)}_best.pth", backbone, DEVICE)
              for s in SEEDS}
    sub = df[df.category == finding].head(limit)
    for r in sub.itertuples():
        rp = relative(r.roi_path)
        path = r.roi_path if Path(str(r.roi_path)).exists() else Path(image_root) / rp
        x, target, mask = tensor(path), int(r.label_idx), masks.get(rp)
        base = {"dataset": dataset, "roi_path": rp, "patient_id": r.patient_id, "category": finding,
                "label_idx": target, "backbone": backbone}
        per_seed, probs = {}, {}
        for s, model in models.items():
            if full:
                maps, prob = all_maps(model, backbone, x, target, DEVICE)
                flips = flip_averaged(model, backbone, x, target, DEVICE, first=maps)
                maps["gradcam_flip"], maps["layercam_flip"] = flips["gradcam"], flips["layercam"]
            else:
                maps, prob = gradient_maps(model, backbone, x, target, DEVICE)
                maps = {"gradcam": maps["gradcam"], "layercam": maps["layercam"]}
            maps["random"] = rand[(finding, backbone, s, rp)]
            probs[s] = prob
            per_seed[s] = {k: normalise(v) for k, v in maps.items()}
        consensus = {}
        if full:
            for m in ("gradcam", "layercam"):
                consensus[f"{m}_seedcons"] = np.mean([per_seed[s][m] for s in SEEDS], axis=0)
                consensus[f"{m}_fullcons"] = np.mean([per_seed[s][f"{m}_flip"] for s in SEEDS], axis=0)
        for s, model in models.items():
            evaluated = {**per_seed[s], **consensus}
            faith = deletion_insertion(model, x, evaluated, target, DEVICE)
            for name, cam in evaluated.items():
                rec = {**base, "seed": s, "method": name, "prob_true": probs[s], "correct": probs[s] > 0.5,
                       "zero_map": bool(cam.max() <= 0), "resolution": cam.shape[0]}
                if not rec["zero_map"]:
                    rec["entropy"] = spatial_entropy(cam)
                    if mask is not None:
                        rec.update(localisation(cam, mask))
                    rec.update(faith.get(name, {}))
                rows.append(rec)
            for name, cam in per_seed[s].items():
                if name != "random":
                    stab_maps.setdefault((rp, backbone, name), {})[s] = cam
                if dataset == "cbis" and name in ("gradcam", "layercam"):
                    saved[name][f"{rp.replace('/', '__')}|{backbone}|{s}"] = cam.astype(
                        np.float32 if name == "gradcam" else np.float16)
    del models
    free_memory()
    print(f"{dataset:<9} {finding:<14} {backbone:<16} {len(sub)} ROIs")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="extracted CBIS-DDSM dataset (extract_cbis.py)")
    ap.add_argument("--inbreast", type=Path, default=None, help="extracted INbreast crops (extract_inbreast.py)")
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--validity", type=Path, default=Path("results/validity"))
    ap.add_argument("--out", type=Path, default=Path("results/attributions"))
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N ROIs per finding type and dataset (a quick check that the pipeline runs)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    valid = valid_backbones(pd.read_csv(args.validity / "input_invariance.csv"))
    _, _, test = load_splits(args.data)
    cbis_masks = {relative(r.roi_path): aligned_mask(r, args.data) for r in test.itertuples()}
    inb, inb_masks = None, {}
    if args.inbreast is not None:
        inb = pd.read_csv(args.inbreast / "inbreast_rois.csv")
        inb_masks = {r.roi_path: load_mask(args.inbreast, r.roi_path) for r in inb.itertuples()}
    rand = random_maps(test, inb, valid)

    rows, saved, stab_maps = [], {"gradcam": {}, "layercam": {}}, {}
    for f in FINDING_TYPES:
        for b in BACKBONES:
            run("cbis", test, args.data, cbis_masks, f, b, b in valid, args.models, rand, rows, saved, stab_maps,
                args.limit)
    if inb is not None:
        for f in FINDING_TYPES:
            for b in valid:
                run("inbreast", inb, args.inbreast, inb_masks, f, b, True, args.models, rand, rows, saved, stab_maps,
                    args.limit)

    pd.DataFrame(rows).to_csv(args.out / "attribution_metrics.csv.gz", index=False, compression="gzip")
    for m, d in saved.items():
        np.savez_compressed(args.out / f"{m}_maps.npz", **d)
    meta = pd.DataFrame(rows).drop_duplicates("roi_path").set_index("roi_path")[["patient_id", "category", "dataset"]]
    stab = stability_per_roi({k: v for k, v in stab_maps.items() if k[1] in valid}).join(meta, on="roi_path")
    stab.to_csv(args.out / "seed_stability_per_roi.csv.gz", index=False, compression="gzip")


if __name__ == "__main__":
    main()
