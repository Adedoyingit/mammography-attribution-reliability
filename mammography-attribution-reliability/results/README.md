# Results

| File | Contents | Produced by |
|---|---|---|
| `data/cbis_roi_index.csv` | All 2,667 CBIS-DDSM lesions used: lesion key, finding type, label, CBIS-DDSM and study split, MD5 of the 224-pixel crop | `scripts/export_roi_index.py` |
| `data/inbreast_rois.csv` | INbreast lesions: case, patient, finding type, BI-RADS, label, crop path, lesion area | `scripts/extract_inbreast.py` |
| `validity/mask_alignment.csv` | Per CBIS-DDSM test ROI: lesion area and mean intensity inside vs outside the placed mask | `scripts/check_validity.py` |
| `validity/randomisation.csv` | Grad-CAM, four backbones: correlation with the trained-model map after re-initialising the head and all weights | `scripts/check_validity.py` |
| `validity/input_invariance.csv` | Grad-CAM, four backbones: mean pairwise correlation between maps of different images; `invalid` above 0.5 | `scripts/check_validity.py` |
| `validity/validity_by_method.csv` | Every method, valid backbones: randomisation and input invariance | `scripts/check_validity.py` |
| `attributions/attribution_metrics.csv.gz` | One row per dataset × ROI × backbone × seed × map: true-class probability, correctness, entropy, localisation, deletion and insertion areas | `scripts/compute_attributions.py` |
| `attributions/gradcam_maps.npz`, `layercam_maps.npz` | Normalised CBIS-DDSM maps, keyed `<roi path with / as __>\|<backbone>\|<seed>` | `scripts/compute_attributions.py` |
| `attributions/seed_stability_per_roi.csv.gz` | Agreement between the three seed models per ROI, backbone and map (`pairwise_r`; `loso_r` = consensus of two seeds against the third) | `scripts/compute_attributions.py` |
| `training/specialists.csv` | The 24 CNN specialists: training and validation ROIs, best validation AUC and epoch, epochs run, minutes on a Tesla T4, fingerprint of the ImageNet weights | training run record |
| `gpu_rerun_check.csv` | Largest difference between a GPU rerun of `compute_attributions.py` (first five ROIs per finding type) and the released per-map metrics | rerun on Kaggle |
| `reported_in_paper.csv` | Every number printed in Tables 1-4, S3 and S4, as typeset, with the file and cell it comes from | transcribed from the manuscript |
| `tables/` | Every table of the paper and its supplement (see the main README) | `scripts/run_analyses.py` |
| `figures/` | Figures 2-6 and S1-S4 (Figure 3 drawn with `--images`; Figure 1 is a diagram) | `scripts/make_figures.py` |
