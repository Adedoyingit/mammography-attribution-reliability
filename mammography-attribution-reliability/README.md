# A validation framework for attribution-based comparisons of CNNs, applied to mammography

Code, attribution maps, per-lesion metrics and results for:

> A. E. Oyekanmi, Y. Sun and Z. Wang. *A validation framework for attribution-based comparisons of CNNs, with application to mammography.* Submitted to Computerized Medical Imaging and Graphics (2026).

Finding-type specialist CNNs (four backbones, masses or calcifications, three training seeds) are explained on 497 CBIS-DDSM test regions of interest and, without retraining, on 130 INbreast lesions, with Grad-CAM, HiResCAM, Grad-CAM++, ShapleyCAM, KPCA-CAM and LayerCAM. The framework checks the maps for validity (cascading randomisation, input invariance, faithfulness against a random map), measures localisation relative to chance and to a positional baseline, compares finding types with mixed models adjusted for lesion size and prediction correctness, measures agreement between independently trained models, and builds consensus maps over models and test-time flips.

## Check the reported results (CPU, about 5 minutes, no images or GPU needed)

```bash
git clone https://github.com/Adedoyingit/mammography-attribution-reliability.git
cd mammography-attribution-reliability
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e .
python scripts/verify_reproduction.py  # recomputes every table from the released per-map metrics and compares
python scripts/make_figures.py         # Figures 2, 4-6 and S1-S4 into results/figures (Figure 3 needs the images)
python scripts/check_paper_values.py   # compares the 729 numbers printed in Tables 1-4, S3 and S4 with those tables
python -m pip install -e ".[test]" && python -m pytest -q tests   # optional; includes a check against pytorch-grad-cam 1.5.7
```

`verify_reproduction.py` shows that the analysis code turns the released per-map metrics into the released tables; `check_paper_values.py` shows that the tables hold the numbers printed in the paper (all 729 match). Neither needs a GPU.

Every number in the paper's tables comes from a file in `results/tables`:

| Paper | File in `results/tables` |
|---|---|
| Table 1 | `table1_test_rois.csv` |
| Table 2 | `table2_entropy_models.csv` (all models: `entropy_models_long.csv`) |
| Table 3 | `table3_methods.csv` (with intervals: `methods_summary_cbis.csv`, `seed_stability_cbis.csv`) |
| Table 4 | `table4_consensus.csv` |
| Table S1 | `tableS1_consensus_intervals.csv` |
| Table S2 | `tableS2_localisation.csv` |
| Table S3 | `tableS3_inbreast.csv` |
| Table S4 | `tableS4_invariance_sensitivity.csv` |
| Fig. 2, Section 3.1 | `validity_gradcam_all_backbones.csv` |
| Fig. S1 | `faithfulness_gradcam_layercam.csv` |
| Fig. S4, Section 3.3 | `figS4_positional_baseline.csv`, `share_central_peaks.csv` |
| Section 3.2 (correctness) | `correctness_summary.csv` |
| Section 2.2 (specialists' test AUC) | `specialist_test_auc.csv` |
| Section 2.3 (HiResCAM = Grad-CAM) | `hirescam_vs_gradcam.csv` |
| Section 3.4 (flip averaging vs symmetry alone) | `consensus_symmetrisation.csv` |
| Section 2.2 / 3.2 (sensitivity: ROI random intercept) | `entropy_models_roi_intercept.csv` |

Method names in the files: `gradcam`, `shapleycam`, `gradcampp` (Grad-CAM++), `kpcacam`, `layercam`; `_flip` = flip-averaged, `_seedcons` = consensus of the three seed models, `_fullcons` = three models × four flips. HiResCAM (`hirescam`) equals Grad-CAM for these backbones and is not reported separately.

## Full pipeline (GPU)

The released results were produced with these steps. Steps 1-4 need the images and a GPU.

```bash
pip install -e ".[gpu]"
# 1. Data: lesion crops and masks
python scripts/extract_cbis.py --dicom-root /path/to/CBIS-DDSM --index results/data/cbis_roi_index.csv --out data/cbis
python scripts/extract_inbreast.py --root /path/to/INbreast --out data/inbreast
# 2. The 24 finding-type specialists
python scripts/train_specialists.py --data data/cbis --out runs/specialists
# 3. Validity gate
python scripts/check_validity.py --data data/cbis --models runs/specialists/models --out results/validity
# 4. Maps, consensus maps and their metrics (add --limit 5 for a quick check that everything runs)
python scripts/compute_attributions.py --data data/cbis --inbreast data/inbreast \
    --models runs/specialists/models --validity results/validity --out results/attributions
# 5. Tables and figures (CPU)
python scripts/run_analyses.py
python scripts/make_figures.py --images data/cbis/cbis_rois
```

`results/data/cbis_roi_index.csv` lists every CBIS-DDSM lesion used, with its split and an MD5 of its 224-pixel crop, so that extracted crops can be checked against the ones used here.

### Software and hardware

| Step | Python | PyTorch | timm | Other | GPU |
|---|---|---|---|---|---|
| Training (step 2) | 3.13.15 | 2.11.0+cu128 | 1.0.29 | albumentations 2.0.8, OpenCV 4.14.0, NumPy 2.1.3, pandas 2.3.3 | Tesla T4 |
| Validity and attribution (steps 3-4) | 3.13.16 | 2.11.0+cu130 | 1.0.30 | as above | Tesla T4 |

The checkpoints trained under timm 1.0.29 load with `strict=True` under timm 1.0.30, the version used for the attribution maps.

### What a rerun will and will not reproduce

- **Steps 5 (tables, figures)** reproduce the released files exactly from the released metrics.
- **Steps 3-4** on the released checkpoints reproduce the maps up to GPU floating-point non-determinism. A rerun of both scripts on a Kaggle Tesla T4 (the validity gate in full; the maps for the first five ROIs of each finding type, 2,430 maps) gave the same valid/invalid decision for every backbone, and per-map metrics within 1e-5 of the released ones (`results/gpu_rerun_check.csv`; the other six are all-zero maps, whose metrics are undefined).
- **Step 2 (retraining)** gives different checkpoints, and so slightly different numbers, because cuDNN training is not bit-exact. The CLAHE clip limit of the validation images used for early stopping was drawn at random in [1, 4] on every call when the released models were trained (`TrainConfig.validation_clip = None`, the default, keeps this). Test predictions and all attribution use a fixed clip limit of 4.0; `results/training/specialists.csv` records the training runs.
- Steps 2-4 were run as notebooks on Kaggle and reorganised into these scripts for release; the per-map metrics in `results/` come from those runs.
- Figure 3 shows two test lesions per finding type, drawn with a fixed random state (7). It needs the images, so it is not redrawn by the CPU check; the released copy was redrawn on Kaggle and matches the paper.

## Repository layout

```
src/mammo_attribution/     Python package
    config.py                training recipe, backbones, finding types, seeds
    data.py                  splits, CLAHE and augmentation, datasets, sampler
    models.py                single-backbone classifier
    training.py, inference.py
    extraction.py            CBIS-DDSM lesion crops and masks
    inbreast.py              INbreast lesion crops and masks
    masks.py                 CBIS-DDSM masks placed on each crop, and the alignment check
    attribution.py           the six attribution methods, flip averaging, deletion/insertion faithfulness
    metrics.py               spatial entropy and localisation
    validity.py              randomisation, input invariance, and what input invariance detects
    analysis.py              per-lesion summaries, mixed models, bootstrap intervals, stability, positional baseline
scripts/                   the pipeline steps above, plus verify_reproduction.py and check_paper_values.py
results/
    data/                    lesion index files
    training/                record of the 24 training runs
    reported_in_paper.csv    the numbers printed in the paper, for check_paper_values.py
    validity/                mask alignment, randomisation, input invariance, validity of every method
    attributions/            per-map metrics, Grad-CAM and LayerCAM maps, per-ROI seed stability
    tables/                  every table (run_analyses.py)
    figures/                 figures (make_figures.py)
tests/
```

## Notes on the method

- **Maps** are computed for the ground-truth class: final feature map (7 × 7) for Grad-CAM, HiResCAM, Grad-CAM++, ShapleyCAM and KPCA-CAM; stride-8 stage (28 × 28) for LayerCAM. `tests/test_reference_implementation.py` checks them against pytorch-grad-cam 1.5.7.
- **Faithfulness** is the deletion and insertion gain over a random 7 × 7 map evaluated by the same model on the same image; pixels are replaced by a Gaussian-blurred copy (51 × 51) in eleven steps.
- **Consensus maps** average normalised maps over the three seed models and the identity, horizontal, vertical and both flips; they are evaluated on each member model and the results averaged.
- **Input invariance** flags a model-method pair whose maps barely change between images (mean pairwise Spearman correlation above 0.5, fixed in advance).
- **Lesion masks**: CBIS-DDSM masks are placed centred in each crop, because the crop offset is not recorded (`masks.py`); INbreast masks are the radiologists' outlines.
- **Intervals** are 95% patient-bootstrap intervals (1,000 replicates, seed 2026).
- **Checkpoint format**: attribute names in `models.py` define the state-dict keys and must not be changed.

## Data

No images are included in this repository.

- **CBIS-DDSM** is available from The Cancer Imaging Archive: https://www.cancerimagingarchive.net/collection/cbis-ddsm/. `results/data/cbis_roi_index.csv` lists the 2,667 lesions used, with an MD5 hash of each crop.
- **INbreast** is available from its authors on request (Moreira et al., 2012). For this study we used the copy distributed on Kaggle: https://www.kaggle.com/datasets/ramanathansp20/inbreast-dataset. `results/data/inbreast_rois.csv` lists the 130 lesions used.

## Licence

MIT (see `LICENSE`).
