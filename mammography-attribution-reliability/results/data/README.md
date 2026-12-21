# Lesion index files

- `inbreast_rois.csv`: the 130 INbreast lesions used for external evaluation (written by `scripts/extract_inbreast.py`).
- `cbis_roi_index.csv`: the lesion keys, labels, split and crop hash of the 2,667 CBIS-DDSM regions of interest, written by `scripts/export_roi_index.py`. `scripts/extract_cbis.py` uses it to extract exactly these lesions from the TCIA download.
