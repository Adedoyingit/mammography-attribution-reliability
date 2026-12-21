"""A validation framework for attribution-based comparisons of CNNs, applied to mammography.

Modules
-------
config        training recipe, backbones, finding types, seeds
data          split loading, CLAHE and augmentation, datasets, sampler
models        single-backbone classifier
training      training loop and multi-run execution
inference     prediction export
extraction    lesion crops and masks from CBIS-DDSM
inbreast      lesion crops and masks from INbreast (external evaluation)
masks         CBIS-DDSM lesion masks aligned to each crop, and their check
attribution   Grad-CAM, HiResCAM, Grad-CAM++, ShapleyCAM, KPCA-CAM, LayerCAM, flips, deletion/insertion
metrics       entropy and localisation of a map
validity      cascading randomisation, input invariance and what it detects
analysis      per-lesion summaries, mixed models, bootstrap intervals, seed stability, positional baseline
"""
__version__ = "2.0.0"
