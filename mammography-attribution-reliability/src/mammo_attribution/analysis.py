"""Analyses reported in the paper, computed from the released per-map metrics (CPU only)."""
import itertools

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2

from .config import BACKBONES, FINDING_TYPES
from .validity import fixed_pattern_sensitivity

LABEL = {"gradcam": "Grad-CAM", "hirescam": "HiResCAM", "gradcampp": "Grad-CAM++", "shapleycam": "ShapleyCAM",
         "kpcacam": "KPCA-CAM", "layercam": "LayerCAM (28 x 28)", "random": "Random map",
         "gradcam_flip": "Grad-CAM, flip-averaged", "layercam_flip": "LayerCAM, flip-averaged",
         "gradcam_seedcons": "Grad-CAM, seed consensus", "layercam_seedcons": "LayerCAM, seed consensus",
         "gradcam_fullcons": "Grad-CAM, full consensus", "layercam_fullcons": "LayerCAM, full consensus"}
# HiResCAM is identical to Grad-CAM for these backbones and is not reported separately.
METHODS = ["gradcam", "shapleycam", "gradcampp", "kpcacam", "layercam"]
CONSENSUS = ["gradcam", "gradcam_flip", "gradcam_seedcons", "gradcam_fullcons",
             "layercam", "layercam_flip", "layercam_seedcons", "layercam_fullcons"]
KEYS = ["dataset", "roi_path", "patient_id", "category", "backbone"]
METRICS = ["entropy", "area_frac", "lift", "pointing_hit", "pointing_chance", "deletion_auc", "insertion_auc",
           "del_gain", "ins_gain", "correct"]


# ---------------------------------------------------------------- per-lesion values

def add_gains(metrics):
    """Faithfulness gain of every map over the random map of the same model (seed) and ROI:
    del_gain = deletion AUC(random) - deletion AUC(map), ins_gain = insertion AUC(map) - insertion AUC(random).
    Positive = more faithful than chance."""
    keys = KEYS + ["seed"]
    rand = (metrics[metrics.method == "random"].set_index(keys)[["deletion_auc", "insertion_auc"]]
            .add_suffix("_rand"))
    m = metrics.join(rand, on=keys)
    m["del_gain"] = m.deletion_auc_rand - m.deletion_auc
    m["ins_gain"] = m.insertion_auc - m.insertion_auc_rand
    return m


def per_roi(metrics):
    """Average the three seeds for each ROI, backbone and method (all-zero maps excluded)."""
    m = add_gains(metrics)
    A = m[~m.zero_map].groupby(KEYS + ["method"])[METRICS].mean().reset_index()
    A["correct"] = A.correct.astype(float)
    return A


def valid_backbones(input_invariance):
    """Backbones whose Grad-CAM maps pass the input-invariance check for both finding types."""
    bad = set(input_invariance.loc[input_invariance.invalid, "backbone"])
    return [b for b in BACKBONES if b not in bad]


def patient_interval(df, col, n_boot=1000, seed=2026):
    """Mean over ROIs with a 95% interval from resampling patients."""
    df = df.dropna(subset=[col])
    if df.empty:
        return np.nan, np.nan, np.nan
    patients = df.patient_id.unique()
    values = {p: d[col].values for p, d in df.groupby("patient_id")}
    rng = np.random.default_rng(seed)
    boots = [np.mean(np.concatenate([values[p] for p in rng.choice(patients, len(patients))])) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return df[col].mean(), lo, hi


def stability_per_roi(maps, seeds=(42, 123, 456)):
    """Agreement between the maps of independently trained models, per ROI, backbone and method.
    `maps` = {(roi_path, backbone, method): {seed: 2-D map}}. pairwise_r is the mean pairwise Spearman correlation
    between seeds; for Grad-CAM, LayerCAM and their flip-averaged maps, loso_r is the correlation between the
    consensus (mean) of two seeds and the map of the held-out seed, averaged over the three hold-outs."""
    from .validity import rank_r
    rows = []
    for (roi, b, m), d in maps.items():
        if len(d) < len(seeds):
            continue
        d = {s: np.asarray(v, float) for s, v in d.items()}

        def r(a, c):
            return np.nan if a.std() == 0 or c.std() == 0 else rank_r(a, c)
        rec = {"roi_path": roi, "backbone": b, "method": m,
               "pairwise_r": np.nanmean([r(d[i], d[j]) for i, j in itertools.combinations(seeds, 2)])}
        if m in ("gradcam", "layercam", "gradcam_flip", "layercam_flip"):
            rec["loso_r"] = np.nanmean([r(np.mean([d[o] for o in seeds if o != k], axis=0), d[k]) for k in seeds])
        rows.append(rec)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- summaries

def summary_table(A, metrics, methods, dataset, backbones):
    """Deletion and insertion gain, pointing-game hit rate and lift with patient-bootstrap intervals."""
    rows = []
    for m in methods:
        for b in backbones:
            for f in FINDING_TYPES:
                d = A[(A.dataset == dataset) & (A.method == m) & (A.backbone == b) & (A.category == f)]
                if d.empty:
                    continue
                rec = {"method": m, "backbone": b, "finding": f, "rois": len(d)}
                for col in ("del_gain", "ins_gain", "pointing_hit", "lift"):
                    est, lo, hi = patient_interval(d, col)
                    rec.update({col: est, f"{col}_lo": lo, f"{col}_hi": hi})
                rec["pointing_chance"] = d.pointing_chance.mean()
                raw = metrics[(metrics.dataset == dataset) & (metrics.method == m) & (metrics.backbone == b)
                              & (metrics.category == f)]
                rec["zero_map_share"] = raw.zero_map.mean()
                rows.append(rec)
    return pd.DataFrame(rows)


def symmetrise(cam):
    """Average of a map and its horizontal, vertical and double flips: the symmetry that flip averaging imposes."""
    return (cam + cam[:, ::-1] + cam[::-1, :] + cam[::-1, ::-1]) / 4


def symmetrisation_check(maps, stability, backbones, seeds=(42, 123, 456)):
    """How much of the gain in seed agreement from flip averaging comes from the symmetry it imposes alone.
    For each test ROI, the single Grad-CAM maps of the three seeds are symmetrised after they are computed (no
    flipped inputs) and their mean pairwise Spearman correlation is compared with that of the single maps and of
    the true flip-averaged maps (input flipped, map computed and flipped back, four flips averaged).
    `maps` = {"roi_path|backbone|seed": 2-D map}."""
    from .validity import rank_r
    info = (stability[(stability.dataset == "cbis") & (stability.method == "gradcam")]
            .drop_duplicates(["roi_path", "backbone"]).set_index(["roi_path", "backbone"]).category)
    grouped = {}
    for key, cam in maps.items():
        roi, b, seed = key.split("|")
        if b in backbones:
            grouped.setdefault((roi, b), {})[int(seed)] = np.asarray(cam, float)

    def agree(d):
        rs = [rank_r(d[i], d[j]) for i, j in itertools.combinations(seeds, 2) if d[i].std() > 0 and d[j].std() > 0]
        return np.mean(rs) if rs else np.nan
    rows = []
    for (roi, b), d in grouped.items():
        if len(d) < len(seeds) or (roi, b) not in info.index:
            continue
        rows.append({"backbone": b, "finding": info[(roi, b)], "single_r": agree(d),
                     "map_symmetrised_r": agree({s: symmetrise(v) for s, v in d.items()})})
    out = pd.DataFrame(rows).groupby(["backbone", "finding"])[["single_r", "map_symmetrised_r"]].mean()
    flip = (stability[(stability.dataset == "cbis") & (stability.method == "gradcam_flip")
                      & stability.backbone.isin(backbones)]
            .groupby(["backbone", "category"]).pairwise_r.mean().rename("flip_averaged_r"))
    flip.index = flip.index.set_names(["backbone", "finding"])
    out = out.join(flip).reset_index()
    out["share_of_gain_from_symmetry"] = ((out.map_symmetrised_r - out.single_r)
                                          / (out.flip_averaged_r - out.single_r))
    return out


def stability_table(stability, methods, dataset, backbones):
    """Agreement between independently trained models (mean over ROIs, patient-bootstrap intervals).
    single_model_r: mean pairwise Spearman correlation between the maps of the three seeds.
    consensus_r: consensus of two seeds against the held-out seed (leave-one-model-out).
    spearman_brown_3: projected agreement between two consensus maps of three models each."""
    rows = []
    for m in methods:
        for b in backbones:
            for f in FINDING_TYPES:
                d = stability[(stability.dataset == dataset) & (stability.method == m) & (stability.backbone == b)
                              & (stability.category == f)]
                if d.empty:
                    continue
                est, lo, hi = patient_interval(d, "pairwise_r")
                rec = {"method": m, "backbone": b, "finding": f, "rois": len(d),
                       "single_model_r": est, "single_lo": lo, "single_hi": hi,
                       "spearman_brown_3": 3 * est / (1 + 2 * est) if est > -0.5 else np.nan}
                if d.loso_r.notna().any():
                    est2, lo2, hi2 = patient_interval(d, "loso_r")
                    rec.update({"consensus_r": est2, "consensus_lo": lo2, "consensus_hi": hi2})
                rows.append(rec)
    return pd.DataFrame(rows)


def _lrt(D, full, reduced, roi_intercept=False):
    kw = {"vc_formula": {"roi": "0 + C(roi_path)"}} if roi_intercept else {}
    f1 = smf.mixedlm(full, D, groups=D.patient_id, **kw).fit(reml=False)
    f0 = smf.mixedlm(reduced, D, groups=D.patient_id, **kw).fit(reml=False)
    stat = 2 * (f1.llf - f0.llf)
    if stat < 0:      # the larger model fitted worse than the nested one: the optimiser did not converge
        return f1, np.nan, np.nan
    return f1, stat, chi2.sf(stat, len(f1.fe_params) - len(f0.fe_params))


def entropy_models(A, methods, valid, dataset="cbis"):
    """Finding-type effect (calcification minus mass, bits) on map entropy and the backbone x finding
    interaction, from mixed models with a patient random intercept: without covariates, with lesion area,
    and with lesion area and prediction correctness; then each backbone alone (area + correctness)."""
    rows = []
    for m in methods:
        D = A[(A.dataset == dataset) & (A.method == m) & A.backbone.isin(valid)].dropna(subset=["entropy", "area_frac"]).copy()
        D["calc"] = (D.category == "Calcification").astype(int)
        for name, cov in [("none", ""), ("lesion area", " + area_frac"),
                          ("lesion area + correctness", " + area_frac + correct")]:
            rec = {"method": m, "adjusted_for": name}
            try:
                f1, _, p1 = _lrt(D, f"entropy ~ C(backbone) + calc{cov}", f"entropy ~ C(backbone){cov}")
                rec.update({"finding_effect_bits": f1.params["calc"], "p": p1})
                if np.isnan(p1):
                    rec["note"] = "likelihood-ratio test did not converge"
            except Exception as e:            # noqa: BLE001  (a model that does not converge is reported as such)
                rec["note"] = f"did not converge: {str(e)[:60]}"
            try:
                _, s2, p2 = _lrt(D, f"entropy ~ C(backbone) * calc{cov}", f"entropy ~ C(backbone) + calc{cov}")
                rec.update({"interaction_chi2": s2, "p_interaction": p2})
            except Exception as e:            # noqa: BLE001
                rec["note"] = f"did not converge: {str(e)[:60]}"
            rows.append(rec)
        for b in valid:
            d = D[D.backbone == b]
            f = smf.mixedlm("entropy ~ calc + area_frac + correct", d, groups=d.patient_id).fit(reml=False)
            rows.append({"method": m, "adjusted_for": f"{b} only (lesion area + correctness)",
                         "finding_effect_bits": f.params["calc"], "p": f.pvalues["calc"]})
    return pd.DataFrame(rows)


def entropy_models_roi_intercept(A, methods, valid, dataset="cbis"):
    """Sensitivity analysis: the finding effect of entropy_models with an additional random intercept for each ROI
    within its patient, since every ROI enters once per backbone."""
    rows = []
    for m in methods:
        D = A[(A.dataset == dataset) & (A.method == m) & A.backbone.isin(valid)].dropna(subset=["entropy", "area_frac"]).copy()
        D["calc"] = (D.category == "Calcification").astype(int)
        for name, cov in [("none", ""), ("lesion area", " + area_frac"),
                          ("lesion area + correctness", " + area_frac + correct")]:
            f1, _, p = _lrt(D, f"entropy ~ C(backbone) + calc{cov}", f"entropy ~ C(backbone){cov}", roi_intercept=True)
            rows.append({"method": m, "adjusted_for": name, "finding_effect_bits": f1.params["calc"], "p": p})
    return pd.DataFrame(rows)


def correctness_summary(A, valid, methods=("gradcam", "layercam")):
    """Mean entropy of correctly and incorrectly classified ROIs (majority of seeds), and misclassification rates."""
    d = A[(A.dataset == "cbis") & A.method.isin(methods) & A.backbone.isin(valid)].assign(
        correct_majority=lambda x: x.correct >= 0.5)
    by_finding = d.groupby(["method", "backbone", "category", "correct_majority"]).entropy.agg(["mean", "count"])
    both = d.assign(category="Both").groupby(["method", "backbone", "category", "correct_majority"]).entropy.agg(["mean", "count"])
    out = pd.concat([by_finding, both]).reset_index()
    out["share_of_rois"] = out["count"] / out.groupby(["method", "backbone", "category"])["count"].transform("sum")
    return out


def mask_alignment_summary(alignment):
    return (alignment.groupby("category")
            .agg(rois=("roi_path", "size"), lesion_brighter=("in_brighter", "mean"),
                 median_lesion_area=("mask_area_frac_224", "median"))
            .loc[["Mass", "Calcification"]].reset_index())


def specialist_test_auc(metrics):
    """Test AUC of every specialist on its own finding type, from the true-class probabilities recorded with the maps
    (CLAHE clip limit fixed at 4.0), and the mean over the three seeds."""
    from sklearn.metrics import roc_auc_score
    d = metrics[(metrics.dataset == "cbis") & (metrics.method == "gradcam")].copy()
    d["prob_malignant"] = np.where(d.label_idx == 1, d.prob_true, 1 - d.prob_true)
    per_seed = (d.groupby(["category", "backbone", "seed"])
                .apply(lambda g: roc_auc_score(g.label_idx, g.prob_malignant), include_groups=False)
                .rename("test_auc").reset_index())
    mean = per_seed.groupby(["category", "backbone"]).test_auc.mean().rename("mean_over_seeds").reset_index()
    return per_seed.merge(mean, on=["category", "backbone"])


def hirescam_vs_gradcam(metrics):
    """Largest difference between HiResCAM and Grad-CAM in every per-map metric (they are equal when global average
    pooling follows the final feature map)."""
    cols = ["entropy", "pointing_hit", "lift", "deletion_auc", "insertion_auc"]
    keys = ["dataset", "roi_path", "backbone", "seed"]
    g = metrics[metrics.method == "gradcam"].set_index(keys)[cols]
    h = metrics[metrics.method == "hirescam"].set_index(keys)[cols]
    both = g.join(h, lsuffix="_gradcam", rsuffix="_hirescam", how="inner")
    return pd.DataFrame([{"metric": c, "maps_compared": len(both),
                          "max_abs_difference": float(np.nanmax(np.abs(both[f"{c}_gradcam"] - both[f"{c}_hirescam"])))}
                         for c in cols])


# ---------------------------------------------------------------- positional baseline and input-invariance check

def _maps_by_key(npz):
    return {k.replace("__", "/"): npz[k] for k in npz.files}


def positional_baseline(metrics, maps, valid):
    """Pointing-game hit rate by the distance of each map's peak from the crop centre (larger of the row and
    column offsets, in units of one cell of the 7 x 7 grid; 0 = central cell, 3 = border ring).
    `maps` = {'gradcam': {...}, 'layercam': {...}} keyed 'roi_path|backbone|seed'."""
    from statsmodels.stats.proportion import proportion_confint
    rows = []
    for method, mp in maps.items():
        d = metrics[(metrics.dataset == "cbis") & (metrics.method == method) & metrics.backbone.isin(valid)
                    & ~metrics.zero_map].dropna(subset=["pointing_hit"])
        for r in d.itertuples():
            m = mp.get(f"{r.roi_path}|{r.backbone}|{r.seed}")
            if m is None:
                continue
            n = m.shape[0]
            i, j = np.unravel_index(np.argmax(m), m.shape)
            c = (n - 1) / 2
            ring = int(min(3, np.floor(max(abs(i - c), abs(j - c)) * 7 / n + 1e-9)))
            rows.append({"method": method, "backbone": r.backbone, "finding": r.category, "ring": ring,
                         "hit": r.pointing_hit, "chance": r.pointing_chance})
    P = pd.DataFrame(rows)
    out = P.groupby(["method", "finding", "ring"]).agg(maps=("hit", "size"), hits=("hit", "sum"),
                                                      hit_rate=("hit", "mean"), chance=("chance", "mean")).reset_index()
    lo, hi = proportion_confint(out.hits, out.maps, method="wilson")
    out["hit_rate_lo"], out["hit_rate_hi"] = lo, hi
    central = (P[P.ring == 0].groupby(["method", "backbone", "finding"]).size()
               / P.groupby(["method", "backbone", "finding"]).size()).rename("share_central").reset_index()
    return out, central.fillna(0)


def invariance_sensitivity(metrics, gradcam_maps, valid, n_rois=50, seed=0):
    """Input-invariance statistic of Grad-CAM maps (seed 42) of `n_rois` test ROIs per backbone and finding type,
    mixed with a growing share of a fixed central pattern (validity.fixed_pattern_sensitivity)."""
    rng = np.random.default_rng(seed)
    rows = []
    for b in valid:
        for f in FINDING_TYPES:
            d = metrics[(metrics.dataset == "cbis") & (metrics.method == "gradcam") & (metrics.backbone == b)
                        & (metrics.category == f) & (metrics.seed == 42) & ~metrics.zero_map]
            keys = sorted(f"{r}|{b}|42" for r in d.roi_path)
            keys = [k for k in keys if k in gradcam_maps]
            pick = rng.choice(len(keys), size=min(n_rois, len(keys)), replace=False)
            res = fixed_pattern_sensitivity([gradcam_maps[keys[i]] for i in sorted(pick)])
            rows.append({"backbone": b, "finding": f, **res})
    return pd.DataFrame(rows)
