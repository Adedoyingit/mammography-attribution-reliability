"""Figures 2-6 and Supplementary Figures S1-S4 of the paper (CPU).

Reads the released validity results and per-map metrics, and the tables written by run_analyses.py.
Figure 1 is the framework diagram (results/figures/fig1_framework.png). Figure 3 (example overlays) needs the
CBIS-DDSM region-of-interest images; pass their folder with --images, otherwise it is skipped.

Example
-------
    python scripts/run_analyses.py
    python scripts/make_figures.py --images data/cbis/cbis_rois
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing the package

import argparse  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from mammo_attribution.analysis import per_roi  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
BB = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "densenet121": "DenseNet-121",
      "convnext_tiny": "ConvNeXt-Tiny"}
CNN, VALID = list(BB), list(BB)[:3]
FINDINGS = ["Mass", "Calcification"]
FC = {"Mass": "#0072B2", "Calcification": "#E69F00"}
MC = {"gradcam": "#0072B2", "shapleycam": "#56B4E9", "gradcampp": "#009E73", "kpcacam": "#CC79A7",
      "layercam": "#D55E00"}
ML = {"gradcam": "Grad-CAM", "shapleycam": "ShapleyCAM", "gradcampp": "Grad-CAM++", "kpcacam": "KPCA-CAM",
      "layercam": "LayerCAM (28 × 28)"}
MM = {"gradcam": "o", "shapleycam": "D", "gradcampp": "^", "kpcacam": "v", "layercam": "s"}
W = 7.2
ROWS = [(b, f) for b in VALID for f in FINDINGS]
ROW_LABELS = [f"{BB[b]}, {'mass' if f == 'Mass' else 'calc.'}" for b, f in ROWS]


def letter(ax, s, dx=-0.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom")


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", name)


def forest(ax, table, methods, col, lo, hi, offset=0.16, colours=MC, markers=MM, labels=ML, shift=0.0, slot=None, nslots=None):
    y = np.arange(len(ROWS))[::-1].astype(float)
    for k, m in enumerate(methods):
        d = table[table.method == m].set_index(["backbone", "finding"]).reindex(ROWS)
        k, n = (k, len(methods)) if slot is None else (slot, nslots)
        off = (k - (n - 1) / 2) * offset
        base = d[shift].values if isinstance(shift, str) else shift
        v, lo_v, hi_v = d[col].values - base, d[lo].values - base, d[hi].values - base
        ax.errorbar(v, y + off, xerr=[v - lo_v, hi_v - v], fmt=markers.get(m, "o"), ms=3.2, lw=0.7,
                    color=colours.get(m, "k"), label=labels.get(m, m))
    for yy in y[1::2][:-1] - 0.5:
        ax.axhline(yy, color="0.88", lw=0.5)
    ax.set_yticks(y)
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--tables", type=Path, default=Path("results/tables"))
    ap.add_argument("--out", type=Path, default=Path("results/figures"))
    ap.add_argument("--images", type=Path, default=None, help="folder containing the cbis_rois images (Figure 3)")
    args = ap.parse_args()
    out, T, VAL, ATT = args.out, args.tables, args.results / "validity", args.results / "attributions"
    out.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(ATT / "attribution_metrics.csv.gz")
    A = per_roi(metrics)
    A = A[A.dataset == "cbis"]

    # Figure 2: validity gate
    san, inv = pd.read_csv(VAL / "randomisation.csv"), pd.read_csv(VAL / "input_invariance.csv")
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(W, 2.7), gridspec_kw=dict(wspace=0.45))
    x = np.arange(len(CNN))
    for f, dx in (("Mass", -0.2), ("Calcification", 0.2)):
        d = san[san.finding == f].set_index("backbone").loc[CNN]
        axa.scatter(x + dx - 0.05, d.head_random_r, marker="o", color=FC[f], s=18, label=f"{f}: head re-initialised")
        axa.scatter(x + dx + 0.05, d.full_random_r, marker="s", facecolor="white", edgecolor=FC[f], s=18,
                    label=f"{f}: fully re-initialised")
        d = inv[inv.finding == f].set_index("backbone").loc[CNN]
        axb.bar(x + dx * 0.9, d.mean_pairwise_r, 0.34, color=FC[f], label=f)
    axa.axhline(0, color="k", lw=0.7)
    axa.set_ylabel("Spearman correlation with\ntrained-model map")
    axa.set_ylim(-0.6, 0.6)
    axa.legend(fontsize=5.8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=2)
    axb.axhline(0.5, color="k", lw=0.9, ls="--")
    axb.text(3.45, 0.52, "invalid above 0.5", fontsize=6, ha="right")
    axb.set_ylim(0, 0.8)
    axb.set_ylabel("Input invariance\n(mean map correlation across ROIs)")
    axb.legend(frameon=False, loc="upper left")
    for ax, s in ((axa, "a"), (axb, "b")):
        ax.set_xticks(x)
        ax.set_xticklabels([BB[b] for b in CNN], rotation=25, ha="right")
        letter(ax, s, dx=-0.25)
    save(fig, out, "fig2_validity")

    # Figure 3: example maps (needs the images)
    if args.images is None:
        print("No --images folder given: Figure 3 skipped")
    else:
        import cv2
        z = {m: np.load(ATT / f"{m}_maps.npz") for m in ("gradcam", "layercam")}
        picks = (A[(A.method == "layercam") & A.backbone.isin(VALID)].groupby(["roi_path", "category"]).size()
                 .reset_index().groupby("category", group_keys=False).apply(lambda d: d.sample(2, random_state=7)))
        fig, axes = plt.subplots(len(picks), 1 + 2 * len(VALID), figsize=(W, 1.05 * len(picks) + 0.4))
        for i, (_, p) in enumerate(picks.iterrows()):
            img = cv2.imread(str(args.images / p.roi_path.split("cbis_rois/")[-1]), cv2.IMREAD_GRAYSCALE)
            axes[i, 0].imshow(img, cmap="gray")
            axes[i, 0].set_ylabel(p.category, fontsize=7)
            for j, b in enumerate(VALID):
                for k, (m, name) in enumerate((("gradcam", "Grad-CAM"), ("layercam", "LayerCAM"))):
                    ax = axes[i, 1 + 2 * j + k]
                    ax.imshow(img, cmap="gray")
                    cam = z[m][f"{p.roi_path}|{b}|42".replace("/", "__")].astype(float)
                    ax.imshow(cv2.resize(cam, img.shape[::-1], interpolation=cv2.INTER_NEAREST), cmap="jet", alpha=0.4)
                    if i == 0:
                        ax.set_title(f"{BB[b]}\n{name}", fontsize=6.5)
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        save(fig, out, "fig3_examples")

    # Figure 4: concentration by finding type and correctness
    fig, axes = plt.subplots(2, 2, figsize=(W, 4.6), gridspec_kw=dict(hspace=0.55, wspace=0.3))
    for j, m in enumerate(("gradcam", "layercam")):
        d = A[(A.method == m) & A.backbone.isin(VALID)]
        ax = axes[0, j]
        data = [d[(d.backbone == b) & (d.category == c)].entropy for b in VALID for c in FINDINGS]
        bp = ax.boxplot(data, positions=[i * 3 + k for i in range(3) for k in (0, 1)], widths=0.8,
                        patch_artist=True, showfliers=False)
        for k, patch in enumerate(bp["boxes"]):
            patch.set_facecolor(FC[FINDINGS[k % 2]])
        ax.set_xticks([i * 3 + 0.5 for i in range(3)])
        ax.set_xticklabels([BB[b] for b in VALID])
        ax.set_title("Grad-CAM (7 × 7)" if m == "gradcam" else "LayerCAM (28 × 28)", fontsize=7.5)
        ax.set_ylabel("Spatial entropy (bits)")
        ax2 = axes[1, j]
        for i, b in enumerate(VALID):
            for k, c in enumerate(FINDINGS):
                for q, ok in enumerate((True, False)):
                    e = d[(d.backbone == b) & (d.category == c) & ((d.correct >= 0.5) == ok)].entropy
                    ax2.bar(i * 5 + k * 2 + q * 0.8, e.mean(), 0.8, yerr=e.std() / np.sqrt(max(1, len(e))),
                            capsize=1.5, color=FC[c], alpha=0.9 if ok else 0.45, error_kw=dict(lw=0.6))
        ax2.set_ylim(d.entropy.quantile(0.02) - 0.2, d.entropy.quantile(0.9) + 0.1)
        ax2.set_xticks([i * 5 + 1.4 for i in range(3)])
        ax2.set_xticklabels([BB[b] for b in VALID])
        ax2.set_ylabel("Spatial entropy (mean ± s.e.)")
    handles = [Patch(color=FC["Mass"], label="Mass"), Patch(color=FC["Calcification"], label="Calcification"),
               Patch(color="#777777", alpha=0.9, label="correct"), Patch(color="#777777", alpha=0.4, label="misclassified")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    for ax, s in zip(axes.flat, "abcd"):
        letter(ax, s)
    save(fig, out, "fig4_concentration")

    # Figure 5: five attribution methods
    summ = pd.read_csv(T / "methods_summary_cbis.csv")
    stab = pd.read_csv(T / "seed_stability_cbis.csv")
    methods = ["gradcam", "shapleycam", "gradcampp", "kpcacam", "layercam"]
    fig, axes = plt.subplots(1, 3, figsize=(W, 3.4), sharey=True, gridspec_kw=dict(wspace=0.1))
    forest(axes[0], summ, methods, "del_gain", "del_gain_lo", "del_gain_hi")
    axes[0].axvline(0, color="0.3", lw=0.6)
    axes[0].set_xlabel("Deletion gain over random map")
    forest(axes[1], summ, methods, "pointing_hit", "pointing_hit_lo", "pointing_hit_hi", shift="pointing_chance")
    axes[1].axvline(0, color="0.3", lw=0.6)
    axes[1].set_xlabel("Pointing hit rate − chance")
    forest(axes[2], stab, methods, "single_model_r", "single_lo", "single_hi")
    axes[2].set_xlabel("Seed agreement (Spearman)")
    axes[0].set_yticklabels(ROW_LABELS)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="lower center", bbox_to_anchor=(0.55, 0.99), ncol=5)
    for ax, s in zip(axes, "abc"):
        letter(ax, s, dx=-0.6 if s == "a" else -0.08)
    save(fig, out, "fig5_methods")

    # Figure 6: consensus attribution
    cons = pd.read_csv(T / "tableS1_consensus_intervals.csv")
    variants = {"single": "Single map", "flip": "Flip-averaged", "seedcons": "Seed consensus", "fullcons": "Full consensus"}
    vcol = {"single": "#999999", "flip": "#56B4E9", "seedcons": "#E69F00", "fullcons": "#000000"}
    vmark = {"single": "o", "flip": "s", "seedcons": "^", "fullcons": "D"}

    def stab_rows(base, v):
        """Agreement with an independent model for one variant, as (method key, estimate, lo, hi) columns."""
        if v in ("single", "flip"):
            d = stab[stab.method == (base if v == "single" else f"{base}_flip")]
            return d.assign(est=d.single_model_r, lo=d.single_lo, hi=d.single_hi)
        d = stab[stab.method == (base if v == "seedcons" else f"{base}_flip")]
        return d.assign(est=d.consensus_r, lo=d.consensus_lo, hi=d.consensus_hi)

    fig, axes = plt.subplots(1, 4, figsize=(W, 3.4), sharey=True, gridspec_kw=dict(wspace=0.12))
    for j, base in enumerate(("gradcam", "layercam")):
        for k, v in enumerate(variants):
            t = stab_rows(base, v).assign(method=v)
            forest(axes[j], t, [v], "est", "lo", "hi", colours=vcol, markers=vmark, labels=variants, slot=k, nslots=4)
            key = base if v == "single" else f"{base}_{v}"
            t = cons[cons.method == key].assign(method=v)
            forest(axes[j + 2], t, [v], "del_gain", "del_gain_lo", "del_gain_hi", colours=vcol, markers=vmark,
                   labels=variants, slot=k, nslots=4)
        title = "Grad-CAM" if base == "gradcam" else "LayerCAM"
        axes[j].set_title(title, loc="left", fontsize=7.5)
        axes[j + 2].set_title(title, loc="left", fontsize=7.5)
    for ax in axes[:2]:
        ax.set_xlim(-0.03, 0.8)
        ax.set_xlabel("Agreement with an\nindependent model")
    for ax in axes[2:]:
        ax.axvline(0, color="0.3", lw=0.6)
        ax.set_xlabel("Deletion gain\nover random map")
    axes[0].set_yticklabels(ROW_LABELS)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[:4], lab[:4], frameon=False, loc="lower center", bbox_to_anchor=(0.55, 0.99), ncol=4)
    for ax, s in zip(axes, "abcd"):
        letter(ax, s, dx=-0.85 if s == "a" else -0.1)
    save(fig, out, "fig6_consensus")

    # Supplementary Figure S1: faithfulness of Grad-CAM and LayerCAM, all four backbones
    faith = pd.read_csv(T / "faithfulness_gradcam_layercam.csv")
    rows4 = [(b, f) for b in CNN for f in FINDINGS]
    labels4 = [f"{BB[b]}, {'mass' if f == 'Mass' else 'calc.'}" for b, f in rows4]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    y4 = np.arange(len(rows4))[::-1]
    for ax, col, title in zip(axes, ("del_gain", "ins_gain"), ("Deletion gain over random map", "Insertion gain over random map")):
        for k, m in enumerate(("gradcam", "layercam")):
            d = faith[faith.method == m].set_index(["backbone", "finding"]).reindex(rows4)
            ax.errorbar(d[col], y4 + (k - 0.5) * 0.3, xerr=[d[col] - d[f"{col}_lo"], d[f"{col}_hi"] - d[col]],
                        fmt=MM[m], ms=3.5, capsize=1.5, color=MC[m], label="Grad-CAM (7 × 7)" if m == "gradcam" else ML[m])
        ax.axvline(0, color="k", lw=0.7)
        ax.set_xlabel(title)
    axes[0].set_yticks(y4)
    axes[0].set_yticklabels(labels4)
    axes[0].legend(frameon=False, loc="lower right")
    for ax, s in zip(axes, "ab"):
        letter(ax, s, dx=-0.5 if s == "a" else -0.05)
    save(fig, out, "figS1_faithfulness")

    # Supplementary Figure S2: localisation of Grad-CAM and LayerCAM
    loc = pd.read_csv(T / "tableS2_localisation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), gridspec_kw=dict(wspace=0.3))
    for ax, f, s in zip(axes, FINDINGS, "ab"):
        xx = np.arange(len(VALID))
        for k, m in enumerate(("gradcam", "layercam")):
            d = loc[(loc.method == m) & (loc.finding == f)].set_index("backbone").loc[VALID]
            xo = xx + (k - 0.5) * 0.25
            ax.errorbar(xo, d.pointing_hit, yerr=[d.pointing_hit - d.pointing_hit_lo, d.pointing_hit_hi - d.pointing_hit],
                        fmt=MM[m], ms=4, capsize=2, color=MC[m], label="Grad-CAM (7 × 7)" if m == "gradcam" else ML[m])
            for xi, c in zip(xo, d.pointing_chance):
                ax.plot([xi - 0.1, xi + 0.1], [c, c], color=MC[m], lw=1.6, alpha=0.5)
        ax.set_xticks(xx)
        ax.set_xticklabels([BB[b] for b in VALID])
        ax.set_ylim(0.3, 0.95)
        ax.set_title("Masses" if f == "Mass" else "Calcifications", fontsize=8)
        letter(ax, s, dx=-0.15)
    axes[0].set_ylabel("Pointing-game hit rate (95% CI)")
    axes[0].legend(frameon=False, loc="lower left")
    axes[1].text(2.4, 0.33, "bars: chance rate", fontsize=6, ha="right")
    save(fig, out, "figS2_localisation")

    # Supplementary Figure S3: seed stability of Grad-CAM and LayerCAM
    st = pd.read_csv(ATT / "seed_stability_per_roi.csv.gz")
    st = st[(st.dataset == "cbis") & st.method.isin(["gradcam", "layercam"])]
    g = st.groupby(["method", "backbone"]).pairwise_r.agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    xx = np.arange(len(VALID))
    for k, m in enumerate(("gradcam", "layercam")):
        d = g.loc[m].loc[VALID]
        ax.bar(xx + (k - 0.5) * 0.36, d["mean"], 0.36, yerr=d["std"], capsize=2, color=MC[m],
               label="Grad-CAM (7 × 7)" if m == "gradcam" else ML[m], error_kw=dict(lw=0.6))
    ax.set_xticks(xx)
    ax.set_xticklabels([BB[b] for b in VALID])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Map agreement across seeds\n(mean pairwise Spearman ± s.d.)")
    ax.legend(frameon=False, loc="upper left")
    save(fig, out, "figS3_seed_stability")

    # Supplementary Figure S4: positional baseline
    pos = pd.read_csv(T / "figS4_positional_baseline.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True)
    for ax, f, s in zip(axes, FINDINGS, "ab"):
        for m, dx, ls in (("gradcam", -0.06, "-"), ("layercam", 0.06, "--")):
            d = pos[(pos.method == m) & (pos.finding == f)].sort_values("ring")
            ax.errorbar(d.ring + dx, d.hit_rate, yerr=[d.hit_rate - d.hit_rate_lo, d.hit_rate_hi - d.hit_rate],
                        fmt=MM[m], ls=ls, ms=4, capsize=2, lw=1.2, color=MC[m],
                        label="Grad-CAM (7 × 7)" if m == "gradcam" else ML[m])
            ax.axhline(d.chance.mean(), color=MC[m], lw=0.8, ls=":")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["centre", "1", "2", "3 (border)"])
        ax.set_xlabel("Distance of map peak from crop centre\n(7 × 7 cells)")
        ax.set_title("Masses" if f == "Mass" else "Calcifications", loc="left", fontsize=8)
        ax.set_ylim(-0.03, 1.05)
        letter(ax, s, dx=-0.1)
    axes[0].set_ylabel("Pointing-game hit rate")
    axes[1].legend(frameon=False, loc="lower left")
    save(fig, out, "figS4_positional")


if __name__ == "__main__":
    main()
