"""Reproducibly generate all six Paper 1 v2.2.2 main figures at 1200 dpi (PNG) + editable SVG from locked JSON reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(r"d:\Breast Cancer Research")
OUT_DIR = ROOT / "manuscript" / "paper1" / "v2.2.2" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 1200,
    "svg.fonttype": "none",
})


def save_dual(fig: plt.Figure, stem: str) -> None:
    png_p = OUT_DIR / f"{stem}.png"
    svg_p = OUT_DIR / f"{stem}.svg"
    fig.savefig(png_p, bbox_inches="tight", dpi=1200)
    fig.savefig(svg_p, bbox_inches="tight", format="svg")
    plt.close(fig)


def draw_fig1() -> None:
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.6, 6.7), gridspec_kw={"height_ratios": [1.05, 1.0]})
    for ax in (ax_a, ax_b):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    def draw_box(ax, x, y, w, h, text, fc="white", ec="#263238", ls="-", fs=7.2):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=fc, edgecolor=ec, linewidth=1.3, linestyle=ls, zorder=2
        ))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.32, zorder=3)

    def arrow(ax, p1, p2):
        ax.add_patch(FancyArrowPatch(
            p1, p2, arrowstyle="-|>", mutation_scale=13, lw=1.3, color="#263238", zorder=4
        ))

    ax_a.text(0.01, 0.94, "A", fontsize=11, weight="bold",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#263238", lw=1.2))
    ax_a.text(0.51, 0.94, "Source calibration, SHA-256 locking, and external evaluation",
              ha="center", va="center", fontsize=9.8, weight="bold")

    boxes_a = [
        (0.03, 0.58, 0.43, 0.26, "1. RSNA Source Training & Calibration\n4 RSNA-supervised + 2 NYU-pretrained models\n2,382 val_calib patients (97 cancers)"),
        (0.54, 0.58, 0.43, 0.26, "2. Frozen Thresholds & SHA-256 Lock\nModel-specific 98% / 95% thresholds frozen\nScores SHA-256 locked before outcome join"),
        (0.03, 0.04, 0.43, 0.27, "3. Primary External Test (NLBS)\n6,184 four-view screening studies (5,868 clusters)\n151 cancer-positive (149 positive clusters)"),
        (0.54, 0.04, 0.43, 0.27, "4. Disclosed Post-Hoc Expansions (Exp 1-3)\nExp 1: RSNA fine-tuning | Exp 2: Category C AUROC\nExp 3: CMMD, LUMINA, IMDB, MIAS (unpooled)"),
    ]
    for idx, (x, y, w, h, txt) in enumerate(boxes_a):
        draw_box(ax_a, x, y, w, h, txt, fc="#f8fafc" if idx == 3 else "white", ls="--" if idx == 3 else "-", fs=7.0)

    arrow(ax_a, (0.47, 0.71), (0.53, 0.71))
    arrow(ax_a, (0.60, 0.568), (0.25, 0.322))
    arrow(ax_a, (0.47, 0.175), (0.53, 0.175))
    ax_a.text(0.73, 0.445, "Zero NLBS labels used in training,\ncheckpoint selection, or calibration",
              ha="center", va="center", fontsize=6.9, style="italic", zorder=5,
              bbox=dict(boxstyle="round,pad=0.30", fc="#fff8e1", ec="#ffd54f", lw=1.0))

    ax_b.text(0.01, 0.94, "B", fontsize=11, weight="bold",
              bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#263238", lw=1.2))
    ax_b.text(0.51, 0.94, "NL-Breast-Screening (NLBS) cohort construction and linkage units",
              ha="center", va="center", fontsize=9.8, weight="bold")

    boxes_b = [
        (0.05, 0.61, 0.40, 0.23, "DICOM Archive & Folders\n26,988 images across 5,997 case folders\n(6,430 folder-level subdirectories)"),
        (0.55, 0.61, 0.40, 0.23, "Unique Studies & Clusters\n6,359 unique StudyInstanceUID studies\n5,942 patient-like clusters (149 pos)"),
        (0.05, 0.19, 0.40, 0.25, "Matched Four-View Cohort\n6,184 studies (175 incomplete excluded)\n26,157 associated / 24,736 canonical images\n5,868 patient-like clusters"),
        (0.55, 0.19, 0.40, 0.25, "Primary Cohort Reference Outcomes\n151 cancer-positive (149 positive clusters)\n6,033 noncancer (4,557 normal;\n1,476 false-positive recalls)"),
    ]
    for x, y, w, h, txt in boxes_b:
        draw_box(ax_b, x, y, w, h, txt, fs=6.9)

    arrow(ax_b, (0.46, 0.725), (0.54, 0.725))
    arrow(ax_b, (0.75, 0.595), (0.25, 0.455))
    arrow(ax_b, (0.46, 0.315), (0.54, 0.315))
    ax_b.text(0.50, 0.055, "Secondary cohort breakdowns are detailed in Table 1; four-view study count is not a patient count.",
              ha="center", va="center", fontsize=6.8, style="italic")

    fig.tight_layout(h_pad=1.0)
    save_dual(fig, "Figure_01_Study_Design_v2_2_2")


def main() -> None:
    draw_fig1()

    with open(ROOT / "reports/paper1/six_model_final/six_model_summary.json", encoding="utf-8") as f:
        d_six = json.load(f)
    with open(ROOT / "reports/paper1/expanded/exp3/eval/exp3_summary.json", encoding="utf-8") as f:
        d_exp3 = json.load(f)
    with open(ROOT / "reports/paper1/expanded/exp3/imdb_mias/imdb_results.json", encoding="utf-8") as f:
        d_imdb = json.load(f)
    with open(ROOT / "reports/paper1/expanded/exp3/imdb_mias/mias_eval/exp3_summary.json", encoding="utf-8") as f:
        d_mias = json.load(f)

    PRIMARY_KEYS = [
        "ce_b5", "trust_b5", "dinov2_rsna", "resnet50_rsna", "gmic_pretrained", "nyu_fourview_pretrained"
    ]
    DISPLAY = {
        "ce_b5": "CE-only",
        "trust_b5": "TRUST-style",
        "dinov2_rsna": "DINOv2 RSNA",
        "resnet50_rsna": "ResNet-50 RSNA",
        "gmic_pretrained": "GMIC pretrained",
        "nyu_fourview_pretrained": "NYU 4-view pretrained",
    }
    models = [DISPLAY[k] for k in PRIMARY_KEYS]
    p4 = d_six["nlbs_common_4view_primary"]["models"]
    rs = d_six["rsna_source_eval"]

    auroc = np.array([p4[k]["auroc"] for k in PRIMARY_KEYS])
    auroc_ci = np.array([[p4[k]["bootstrap_95ci"]["auroc"]["ci95_low"], p4[k]["bootstrap_95ci"]["auroc"]["ci95_high"]] for k in PRIMARY_KEYS])
    sens98 = np.array([p4[k]["target_98"]["triage_recall"] * 100.0 for k in PRIMARY_KEYS])
    tn98 = np.array([p4[k]["target_98"]["n_dismissed"] - p4[k]["target_98"]["missed_cancers"] for k in PRIMARY_KEYS], dtype=int)
    fn98 = np.array([p4[k]["target_98"]["missed_cancers"] for k in PRIMARY_KEYS], dtype=int)
    spec98 = (tn98 / 6033.0) * 100.0
    rsna_sens = np.array([rs[k]["oof_pooled"]["target_98_sens"] * 100.0 for k in PRIMARY_KEYS])
    rsna_auroc = np.array([rs[k]["auroc"] for k in PRIMARY_KEYS])

    # Figure 2
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    size = 300 + (auroc - auroc.min()) / (auroc.max() - auroc.min()) * 420
    colors = ["#4c78a8", "#4c78a8", "#4c78a8", "#4c78a8", "#e07a28", "#e07a28"]
    ax.scatter(spec98, sens98, s=size, c=colors, alpha=0.80, edgecolor="black", linewidth=0.7)
    label_offsets = {
        "NYU 4-view pretrained": (20, -2),
        "DINOv2 RSNA": (14, 12),
        "ResNet-50 RSNA": (14, -15),
        "GMIC pretrained": (20, -15),
        "CE-only": (16, 12),
        "TRUST-style": (-12, 18),
    }
    for x, y, m in zip(spec98, sens98, models):
        ha = "right" if m == "TRUST-style" else "left"
        ax.annotate(m, (x, y), xytext=label_offsets[m], textcoords="offset points", fontsize=8.8, ha=ha, va="center")
    ax.axhline(98, color="#555555", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Correct noncancer dismissal (specificity = TN / 6,033, %)")
    ax.set_ylabel("Observed cancer sensitivity (TP / 151, %)")
    ax.set_title("Primary NLBS benchmark: sensitivity versus correct noncancer dismissal", weight="bold")
    ax.set_xlim(0, 46)
    ax.set_ylim(82, 102)
    handles = [
        Line2D([0], [0], color="#555555", linestyle="--", lw=1.2, label="98% sensitivity target"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#4c78a8", markersize=8, label="Stratum A: RSNA-supervised"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#e07a28", markersize=8, label="Stratum B: Original pretrained"),
    ]
    ax.legend(handles=handles, frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.97), fontsize=8.5)
    ax.text(0.02, 0.02, "Bubble size encodes AUROC; x-axis is specificity (not overall dismissal).", transform=ax.transAxes, fontsize=8.0)
    fig.tight_layout()
    save_dual(fig, "Figure_02_Sensitivity_vs_Specificity_v2_2_2")

    # Figure 3: Dismissal Decomposition
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    y = np.arange(len(models))
    ax.barh(y, tn98, label="Correctly dismissed noncancer examinations (TN)", color="#4c78a8")
    ax.barh(y, fn98, left=tn98, label="Cancer examinations dismissed (FN)", color="#d95f5f")
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    for i, (tn, fn) in enumerate(zip(tn98, fn98)):
        ax.text(tn + fn + 35, i, f"{tn + fn:,} (TN={tn:,}, FN={fn})", va="center", fontsize=8.5)
    ax.set_xlim(0, max(tn98 + fn98) * 1.28)
    ax.set_xlabel("Number of examinations below the frozen RSNA 98% threshold")
    ax.set_title("What each model dismisses at the frozen RSNA 98% threshold", weight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    save_dual(fig, "Figure_03_Dismissal_Decomposition_v2_2_2")

    # Figure 4: Source-to-target
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 5.2), gridspec_kw={"wspace": 0.14})
    for i in range(len(models)):
        axs[0].plot([rsna_sens[i], sens98[i]], [i, i], color="#9aa0a6", linewidth=1.2, zorder=1)
        axs[0].scatter(rsna_sens[i], i, marker="o", s=50, color="#1f77b4", zorder=2)
        axs[0].scatter(sens98[i], i, marker="s", s=50, color="#e07a28", zorder=2)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(models)
    axs[0].invert_yaxis()
    axs[0].set_xlim(80, 101.5)
    axs[0].set_xlabel("Sensitivity (%)")
    axs[0].set_title("Sensitivity: RSNA OOF vs NLBS", fontsize=10.5, weight="bold", pad=8)
    for i in range(len(models)):
        axs[1].plot([rsna_auroc[i], auroc[i]], [i, i], color="#9aa0a6", linewidth=1.2, zorder=1)
        axs[1].scatter(rsna_auroc[i], i, marker="o", s=58, color="#1f77b4", zorder=2)
        axs[1].scatter(auroc[i], i, marker="s", s=44, color="#e07a28", zorder=3)
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([])
    axs[1].invert_yaxis()
    axs[1].set_xlim(0.58, 0.90)
    axs[1].set_xlabel("AUROC")
    axs[1].set_title("AUROC: RSNA OOF vs NLBS", fontsize=10.5, weight="bold", pad=8)
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#1f77b4", markersize=7, label="RSNA source OOF (N=2,382; 97 pos)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#e07a28", markersize=7, label="NLBS external (N=6,184; 151 pos)"),
    ]
    fig.legend(handles=legend_handles, frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 0.91))
    fig.suptitle("Source-to-target performance comparison (descriptive)", fontsize=12.5, weight="bold", y=0.975)
    fig.text(0.54, 0.015, "Source values are RSNA 2-fold out-of-fold estimates; target values are locked NLBS external results.", ha="center", fontsize=8.2)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.79, bottom=0.14, wspace=0.14)
    save_dual(fig, "Figure_04_Source_to_Target_Comparison_v2_2_2")

    # Figure 5: AUROC Forest
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    lo = auroc - auroc_ci[:, 0]
    hi = auroc_ci[:, 1] - auroc
    ax.errorbar(auroc, y, xerr=np.vstack([lo, hi]), fmt="o", capsize=4, linewidth=1.6, color="#1f5a85")
    for i in range(len(models)):
        ax.text(auroc_ci[i, 1] + 0.010, i, f"{auroc[i]:.3f} [{auroc_ci[i, 0]:.3f}, {auroc_ci[i, 1]:.3f}]", va="center", fontsize=8.5)
    ax.axvline(0.5, color="#777777", linestyle="--", linewidth=1, label="Chance reference (0.50)")
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.05)
    ax.set_xlabel("AUROC (95% bootstrap confidence interval)")
    ax.set_title("NLBS discrimination with 95% confidence intervals (N = 6,184)", weight="bold")
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.08, 0.03), fontsize=8.5)
    fig.tight_layout()
    save_dual(fig, "Figure_05_AUROC_Forest_v2_2_2")

    # Figure 6: Native Vector Two-Panel External Heatmaps
    SHORT = {
        "ce_b5": "CE-only",
        "trust_b5": "TRUST-style",
        "dinov2_rsna": "DINOv2",
        "resnet50_rsna": "ResNet-50",
        "gmic_rsna_finetuned": "GMIC RSNA-ft",
        "nyu_fourview_rsna_finetuned": "NYU RSNA-ft",
    }
    exp3_keys = ["ce_b5", "trust_b5", "dinov2_rsna", "resnet50_rsna", "gmic_rsna_finetuned", "nyu_fourview_rsna_finetuned"]
    cols = [SHORT[k] for k in exp3_keys]
    specs = [
        ("[Screening] NLBS (N=6,184)", d_exp3["datasets"]["nlbs"]["common_4view_cohort"]["models"], "triage_recall"),
        ("[Diagnostic] CMMD 4-view (N=826)", d_exp3["datasets"]["cmmd"]["common_4view_cohort"]["models"], "triage_recall"),
        ("[Diagnostic] LUMINA (N=468)", d_exp3["datasets"]["lumina"]["full_cohort_view_agnostic"]["models"], "triage_recall"),
        ("[Tertiary] IMDB strict r2 (N=223)", d_imdb["analyses"]["analysis_a_r2_path"]["models"], "sensitivity"),
        ("[Legacy film] MIAS (N=161)", d_mias["datasets"]["mias"]["full_cohort_view_agnostic"]["models"], "triage_recall"),
    ]
    rows = [s[0] for s in specs]
    auc_mat = np.full((len(rows), len(exp3_keys)), np.nan)
    sens_mat = np.full((len(rows), len(exp3_keys)), np.nan)
    for i, (_, mdict, skey) in enumerate(specs):
        for j, mk in enumerate(exp3_keys):
            if mk in mdict:
                auc_mat[i, j] = float(mdict[mk]["auroc"])
                sens_mat[i, j] = float(mdict[mk]["target_98"][skey]) * 100.0

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    panels = [
        (axs[0], auc_mat, "A", "Discrimination (AUROC, unpooled)", "viridis", 0.4, 0.9, ".3f", "AUROC", True),
        (axs[1], sens_mat, "B", "Sensitivity at frozen 98% cutoffs", "magma", 0, 100, ".1f", "Sensitivity (%)", False),
    ]
    for ax, mat, p_lbl, ttl, cmap_n, vmin, vmax, fmt, clbl, show_y in panels:
        cmap_o = plt.get_cmap(cmap_n).copy()
        cmap_o.set_bad(color="#eceff1")
        im = ax.imshow(np.ma.masked_invalid(mat), aspect="auto", cmap=cmap_o, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(cols)))
        ax.set_xticklabels(cols, rotation=24, ha="right", fontsize=8.0)
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels(rows if show_y else [], fontsize=8.0)
        for sep in (0.5, 2.5, 3.5):
            ax.axhline(sep, color="white", linewidth=1.8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if np.isnan(v):
                    ax.text(j, i, "N/A", ha="center", va="center", fontsize=7.6, color="#546e7a", style="italic")
                else:
                    tc = "white" if v < (0.62 if clbl == "AUROC" else 65) else "black"
                    ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=7.6, color=tc)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(clbl, fontsize=8.2)
        cbar.ax.tick_params(labelsize=7.5)
        ax.set_title(ttl, fontsize=9.5, weight="bold", pad=12, loc="right")
        ax.text(0.0, 1.07, p_lbl, transform=ax.transAxes, fontsize=10.5, weight="bold",
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#263238", lw=1.0))
    fig.suptitle("External-cohort stress tests across clinical and acquisition domains (unpooled)", fontsize=10.8, weight="bold")
    save_dual(fig, "Figure_06_Cross_Cohort_Heatmaps_v2_2_2")
    print("Generated all 6 native 1200-dpi PNG + SVG figures in:", OUT_DIR)


if __name__ == "__main__":
    main()
