"""Generate all Paper 1 figures and audited summary CSVs from locked JSON reports.

All numeric values are read directly from locked evaluation JSONs under
``reports/paper1/`` with strict denominator and metric consistency assertions.
No hardcoded metric arrays are used.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = Path(__file__).resolve().parent
OUT_MAIN = BUNDLE / 'Figures' / 'Main'
OUT_SUPP = BUNDLE / 'Figures' / 'Supplementary'
OUT_INT = BUNDLE / 'Figures' / 'Internal'
OUT_DATA = BUNDLE / 'Data'

for d in (OUT_MAIN, OUT_SUPP, OUT_INT, OUT_DATA):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Authoritative locked JSON sources
SRC_SIX = ROOT / 'reports' / 'paper1' / 'six_model_final' / 'six_model_summary.json'
SRC_EXP1_GMIC = ROOT / 'reports' / 'paper1' / 'expanded' / 'exp1' / 'gmic_rsna_finetuned_nlbs_evaluation.json'
SRC_EXP1_NYU = ROOT / 'reports' / 'paper1' / 'expanded' / 'exp1' / 'nyu_fourview_rsna_finetuned_nlbs_evaluation.json'
SRC_EXP2 = ROOT / 'reports' / 'paper1' / 'expanded' / 'exp2' / 'exp2_summary.json'
SRC_EXP3 = ROOT / 'reports' / 'paper1' / 'expanded' / 'exp3' / 'eval' / 'exp3_summary.json'
SRC_IMDB = ROOT / 'reports' / 'paper1' / 'expanded' / 'exp3' / 'imdb_mias' / 'imdb_results.json'
SRC_MIAS = ROOT / 'reports' / 'paper1' / 'expanded' / 'exp3' / 'imdb_mias' / 'mias_eval' / 'exp3_summary.json'

PRIMARY_KEYS = [
    'ce_b5',
    'trust_b5',
    'dinov2_rsna',
    'resnet50_rsna',
    'gmic_pretrained',
    'nyu_fourview_pretrained',
]
DISPLAY_NAMES = {
    'ce_b5': 'CE-only',
    'trust_b5': 'TRUST-style',
    'dinov2_rsna': 'DINOv2 RSNA',
    'resnet50_rsna': 'ResNet-50 RSNA',
    'gmic_pretrained': 'GMIC pretrained',
    'nyu_fourview_pretrained': 'NYU 4-view pretrained',
    'gmic_rsna_finetuned': 'GMIC RSNA-ft',
    'nyu_fourview_rsna_finetuned': 'NYU RSNA-ft',
    'glam_pretrained': 'GLAM pretrained',
    'end2end_cbis_ddsm': 'End2End CBIS-DDSM',
}
SHORT_HEATMAP_NAMES = {
    'ce_b5': 'CE',
    'trust_b5': 'TRUST-style',
    'dinov2_rsna': 'DINOv2',
    'resnet50_rsna': 'ResNet-50',
    'gmic_rsna_finetuned': 'GMIC RSNA-ft',
    'nyu_fourview_rsna_finetuned': 'NYU RSNA-ft',
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f'Required locked JSON missing: {path}')
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def validate_nlbs_primary_record(name: str, rec: dict) -> dict:
    """Validate primary NLBS 4-view cohort counts, metrics, and 95% CIs."""
    t98 = rec['target_98']
    t95 = rec['target_95']
    assert t98['total_cases'] == 6184, f'{name}: expected 6184 cases, got {t98["total_cases"]}'
    assert t98['total_cancers'] == 151, f'{name}: expected 151 cancers, got {t98["total_cancers"]}'

    tp = int(t98['detected_cancers'])
    fn = int(t98['missed_cancers'])
    tn = int(t98['n_dismissed']) - fn
    fp = int(t98['n_retained']) - tp

    assert tp + fn == 151, f'{name}: TP+FN={tp+fn} != 151'
    assert tn + fp == 6033, f'{name}: TN+FP={tn+fp} != 6033'
    assert tp + fn + tn + fp == 6184, f'{name}: total={tp+fn+tn+fp} != 6184'

    sens98 = tp / 151.0
    spec98 = tn / 6033.0
    dis98 = (tn + fp * 0 + fn) / 6184.0
    assert abs(t98['triage_recall'] - sens98) < 1e-9, f'{name}: sens98 mismatch'
    assert abs(t98['dismissal_rate'] - dis98) < 1e-9, f'{name}: dis98 mismatch'

    tp95 = int(t95['detected_cancers'])
    fn95 = int(t95['missed_cancers'])
    tn95 = int(t95['n_dismissed']) - fn95
    fp95 = int(t95['n_retained']) - tp95
    assert tp95 + fn95 == 151, f'{name} t95: TP+FN != 151'
    assert tn95 + fp95 == 6033, f'{name} t95: TN+FP != 6033'
    assert abs(t95['triage_recall'] - tp95 / 151.0) < 1e-9, f'{name}: sens95 mismatch'
    assert abs(t95['dismissal_rate'] - (tn95 + fn95) / 6184.0) < 1e-9, f'{name}: dis95 mismatch'

    ci_key = 'auroc'
    ci = rec['bootstrap_95ci'][ci_key]
    auroc = float(rec['auroc'])
    assert 0.0 < ci['ci95_low'] <= auroc <= ci['ci95_high'] <= 1.0, (
        f'{name}: AUROC {auroc} outside CI [{ci["ci95_low"]}, {ci["ci95_high"]}]'
    )

    return {
        'auroc': auroc,
        'ci_low': float(ci['ci95_low']),
        'ci_high': float(ci['ci95_high']),
        'auprc': float(rec['auprc']),
        'sens98_pct': sens98 * 100.0,
        'spec98_pct': spec98 * 100.0,
        'dis98_pct': dis98 * 100.0,
        'miss98': fn,
        'tp': tp,
        'fn': fn,
        'fp': fp,
        'tn': tn,
        'sens95_pct': (tp95 / 151.0) * 100.0,
        'dis95_pct': ((tn95 + fn95) / 6184.0) * 100.0,
    }


def main() -> None:
    d_six = load_json(SRC_SIX)
    d_exp1_gmic = load_json(SRC_EXP1_GMIC)
    d_exp1_nyu = load_json(SRC_EXP1_NYU)
    d_exp2 = load_json(SRC_EXP2)
    d_exp3 = load_json(SRC_EXP3)
    d_imdb = load_json(SRC_IMDB)
    d_mias = load_json(SRC_MIAS)

    # Validate primary NLBS cohort header
    nlbs_primary = d_six['nlbs_common_4view_primary']
    assert nlbs_primary['n_units'] == 6184
    assert nlbs_primary['n_clusters'] == 5868
    assert nlbs_primary['n_positive'] == 151

    validated = {}
    for k in PRIMARY_KEYS:
        validated[k] = validate_nlbs_primary_record(k, nlbs_primary['models'][k])

    # Validate Exp 1 fine-tuned specialists on NLBS common 4-view
    val_gmic_ft = validate_nlbs_primary_record('gmic_rsna_finetuned', d_exp1_gmic['nlbs_common_4view_primary'])
    val_nyu_ft = validate_nlbs_primary_record('nyu_fourview_rsna_finetuned', d_exp1_nyu['nlbs_common_4view_primary'])

    # Cross-check Exp 1 vs Exp 3 NLBS common 4-view
    for k, v in [('gmic_rsna_finetuned', val_gmic_ft), ('nyu_fourview_rsna_finetuned', val_nyu_ft)]:
        exp3_m = d_exp3['datasets']['nlbs']['common_4view_cohort']['models'][k]
        assert abs(exp3_m['auroc'] - v['auroc']) < 1e-12, f'{k}: Exp1 vs Exp3 AUROC mismatch'

    models = [DISPLAY_NAMES[k] for k in PRIMARY_KEYS]
    auroc = np.array([validated[k]['auroc'] for k in PRIMARY_KEYS])
    auroc_ci = np.array([[validated[k]['ci_low'], validated[k]['ci_high']] for k in PRIMARY_KEYS])
    auprc = np.array([validated[k]['auprc'] for k in PRIMARY_KEYS])
    sens98 = np.array([validated[k]['sens98_pct'] for k in PRIMARY_KEYS])
    spec98 = np.array([validated[k]['spec98_pct'] for k in PRIMARY_KEYS])
    dismiss98 = np.array([validated[k]['dis98_pct'] for k in PRIMARY_KEYS])
    miss98 = np.array([validated[k]['miss98'] for k in PRIMARY_KEYS])
    conf = {DISPLAY_NAMES[k]: (validated[k]['tp'], validated[k]['fn'], validated[k]['fp'], validated[k]['tn']) for k in PRIMARY_KEYS}
    sens95 = np.array([validated[k]['sens95_pct'] for k in PRIMARY_KEYS])
    dismiss95 = np.array([validated[k]['dis95_pct'] for k in PRIMARY_KEYS])

    # RSNA OOF source estimates (N=2,382; 97 pos)
    rsna_eval = d_six['rsna_source_eval']
    for k in PRIMARY_KEYS:
        assert rsna_eval[k]['n_patients'] == 2382
        assert rsna_eval[k]['n_pos'] == 97
    rsna_sens = np.array([rsna_eval[k]['oof_pooled']['target_98_sens'] * 100.0 for k in PRIMARY_KEYS])
    rsna_auroc = np.array([rsna_eval[k]['auroc'] for k in PRIMARY_KEYS])

    # -------------------------------------------------------------------------
    # Figure 01 (Main): Study workflow & model strata + SHA-256 locking + post-hoc disclosure
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14.5, 8.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    boxes = [
        (0.03, 0.63, 0.28, 0.23,
         '1. SOURCE DATASET (RSNA)\n2,382 validation patients (97 pos)\n2-fold OOF training & calibration only\nSource-only 98% / 95% thresholds'),
        (0.36, 0.63, 0.28, 0.23,
         '2. PRIMARY MODEL STRATA\nStratum A (RSNA-supervised): CE-only,\nTRUST-style, DINOv2, ResNet-50\nStratum B (Pretrained): GMIC, NYU 4-view'),
        (0.69, 0.63, 0.28, 0.23,
         '3. SHA-256 PREDICTION LOCKING\nModel weights & target scores\nSHA-256 locked BEFORE outcome join\nNo target-side threshold tuning'),
        (0.03, 0.17, 0.28, 0.23,
         '4. PRIMARY EXTERNAL TEST (NLBS)\nCanadian population screening\n6,184 4-view exams (5,868 clusters)\n151 cancer-positive (149 clusters)'),
        (0.36, 0.17, 0.28, 0.23,
         '5. POST-HOC EXPANSION (DISCLOSED)\nExp 1: RSNA-fine-tuned GMIC & NYU\nExp 2: Category C pretrained (AUROC/AUPRC)\n(GLAM, End2End CBIS-DDSM)'),
        (0.69, 0.17, 0.28, 0.23,
         '6. EXTERNAL STRESS TESTS (Exp 3)\nDiagnostic: CMMD (N=826), LUMINA (N=468)\nTertiary oncology: IMDB r2 (N=223)\nLegacy film: MIAS (N=161) [Unpooled]'),
    ]
    for idx, (x, y, w, h, label) in enumerate(boxes):
        fc = '#f8fafc' if idx == 4 else 'white'
        ls = '--' if idx == 4 else '-'
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h,
            boxstyle='round,pad=0.012,rounding_size=0.018',
            facecolor=fc, edgecolor='#263238', linewidth=1.6, linestyle=ls,
        ))
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=9.8, linespacing=1.38)

    for a, b in [(0, 1), (1, 2), (3, 4), (4, 5)]:
        x, y, w, h, _ = boxes[a]
        X, Y, W, H, _ = boxes[b]
        ax.add_patch(FancyArrowPatch((x + w + 0.006, y + h / 2), (X - 0.006, Y + H / 2),
                                     arrowstyle='-|>', mutation_scale=15, lw=1.5, color='#263238'))
    # Locking (box 2) -> Primary External Test (box 3)
    ax.add_patch(FancyArrowPatch((0.83, 0.62), (0.17, 0.42),
                                 connectionstyle='arc3,rad=-0.10',
                                 arrowstyle='-|>', mutation_scale=15, lw=1.5, color='#263238'))
    ax.text(0.5, 0.51,
            'Target cancer labels are NEVER used for training, checkpoint selection, or threshold calibration',
            ha='center', va='center', fontsize=10, style='italic',
            bbox=dict(boxstyle='round,pad=0.35', fc='#fff8e1', ec='#ffe082'))
    ax.text(0.5, 0.95,
            'Study design: source-only calibration, SHA-256 prediction locking, and external evaluation',
            ha='center', va='center', fontsize=14.5, weight='bold')
    fig.tight_layout()
    fig.savefig(OUT_MAIN / 'Figure_01_Study_Workflow.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 02 (Main): NLBS cohort construction and unit definitions
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    flow = [
        (0.05, 0.75, 0.24, 0.13, 'NLBS DICOM images\n26,988 images'),
        (0.38, 0.75, 0.24, 0.13, 'Unique StudyInstanceUIDs\n6,359 studies'),
        (0.71, 0.75, 0.24, 0.13, 'Connected patient-like clusters\n5,942 clusters'),
        (0.38, 0.43, 0.24, 0.15, 'Matched four-view cohort\n6,184 examination units\n5,868 clusters'),
        (0.38, 0.12, 0.24, 0.15, 'Cancer-positive in primary cohort\n151 positive examinations\n149 positive clusters'),
    ]
    for x, y, w, h, label in flow:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.015',
                                    facecolor='white', edgecolor='#263238', linewidth=1.6))
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center', fontsize=10.5, linespacing=1.35)
    for a, b in [(0, 1), (1, 2)]:
        x, y, w, h, _ = flow[a]
        X, Y, W, H, _ = flow[b]
        ax.add_patch(FancyArrowPatch((x + w + 0.01, y + h / 2), (X - 0.01, Y + H / 2),
                                     arrowstyle='-|>', mutation_scale=15, lw=1.4, color='#263238'))
    for a, b in [(2, 3), (3, 4)]:
        x, y, w, h, _ = flow[a]
        X, Y, W, H, _ = flow[b]
        ax.add_patch(FancyArrowPatch((x + w / 2, y - 0.01), (X + W / 2, Y + H + 0.01),
                                     arrowstyle='-|>', mutation_scale=15, lw=1.4, color='#263238'))
    ax.text(0.05, 0.53,
            'Linkage audit context:\n5,997 original case folders\n385 folders with multiple StudyUIDs\n6,430 case-folder / StudyUID records\n71 StudyUIDs shared across folders',
            ha='left', va='center', fontsize=9.2,
            bbox=dict(boxstyle='round,pad=0.5', fc='#f5f7f8', ec='#b0bec5'))
    ax.text(0.5, 0.96, 'NLBS cohort construction: distinguish images, studies, examinations, and clusters',
            ha='center', va='center', fontsize=14, weight='bold')
    ax.text(0.5, 0.035, 'Counts represent different linkage units; the four-view examination count is not a patient count.',
            ha='center', va='center', fontsize=9, style='italic')
    fig.tight_layout()
    fig.savefig(OUT_MAIN / 'Figure_02_NLBS_Cohort_Units.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 03 (Main): Sensitivity vs Specificity (correct noncancer dismissal)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    size = 500 + (auroc - auroc.min()) / (auroc.max() - auroc.min()) * 700
    colors = ['#4c78a8', '#4c78a8', '#4c78a8', '#4c78a8', '#e07a28', '#e07a28']
    ax.scatter(spec98, sens98, s=size, c=colors, alpha=0.80, edgecolor='black', linewidth=0.7)
    label_offsets = {
        'NYU 4-view pretrained': (12, -3),
        'DINOv2 RSNA': (10, 10),
        'ResNet-50 RSNA': (10, -13),
        'GMIC pretrained': (12, -13),
        'CE-only': (10, 8),
        'TRUST-style': (10, 8),
    }
    for x, y, m in zip(spec98, sens98, models):
        ax.annotate(m, (x, y), xytext=label_offsets[m], textcoords='offset points', fontsize=8.8, ha='left', va='center')
    ax.axhline(98, color='#555555', linestyle='--', linewidth=1.2, label='98% sensitivity target')
    ax.set_xlabel('Correct noncancer dismissal (specificity = TN / 6,033, %)')
    ax.set_ylabel('Observed cancer sensitivity (TP / 151, %)')
    ax.set_title('Primary NLBS benchmark: sensitivity versus correct noncancer dismissal')
    ax.set_xlim(0, 46)
    ax.set_ylim(82, 102)
    handles = [
        Line2D([0], [0], color='#555555', linestyle='--', lw=1.2, label='98% sensitivity target'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#4c78a8', markersize=8, label='Stratum A: RSNA-supervised'),
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#e07a28', markersize=8, label='Stratum B: Original pretrained'),
    ]
    ax.legend(handles=handles, frameon=False, loc='lower right', fontsize=8.8)
    ax.text(0.02, 0.02, 'Bubble size encodes AUROC; x-axis is specificity (not overall dismissal).',
            transform=ax.transAxes, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_MAIN / 'Figure_03_Sensitivity_vs_Specificity.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 04 (Supplementary): Six confusion matrices
    # -------------------------------------------------------------------------
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, m in zip(axs.ravel(), models):
        tp, fn, fp, tn = conf[m]
        mat = np.array([[tp, fn], [fp, tn]])
        ax.imshow(mat, cmap='Blues')
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Retain', 'Dismiss'])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['Cancer', 'Noncancer'])
        ax.set_title(m, fontsize=10.5, weight='bold')
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f'{mat[i, j]:,}', ha='center', va='center', fontsize=10.5, weight='bold', color='black')
        ax.set_xlabel('Model decision')
        ax.set_ylabel('Reference label')
    fig.suptitle('NLBS confusion matrices at frozen RSNA 98% thresholds (N = 6,184; 151 positive)', fontsize=14, weight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_SUPP / 'Figure_04_Confusion_Matrices.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 05 (Main): Source-to-target descriptive comparison
    # -------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.5))
    y = np.arange(len(models))
    for i in range(len(models)):
        axs[0].plot([rsna_sens[i], sens98[i]], [i, i], color='#9aa0a6', linewidth=1.2, zorder=1)
        axs[0].scatter(rsna_sens[i], i, marker='o', s=42, color='#1f77b4', zorder=2)
        axs[0].scatter(sens98[i], i, marker='s', s=42, color='#e07a28', zorder=2)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(models)
    axs[0].invert_yaxis()
    axs[0].set_xlim(80, 101.5)
    axs[0].set_xlabel('Sensitivity (%)')
    axs[0].set_title('RSNA source OOF vs NLBS external sensitivity')
    for i in range(len(models)):
        axs[1].plot([rsna_auroc[i], auroc[i]], [i, i], color='#9aa0a6', linewidth=1.2, zorder=1)
        axs[1].scatter(rsna_auroc[i], i, marker='o', s=42, color='#1f77b4', zorder=2)
        axs[1].scatter(auroc[i], i, marker='s', s=42, color='#e07a28', zorder=2)
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([])
    axs[1].invert_yaxis()
    axs[1].set_xlim(0.58, 0.90)
    axs[1].set_xlabel('AUROC')
    axs[1].set_title('RSNA source OOF vs NLBS external AUROC')
    legend_handles = [
        Line2D([0], [0], marker='o', color='none', markerfacecolor='#1f77b4', label='RSNA source OOF (N=2,382; 97 pos)'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#e07a28', label='NLBS external (N=6,184; 151 pos)'),
    ]
    axs[1].legend(handles=legend_handles, frameon=False, fontsize=8.5, loc='lower right')
    fig.suptitle('Source-to-target performance comparison (descriptive)', fontsize=14, weight='bold')
    fig.text(0.5, 0.015, 'Source values are RSNA 2-fold out-of-fold estimates; target values are locked NLBS external results.',
             ha='center', fontsize=8.5)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(OUT_MAIN / 'Figure_05_Source_to_Target_Comparison.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure S2 (Supplementary): Training-regime comparison (renamed from Figure_06)
    # -------------------------------------------------------------------------
    gmic_orig = validated['gmic_pretrained']
    nyu_orig = validated['nyu_fourview_pretrained']
    abl = {
        'GMIC': {
            'AUROC': [gmic_orig['auroc'], val_gmic_ft['auroc']],
            'AUPRC': [gmic_orig['auprc'], val_gmic_ft['auprc']],
            'Sensitivity (%)': [gmic_orig['sens98_pct'], val_gmic_ft['sens98_pct']],
            'Specificity (%)': [gmic_orig['spec98_pct'], val_gmic_ft['spec98_pct']],
            'Dismissal (%)': [gmic_orig['dis98_pct'], val_gmic_ft['dis98_pct']],
            'Missed cancers': [gmic_orig['miss98'], val_gmic_ft['miss98']],
        },
        'NYU four-view': {
            'AUROC': [nyu_orig['auroc'], val_nyu_ft['auroc']],
            'AUPRC': [nyu_orig['auprc'], val_nyu_ft['auprc']],
            'Sensitivity (%)': [nyu_orig['sens98_pct'], val_nyu_ft['sens98_pct']],
            'Specificity (%)': [nyu_orig['spec98_pct'], val_nyu_ft['spec98_pct']],
            'Dismissal (%)': [nyu_orig['dis98_pct'], val_nyu_ft['dis98_pct']],
            'Missed cancers': [nyu_orig['miss98'], val_nyu_ft['miss98']],
        },
    }
    metrics = list(next(iter(abl.values())).keys())
    fig, axs = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, metric in zip(axs.ravel(), metrics):
        for arch, vals in abl.items():
            ax.plot([0, 1], vals[metric], '-o', linewidth=2, markersize=6, label=arch)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Original pretrained', 'RSNA fine-tuned (Exp 1)'], rotation=10)
        ax.set_title(metric, fontsize=10.5, weight='bold')
        ax.grid(axis='y', alpha=0.2)
    axs[0, 0].legend(frameon=False, fontsize=8.5)
    fig.suptitle('Within-architecture training-regime comparisons on NLBS (N = 6,184)', fontsize=14, weight='bold')
    fig.text(0.5, 0.012, 'Retrospective single-checkpoint Exp 1 comparisons; not controlled causal ablations.',
             ha='center', fontsize=8.5)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    fig.savefig(OUT_SUPP / 'Figure_S2_Training_Regime_Comparison.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 07 & 08 (Main): Cross-cohort heatmaps (screening vs diagnostic vs tertiary vs film)
    # -------------------------------------------------------------------------
    exp3_cols_keys = ['ce_b5', 'trust_b5', 'dinov2_rsna', 'resnet50_rsna', 'gmic_rsna_finetuned', 'nyu_fourview_rsna_finetuned']
    exp3_cols = [SHORT_HEATMAP_NAMES[k] for k in exp3_cols_keys]
    cohort_specs = [
        ('[Screening] NLBS (N=6,184)', d_exp3['datasets']['nlbs']['common_4view_cohort']['models'], 'triage_recall'),
        ('[Diagnostic] CMMD 4-view (N=826)', d_exp3['datasets']['cmmd']['common_4view_cohort']['models'], 'triage_recall'),
        ('[Diagnostic] LUMINA (N=468)', d_exp3['datasets']['lumina']['full_cohort_view_agnostic']['models'], 'triage_recall'),
        ('[Tertiary] IMDB strict r2 (N=223)', d_imdb['analyses']['analysis_a_r2_path']['models'], 'sensitivity'),
        ('[Legacy film] MIAS (N=161)', d_mias['datasets']['mias']['full_cohort_view_agnostic']['models'], 'triage_recall'),
    ]
    rows = [spec[0] for spec in cohort_specs]
    auc_mat = np.full((len(rows), len(exp3_cols_keys)), np.nan)
    sens_mat = np.full((len(rows), len(exp3_cols_keys)), np.nan)
    for i, (_, mdict, sens_key) in enumerate(cohort_specs):
        for j, mk in enumerate(exp3_cols_keys):
            if mk in mdict:
                auc_mat[i, j] = float(mdict[mk]['auroc'])
                sens_mat[i, j] = float(mdict[mk]['target_98'][sens_key]) * 100.0

    for fname, data, title, cmap_name, vmin, vmax, fmt, cbar in [
        ('Figure_07_Cross_Dataset_AUROC.png', auc_mat,
         'External-cohort discrimination (AUROC) — cohorts unpooled', 'viridis', 0.4, 0.9, '.3f', 'AUROC'),
        ('Figure_08_Cross_Dataset_Sensitivity.png', sens_mat,
         'Sensitivity at frozen RSNA 98% thresholds — cohorts unpooled', 'magma', 0, 100, '.1f', 'Sensitivity (%)'),
    ]:
        fig, ax = plt.subplots(figsize=(11.0, 6.4))
        cmap_obj = plt.get_cmap(cmap_name).copy()
        cmap_obj.set_bad(color='#eceff1')
        masked = np.ma.masked_invalid(data)
        im = ax.imshow(masked, aspect='auto', cmap=cmap_obj, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(exp3_cols)))
        ax.set_xticklabels(exp3_cols, rotation=25, ha='right')
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels(rows)
        # Separate screening (row 0), diagnostic (rows 1-2), tertiary (row 3), legacy film (row 4)
        for sep in (0.5, 2.5, 3.5):
            ax.axhline(sep, color='white', linewidth=2.2)
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                if np.isnan(v):
                    ax.text(j, i, 'N/A', ha='center', va='center', fontsize=9, color='#546e7a', style='italic')
                else:
                    txt_color = 'white' if v < (0.62 if cbar == 'AUROC' else 65) else 'black'
                    ax.text(j, i, format(v, fmt), ha='center', va='center', fontsize=9, color=txt_color)
        fig.colorbar(im, ax=ax, label=cbar)
        ax.set_title(title, fontsize=12.5, weight='bold')
        fig.tight_layout()
        fig.savefig(OUT_MAIN / fname, bbox_inches='tight')
        plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 09 (Supplementary): 95% vs 98% source threshold sensitivity & dismissal
    # -------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.3))
    y = np.arange(len(models))
    for i in range(len(models)):
        axs[0].plot([sens95[i], sens98[i]], [i, i], '-o', linewidth=2, markersize=5, color='#1f77b4')
        axs[1].plot([dismiss95[i], dismiss98[i]], [i, i], '-o', linewidth=2, markersize=5, color='#e07a28')
    for ax in axs:
        ax.set_yticks(y)
        ax.set_yticklabels(models)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=0.2)
    axs[0].set_xlabel('Observed sensitivity (%)')
    axs[0].set_title('Sensitivity: 95% vs 98% source targets')
    axs[1].set_xlabel('Overall dismissal rate (%)')
    axs[1].set_title('Dismissal: 95% vs 98% source targets')
    axs[1].set_yticklabels([])
    fig.suptitle('Secondary operating-point comparison on NLBS (N = 6,184)', fontsize=14, weight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_SUPP / 'Figure_09_Threshold_Comparison.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 10 (Main): AUROC forest plot with verified 95% CIs
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    y = np.arange(len(models))
    lo = auroc - auroc_ci[:, 0]
    hi = auroc_ci[:, 1] - auroc
    ax.errorbar(auroc, y, xerr=np.vstack([lo, hi]), fmt='o', capsize=4, linewidth=1.6, color='#1f5a85')
    for i in range(len(models)):
        ax.text(auroc_ci[i, 1] + 0.008, i, f'{auroc[i]:.3f} [{auroc_ci[i, 0]:.3f}, {auroc_ci[i, 1]:.3f}]',
                va='center', fontsize=8.5)
    ax.axvline(0.5, color='#777777', linestyle='--', linewidth=1, label='Chance reference (0.50)')
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 1.03)
    ax.set_xlabel('AUROC (95% bootstrap confidence interval)')
    ax.set_title('NLBS discrimination with 95% confidence intervals (N = 6,184)', weight='bold')
    ax.legend(frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig(OUT_MAIN / 'Figure_10_AUROC_Forest.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 11 (Main): Dismissal decomposition (TN vs FN)
    # -------------------------------------------------------------------------
    TN = np.array([conf[m][3] for m in models])
    FN = np.array([conf[m][1] for m in models])
    fig, ax = plt.subplots(figsize=(10, 6.2))
    y = np.arange(len(models))
    ax.barh(y, TN, label='Correctly dismissed noncancer examinations (TN)', color='#4c78a8')
    ax.barh(y, FN, left=TN, label='Cancer examinations dismissed (FN)', color='#d95f5f')
    ax.set_yticks(y)
    ax.set_yticklabels(models)
    ax.invert_yaxis()
    for i, (tn, fn) in enumerate(zip(TN, FN)):
        ax.text(tn + fn + 35, i, f'{tn + fn:,} (TN={tn:,}, FN={fn})', va='center', fontsize=8.5)
    ax.set_xlim(0, max(TN + FN) * 1.25)
    ax.set_xlabel('Number of examinations below the frozen RSNA 98% threshold')
    ax.set_title('What each model dismisses at the frozen RSNA 98% threshold', weight='bold')
    ax.legend(frameon=False, loc='lower right', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_MAIN / 'Figure_11_Dismissal_Decomposition.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 12 (Supplementary): Exp 2 original pretrained discrimination only (Category C)
    # -------------------------------------------------------------------------
    exp2_keys = ['gmic_pretrained', 'glam_pretrained', 'nyu_fourview_pretrained', 'end2end_cbis_ddsm']
    exp2_models_dict = d_exp2['nlbs_common_4view_primary']['models']
    pre_models = [DISPLAY_NAMES[k] for k in exp2_keys]
    pre_auc = np.array([float(exp2_models_dict[k]['auroc']) for k in exp2_keys])
    pre_auprc = np.array([float(exp2_models_dict[k]['auprc']) for k in exp2_keys])
    for k in exp2_keys:
        assert exp2_models_dict[k]['threshold_category'] == 'C'

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
    y = np.arange(len(pre_models))
    axs[0].barh(y, pre_auc, color='#4c78a8')
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(pre_models)
    axs[0].invert_yaxis()
    axs[0].set_xlim(0, 1)
    axs[0].set_xlabel('AUROC')
    axs[0].set_title('AUROC')
    axs[1].barh(y, pre_auprc, color='#f28e2b')
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([])
    axs[1].invert_yaxis()
    axs[1].set_xlim(0, 0.42)
    axs[1].set_xlabel('AUPRC')
    axs[1].set_title('AUPRC')
    for i, (a, p) in enumerate(zip(pre_auc, pre_auprc)):
        axs[0].text(a + 0.015, i, f'{a:.3f}', va='center', fontsize=8.5)
        axs[1].text(p + 0.008, i, f'{p:.3f}', va='center', fontsize=8.5)
    fig.suptitle('Original pretrained models on NLBS (Experiment 2, Category C)', fontsize=13, weight='bold')
    fig.text(0.5, 0.01, 'No RSNA fine-tuning and no target-derived threshold; thresholded metrics are intentionally omitted.',
             ha='center', fontsize=8)
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(OUT_SUPP / 'Figure_12_Original_Pretrained_Models.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure S5 (Supplementary, NEW): Missed-cancer overlap at frozen 98% target
    # -------------------------------------------------------------------------
    mco = nlbs_primary['missed_cancer_overlap']
    assert mco['n_pos'] == 151
    t98_mco = mco['target_98']
    jacc = t98_mco['pairwise_jaccard']
    missed_cnts = t98_mco['missed_counts']
    j_mat = np.array([[float(jacc[a][b]) for b in PRIMARY_KEYS] for a in PRIMARY_KEYS])
    m_labels = [f"{SHORT_HEATMAP_NAMES.get(k, DISPLAY_NAMES[k])} (missed={missed_cnts[k]})" for k in PRIMARY_KEYS]

    patterns = {k: v for k, v in t98_mco['upset_patterns'].items() if k != 'NONE_MISSED'}
    none_missed = int(t98_mco['upset_patterns']['NONE_MISSED'])
    assert none_missed + sum(patterns.values()) == 151, 'Missed cancer overlap patterns do not sum to 151'
    sorted_pats = sorted(patterns.items(), key=lambda kv: (-kv[1], kv[0]))
    pat_labels = [p.replace('_rsna', '').replace('_pretrained', '').replace('_b5', '').replace('|', ' + ') for p, _ in sorted_pats]
    pat_vals = [v for _, v in sorted_pats]

    fig, axs = plt.subplots(1, 2, figsize=(13.5, 6.0))
    im = axs[0].imshow(j_mat, cmap='YlOrRd', vmin=0, vmax=1)
    axs[0].set_xticks(np.arange(len(PRIMARY_KEYS)))
    axs[0].set_xticklabels([DISPLAY_NAMES[k] for k in PRIMARY_KEYS], rotation=30, ha='right', fontsize=8.5)
    axs[0].set_yticks(np.arange(len(PRIMARY_KEYS)))
    axs[0].set_yticklabels(m_labels, fontsize=8.5)
    for i in range(len(PRIMARY_KEYS)):
        for j in range(len(PRIMARY_KEYS)):
            v = j_mat[i, j]
            axs[0].text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=8.5,
                        color='white' if v > 0.55 else 'black')
    fig.colorbar(im, ax=axs[0], fraction=0.046, pad=0.04, label='Pairwise Jaccard similarity')
    axs[0].set_title('Pairwise Jaccard overlap of missed cancers', fontsize=11, weight='bold')

    yp = np.arange(len(pat_labels))
    axs[1].barh(yp, pat_vals, color='#d95f5f')
    axs[1].set_yticks(yp)
    axs[1].set_yticklabels(pat_labels, fontsize=8.8)
    axs[1].invert_yaxis()
    for i, v in enumerate(pat_vals):
        axs[1].text(v + 0.25, i, str(v), va='center', fontsize=8.8)
    axs[1].set_xlim(0, max(pat_vals) + 2.5)
    axs[1].set_xlabel('Number of missed cancer examinations')
    axs[1].set_title(f'Missed-cancer intersection patterns ({none_missed}/151 missed by none)',
                     fontsize=11, weight='bold')
    fig.suptitle('NLBS missed-cancer overlap at frozen RSNA 98% thresholds (N = 151 cancers)',
                 fontsize=13.5, weight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_SUPP / 'Figure_S5_Missed_Cancer_Overlap.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure S6 (Supplementary, NEW): Score shift & KS diagnostics (NLBS vs RSNA)
    # -------------------------------------------------------------------------
    svd = d_six['shift_vs_discrimination']
    neg_shift = np.array([float(svd[k]['neg_median_shift']) for k in PRIMARY_KEYS])
    pos_shift = np.array([float(svd[k]['pos_median_shift']) for k in PRIMARY_KEYS])
    ks_neg = np.array([float(svd[k]['ks_neg_stat']) for k in PRIMARY_KEYS])
    ks_pos = np.array([float(svd[k]['ks_pos_stat']) for k in PRIMARY_KEYS])

    fig, axs = plt.subplots(1, 2, figsize=(13.0, 6.0))
    y = np.arange(len(models))
    h = 0.36
    axs[0].barh(y - h / 2, neg_shift, height=h, color='#4c78a8', label='Noncancer median shift')
    axs[0].barh(y + h / 2, pos_shift, height=h, color='#e07a28', label='Cancer median shift')
    axs[0].axvline(0.0, color='#555555', linestyle='--', linewidth=1)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(models)
    axs[0].invert_yaxis()
    axs[0].set_xlabel('Median score shift (NLBS minus RSNA)')
    axs[0].set_title('Class-wise median score shift', fontsize=11, weight='bold')
    axs[0].legend(frameon=False, fontsize=8.5, loc='lower left')

    axs[1].barh(y - h / 2, ks_neg, height=h, color='#4c78a8', label='Noncancer KS statistic')
    axs[1].barh(y + h / 2, ks_pos, height=h, color='#e07a28', label='Cancer KS statistic')
    axs[1].set_yticks(y)
    axs[1].set_yticklabels([])
    axs[1].invert_yaxis()
    axs[1].set_xlim(0, 0.70)
    axs[1].set_xlabel('Two-sample Kolmogorov-Smirnov statistic')
    axs[1].set_title('Distribution shift magnitude (KS)', fontsize=11, weight='bold')
    axs[1].legend(frameon=False, fontsize=8.5, loc='lower right')

    fig.suptitle('Score distribution shift diagnostics: NLBS external vs RSNA source OOF',
                 fontsize=13.5, weight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_SUPP / 'Figure_S6_Score_Shift_Diagnostics.png', bbox_inches='tight')
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Regenerate all 4 audited CSVs in paper1_bundle_sources/Data/
    # -------------------------------------------------------------------------
    with (OUT_DATA / 'primary_nlbs_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow([
            'model', 'AUROC', 'AUROC_CI_low', 'AUROC_CI_high', 'AUPRC',
            'sensitivity_98_pct', 'specificity_98_pct', 'overall_dismissal_98_pct',
            'missed_cancers_98', 'TP', 'FN', 'FP', 'TN',
            'sensitivity_95_pct', 'overall_dismissal_95_pct',
        ])
        for k in PRIMARY_KEYS:
            v = validated[k]
            w.writerow([
                DISPLAY_NAMES[k], round(v['auroc'], 4), round(v['ci_low'], 4), round(v['ci_high'], 4),
                round(v['auprc'], 4), round(v['sens98_pct'], 2), round(v['spec98_pct'], 2),
                round(v['dis98_pct'], 2), v['miss98'], v['tp'], v['fn'], v['fp'], v['tn'],
                round(v['sens95_pct'], 2), round(v['dis95_pct'], 2),
            ])

    with (OUT_DATA / 'cross_dataset_metrics.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['cohort', 'metric', 'model', 'value'])
        cohort_csv_names = [
            'NLBS screening', 'CMMD diagnostic', 'LUMINA diagnostic', 'IMDB strict r2', 'MIAS legacy film',
        ]
        for i, cname in enumerate(cohort_csv_names):
            for j, mname in enumerate(exp3_cols):
                val = auc_mat[i, j]
                w.writerow([cname, 'AUROC', mname, '' if np.isnan(val) else round(float(val), 4)])
            for j, mname in enumerate(exp3_cols):
                val = sens_mat[i, j]
                w.writerow([cname, 'Sensitivity_at_RSNA_98_pct', mname, '' if np.isnan(val) else round(float(val), 2)])

    with (OUT_DATA / 'training_regime_comparison.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['architecture', 'regime', 'AUROC', 'AUPRC', 'sensitivity_pct', 'specificity_pct', 'dismissal_pct', 'missed_cancers'])
        for arch, orig_v, ft_v in [
            ('GMIC', gmic_orig, val_gmic_ft),
            ('NYU four-view', nyu_orig, val_nyu_ft),
        ]:
            for reg, v in [('Original pretrained', orig_v), ('RSNA fine-tuned', ft_v)]:
                w.writerow([
                    arch, reg, round(v['auroc'], 4), round(v['auprc'], 4),
                    round(v['sens98_pct'], 2), round(v['spec98_pct'], 2),
                    round(v['dis98_pct'], 2), v['miss98'],
                ])

    with (OUT_DATA / 'original_pretrained_experiment2.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['model', 'AUROC', 'AUPRC', 'thresholded_metrics_available'])
        for k, a, p in zip(exp2_keys, pre_auc, pre_auprc):
            w.writerow([DISPLAY_NAMES[k], round(float(a), 4), round(float(p), 4), 'No'])

    # -------------------------------------------------------------------------
    # Write Data/figure_provenance.json
    # -------------------------------------------------------------------------
    sources = [SRC_SIX, SRC_EXP1_GMIC, SRC_EXP1_NYU, SRC_EXP2, SRC_EXP3, SRC_IMDB, SRC_MIAS]
    provenance = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'generator_script': 'paper1_bundle_sources/generate_figures.py',
        'validation_checks': {
            'primary_nlbs_n_units': 6184,
            'primary_nlbs_n_clusters': 5868,
            'primary_nlbs_n_positive': 151,
            'confusion_matrix_sum_verified': True,
            'sensitivity_specificity_dismissal_verified': True,
            'bootstrap_95ci_bounds_verified': True,
            'exp1_vs_exp3_nlbs_cross_checked': True,
            'missed_cancer_overlap_sum_verified': True,
        },
        'source_reports': [
            {
                'path': str(p.relative_to(ROOT)).replace('\\', '/'),
                'sha256': sha256_file(p),
                'schema_version': (
                    load_json(p).get('schema_version')
                    or load_json(p).get('study_id')
                ),
            }
            for p in sources
        ],
    }
    with (OUT_DATA / 'figure_provenance.json').open('w', encoding='utf-8') as f:
        json.dump(provenance, f, indent=2)

    n_main = len(list(OUT_MAIN.glob('Figure_*.png')))
    n_supp = len(list(OUT_SUPP.glob('Figure_*.png')))
    print(f'Generated {n_main} Main figures, {n_supp} Supplementary figures, and 4 CSVs + figure_provenance.json in {OUT_DATA}')


if __name__ == '__main__':
    main()
