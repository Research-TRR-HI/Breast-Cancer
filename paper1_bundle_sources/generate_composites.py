"""Reproducibly build composite manuscript figures and internal contact sheet.

Reads generated single-panel PNGs from ``Figures/Main/`` and
``Figures/Supplementary/`` and produces:
  - ``Figures/Main/Figure_01_Study_Design_and_Cohort_Flow_Composite.png``
  - ``Figures/Main/Figure_06_Cross_Cohort_Heatmaps_Composite.png``
  - ``Figures/Internal/Figure_Contact_Sheet.png``
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

BUNDLE = Path(__file__).resolve().parent
OUT_MAIN = BUNDLE / 'Figures' / 'Main'
OUT_SUPP = BUNDLE / 'Figures' / 'Supplementary'
OUT_INT = BUNDLE / 'Figures' / 'Internal'

OUT_MAIN.mkdir(parents=True, exist_ok=True)
OUT_INT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'figure.dpi': 150,
    'savefig.dpi': 300,
})


def make_two_panel_composite(
    left_path: Path,
    right_path: Path,
    out_path: Path,
    suptitle: str,
    panel_a_label: str = 'A',
    panel_b_label: str = 'B',
) -> None:
    if not left_path.exists():
        raise FileNotFoundError(f'Missing left panel: {left_path}')
    if not right_path.exists():
        raise FileNotFoundError(f'Missing right panel: {right_path}')

    img_a = mpimg.imread(left_path)
    img_b = mpimg.imread(right_path)

    fig, axs = plt.subplots(1, 2, figsize=(20, 7.6), gridspec_kw={'wspace': 0.04})
    for ax, img, label in zip(axs, (img_a, img_b), (panel_a_label, panel_b_label)):
        ax.imshow(img)
        ax.axis('off')
        ax.text(0.01, 0.98, label, transform=ax.transAxes, fontsize=18, fontweight='bold',
                va='top', ha='left', bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#263238', lw=1.2))

    fig.suptitle(suptitle, fontsize=16, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def make_contact_sheet(out_path: Path) -> None:
    main_figs = sorted(
        p for p in OUT_MAIN.glob('Figure_*.png')
        if not p.name.endswith('_Composite.png')
    )
    supp_figs = sorted(OUT_SUPP.glob('Figure_*.png'))
    all_figs = [('Main', p) for p in main_figs] + [('Supp', p) for p in supp_figs]
    if not all_figs:
        raise RuntimeError('No figures found to build contact sheet.')

    ncols = 3
    nrows = math.ceil(len(all_figs) / ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(18, 4.6 * nrows))
    axs_flat = axs.ravel() if hasattr(axs, 'ravel') else [axs]

    for ax, (group, path) in zip(axs_flat, all_figs):
        ax.imshow(mpimg.imread(path))
        ax.axis('off')
        ax.set_title(f'[{group}] {path.name}', fontsize=9.5, fontweight='bold', pad=4)

    for ax in axs_flat[len(all_figs):]:
        ax.axis('off')

    fig.suptitle('Paper 1 Internal Figure Contact Sheet (Main & Supplementary)',
                 fontsize=15, fontweight='bold', y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, bbox_inches='tight', dpi=200)
    plt.close(fig)


def main() -> None:
    make_two_panel_composite(
        OUT_MAIN / 'Figure_01_Study_Workflow.png',
        OUT_MAIN / 'Figure_02_NLBS_Cohort_Units.png',
        OUT_MAIN / 'Figure_01_Study_Design_and_Cohort_Flow_Composite.png',
        'Study design, source-only calibration, and NLBS cohort construction',
    )
    make_two_panel_composite(
        OUT_MAIN / 'Figure_07_Cross_Dataset_AUROC.png',
        OUT_MAIN / 'Figure_08_Cross_Dataset_Sensitivity.png',
        OUT_MAIN / 'Figure_06_Cross_Cohort_Heatmaps_Composite.png',
        'External-cohort stress tests: discrimination and sensitivity at frozen RSNA 98% thresholds',
    )
    make_contact_sheet(OUT_INT / 'Figure_Contact_Sheet.png')
    print('Built 2 Main composites and Internal/Figure_Contact_Sheet.png')


if __name__ == '__main__':
    main()
