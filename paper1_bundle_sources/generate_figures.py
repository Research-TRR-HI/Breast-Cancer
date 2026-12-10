from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent / 'Figures'
OUT.mkdir(parents=True, exist_ok=True)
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

models = ['CE-only', 'TRUST-style', 'DINOv2 RSNA', 'ResNet-50 RSNA', 'GMIC pretrained', 'NYU 4-view pretrained']
auroc = np.array([0.7089, 0.7040, 0.6299, 0.6452, 0.8541, 0.7925])
auroc_ci = np.array([[0.6668, 0.7463], [0.6617, 0.7423], [0.5861, 0.6710], [0.5935, 0.6941], [0.8187, 0.8874], [0.7551, 0.8280]])
auprc = np.array([0.0548, 0.0539, 0.0425, 0.1039, 0.3437, 0.1490])
sens98 = np.array([90.07, 84.77, 98.01, 97.35, 97.35, 100.00])
spec98 = np.array([31.00, 40.18, 9.86, 5.42, 24.81, 1.99])
dismiss98 = np.array([30.48, 39.57, 9.67, 5.35, 24.27, 1.94])
miss98 = np.array([15, 23, 3, 4, 4, 0])
# Confusion matrix cells: TP, FN, FP, TN. Rows are reference class; columns are retain, dismiss.
conf = {
    'CE-only': (136, 15, 4163, 1870),
    'TRUST-style': (128, 23, 3609, 2424),
    'DINOv2 RSNA': (148, 3, 5438, 595),
    'ResNet-50 RSNA': (147, 4, 5706, 327),
    'GMIC pretrained': (147, 4, 4536, 1497),
    'NYU 4-view pretrained': (151, 0, 5913, 120),
}
# Secondary 95% source threshold results.
sens95 = np.array([80.13, 80.79, 94.04, 84.77, 93.38, 99.34])
dismiss95 = np.array([49.66, 49.29, 17.43, 19.78, 38.47, 15.60])
# RSNA OOF source estimates versus NLBS target values in dossier.
rsna_sens = np.array([98.97, 98.97, 96.91, 97.94, 98.97, 96.91])
rsna_auroc = np.array([0.7428, 0.7442, 0.6302, 0.6580, 0.8301, 0.7721])

# Figure 1: study workflow (programmatically drawn, no AI-generated text).
fig, ax = plt.subplots(figsize=(14, 7.6))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
boxes = [
    (0.035, 0.65, 0.27, 0.21, 'SOURCE DATASET\nRSNA screening mammography\nTraining and calibration only'),
    (0.365, 0.65, 0.27, 0.21, 'MODEL CONFIGURATIONS\nCE-only, TRUST-style, DINOv2,\nResNet-50, GMIC, NYU four-view'),
    (0.695, 0.65, 0.27, 0.21, 'SOURCE THRESHOLDS\nPrimary: 98% sensitivity target\nSecondary: 95% sensitivity target'),
    (0.035, 0.18, 0.27, 0.21, 'PREDICTION LOCKING\nHash-verified model outputs\nBefore target outcome joining'),
    (0.365, 0.18, 0.27, 0.21, 'PRIMARY EXTERNAL TEST\nNLBS Canada screening cohort\n6,184 examinations; 151 positive'),
    (0.695, 0.18, 0.27, 0.21, 'SECONDARY EXTERNAL TESTS\nCMMD, LUMINA, IMDB, MIAS\nDiagnostic and legacy-film cohorts'),
]
for x, y, w, h, label in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.018', facecolor='white', edgecolor='#263238', linewidth=1.7))
    ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=10.5, linespacing=1.4)
for a, b in [(0,1),(1,2),(3,4),(4,5)]:
    x,y,w,h,_ = boxes[a]; X,Y,W,H,_ = boxes[b]
    ax.add_patch(FancyArrowPatch((x+w+0.005,y+h/2),(X-0.005,Y+H/2),arrowstyle='-|>',mutation_scale=15,lw=1.5,color='#263238'))
# Source calibration feeds frozen threshold into the target test; locking precedes outcome join.
ax.add_patch(FancyArrowPatch((0.83,0.64),(0.52,0.42),connectionstyle='arc3,rad=-0.12',arrowstyle='-|>',mutation_scale=15,lw=1.5,color='#263238'))
ax.add_patch(FancyArrowPatch((0.17,0.64),(0.17,0.42),arrowstyle='-|>',mutation_scale=15,lw=1.5,color='#263238'))
ax.text(0.5, 0.51, 'Target cancer labels are not used for training, model selection, or threshold calibration', ha='center', va='center', fontsize=10, style='italic')
ax.text(0.5, 0.96, 'Study design: source-only threshold selection and external evaluation', ha='center', va='center', fontsize=15, weight='bold')
fig.tight_layout(); fig.savefig(OUT/'Figure_01_Study_Workflow.png', bbox_inches='tight'); plt.close(fig)

# Figure 2: NLBS cohort construction and unit definitions.
fig, ax = plt.subplots(figsize=(13, 7.4))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
flow = [
    (0.05,0.75,0.24,0.13,'NLBS DICOM images\n26,988 images'),
    (0.38,0.75,0.24,0.13,'Unique StudyInstanceUIDs\n6,359 studies'),
    (0.71,0.75,0.24,0.13,'Connected patient-like clusters\n5,942 clusters'),
    (0.38,0.43,0.24,0.15,'Matched four-view cohort\n6,184 examination units\n5,868 clusters'),
    (0.38,0.12,0.24,0.15,'Cancer-positive in primary cohort\n151 positive examinations\n149 positive clusters'),
]
for x,y,w,h,label in flow:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.015',facecolor='white',edgecolor='#263238',linewidth=1.6))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=10.5,linespacing=1.35)
for a,b in [(0,1),(1,2)]:
    x,y,w,h,_=flow[a]; X,Y,W,H,_=flow[b]
    ax.add_patch(FancyArrowPatch((x+w+0.01,y+h/2),(X-0.01,Y+H/2),arrowstyle='-|>',mutation_scale=15,lw=1.4,color='#263238'))
# Vertical progression from linked clusters to four-view eligibility and then outcomes.
for a,b in [(2,3),(3,4)]:
    x,y,w,h,_=flow[a]; X,Y,W,H,_=flow[b]
    ax.add_patch(FancyArrowPatch((x+w/2,y-0.01),(X+W/2,Y+H+0.01),arrowstyle='-|>',mutation_scale=15,lw=1.4,color='#263238'))
ax.text(0.05,0.53,'Linkage audit context:\n5,997 original case folders\n385 folders with multiple StudyUIDs\n6,430 case-folder / StudyUID records\n71 StudyUIDs shared across folders',ha='left',va='center',fontsize=9.2,bbox=dict(boxstyle='round,pad=0.5',fc='#f5f7f8',ec='#b0bec5'))
ax.text(0.5,0.96,'NLBS cohort construction: distinguish images, studies, examinations, and clusters',ha='center',va='center',fontsize=14,weight='bold')
ax.text(0.5,0.035,'Counts represent different linkage units; the four-view examination count is not a patient count.',ha='center',va='center',fontsize=9,style='italic')
fig.tight_layout(); fig.savefig(OUT/'Figure_02_NLBS_Cohort_Units.png',bbox_inches='tight'); plt.close(fig)

# Figure 3: primary clinical operating-point trade-off: sensitivity vs correct noncancer dismissal (specificity).
fig, ax = plt.subplots(figsize=(9.5, 7.2))
size = 500 + (auroc - auroc.min())/(auroc.max()-auroc.min())*700
ax.scatter(spec98, sens98, s=size, alpha=0.78, edgecolor='black', linewidth=0.6)
label_offsets = {
    'NYU 4-view pretrained': (12, -3),
    'DINOv2 RSNA': (10, 10),
    'ResNet-50 RSNA': (10, -13),
    'GMIC pretrained': (12, -13),
    'CE-only': (10, 8),
    'TRUST-style': (10, 8),
}
for x,y,m in zip(spec98,sens98,models):
    ax.annotate(m,(x,y),xytext=label_offsets[m],textcoords='offset points',fontsize=8.7,ha='left',va='center')
ax.axhline(98,color='#555555',linestyle='--',linewidth=1.2,label='98% sensitivity target')
ax.set_xlabel('Correct noncancer dismissal (specificity, %)')
ax.set_ylabel('Observed cancer sensitivity (%)')
ax.set_title('Primary NLBS benchmark: sensitivity versus correct noncancer dismissal')
ax.set_xlim(0,46); ax.set_ylim(82,102)
ax.legend(frameon=False,loc='lower right')
ax.text(0.02,0.02,'Bubble size encodes AUROC; larger bubbles indicate higher AUROC.',transform=ax.transAxes,fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT/'Figure_03_Sensitivity_vs_Specificity.png',bbox_inches='tight'); plt.close(fig)

# Figure 4: six confusion matrices.
fig, axs = plt.subplots(2,3,figsize=(13,8.5))
for ax,m in zip(axs.ravel(),models):
    tp,fn,fp,tn = conf[m]
    mat=np.array([[tp,fn],[fp,tn]])
    ax.imshow(mat,cmap='Blues')
    ax.set_xticks([0,1]); ax.set_xticklabels(['Retain','Dismiss'])
    ax.set_yticks([0,1]); ax.set_yticklabels(['Cancer','Noncancer'])
    ax.set_title(m,fontsize=10.5,weight='bold')
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f'{mat[i,j]:,}',ha='center',va='center',fontsize=10.5,weight='bold',color='black')
    ax.set_xlabel('Model decision')
    ax.set_ylabel('Reference label')
fig.suptitle('NLBS confusion matrices at frozen RSNA 98% thresholds',fontsize=14,weight='bold')
fig.tight_layout(rect=[0,0,1,0.95]); fig.savefig(OUT/'Figure_04_Confusion_Matrices.png',bbox_inches='tight'); plt.close(fig)

# Figure 5: source OOF vs external target point estimates; descriptive comparison only.
fig, axs = plt.subplots(1,2,figsize=(13,6.5))
y=np.arange(len(models))
for i,m in enumerate(models):
    axs[0].plot([rsna_sens[i],sens98[i]],[i,i],color='#9aa0a6',linewidth=1.2,zorder=1)
    axs[0].scatter(rsna_sens[i],i,marker='o',s=34,color='#1f77b4',zorder=2)
    axs[0].scatter(sens98[i],i,marker='s',s=34,color='#e07a28',zorder=2)
axs[0].set_yticks(y); axs[0].set_yticklabels(models); axs[0].invert_yaxis(); axs[0].set_xlim(80,101)
axs[0].set_xlabel('Sensitivity (%)'); axs[0].set_title('Source OOF vs NLBS sensitivity')
for i,m in enumerate(models):
    axs[1].plot([rsna_auroc[i],auroc[i]],[i,i],color='#9aa0a6',linewidth=1.2,zorder=1)
    axs[1].scatter(rsna_auroc[i],i,marker='o',s=34,color='#1f77b4',zorder=2)
    axs[1].scatter(auroc[i],i,marker='s',s=34,color='#e07a28',zorder=2)
axs[1].set_yticks(y); axs[1].set_yticklabels([]); axs[1].invert_yaxis(); axs[1].set_xlim(0.58,0.90)
axs[1].set_xlabel('AUROC'); axs[1].set_title('Source OOF vs NLBS AUROC')
from matplotlib.lines import Line2D
legend_handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor='#1f77b4',label='RSNA source OOF'),Line2D([0],[0],marker='s',color='none',markerfacecolor='#e07a28',label='NLBS external')]
axs[1].legend(handles=legend_handles,frameon=False,fontsize=8,loc='lower right')
fig.suptitle('Source-to-target performance comparison (descriptive)',fontsize=14,weight='bold')
fig.text(0.5,0.015,'Source values are RSNA out-of-fold estimates; target values are NLBS external results.',ha='center',fontsize=8.5)
fig.tight_layout(rect=[0,0.04,1,0.94]); fig.savefig(OUT/'Figure_05_Source_to_Target_Comparison.png',bbox_inches='tight'); plt.close(fig)

# Figure 6: within-architecture training-regime comparison. These are not causal ablations.
abl = {
    'GMIC': {'AUROC':[0.8541,0.8624], 'AUPRC':[0.3437,0.3345], 'Sensitivity (%)':[97.35,96.03], 'Specificity (%)':[24.81,33.88], 'Dismissal (%)':[24.27,33.15], 'Missed cancers':[4,6]},
    'NYU four-view': {'AUROC':[0.7925,0.7846], 'AUPRC':[0.1490,0.1599], 'Sensitivity (%)':[100.00,96.69], 'Specificity (%)':[1.99,14.97], 'Dismissal (%)':[1.94,14.68], 'Missed cancers':[0,5]},
}
metrics=list(next(iter(abl.values())).keys())
fig,axs=plt.subplots(2,3,figsize=(13,8.5))
for ax,metric in zip(axs.ravel(),metrics):
    for arch,vals in abl.items():
        ax.plot([0,1],vals[metric],'-o',linewidth=2,markersize=6,label=arch)
    ax.set_xticks([0,1]); ax.set_xticklabels(['Original pretrained','RSNA fine-tuned'],rotation=10)
    ax.set_title(metric,fontsize=10.5,weight='bold')
    ax.grid(axis='y',alpha=0.2)
axs[0,0].legend(frameon=False,fontsize=8)
fig.suptitle('Within-architecture training-regime comparisons on NLBS',fontsize=14,weight='bold')
fig.text(0.5,0.012,'Retrospective single-checkpoint comparisons; not controlled causal ablations.',ha='center',fontsize=8.5)
fig.tight_layout(rect=[0,0.04,1,0.94]); fig.savefig(OUT/'Figure_06_Training_Regime_Comparison.png',bbox_inches='tight'); plt.close(fig)

# Figure 7/8: Exp 1 common-RSNA-supervision external-cohort heatmaps only.
cols=['CE','TRUST-style','DINOv2','ResNet-50','GMIC RSNA-ft','NYU RSNA-ft']
rows=['NLBS screening','CMMD diagnostic','LUMINA diagnostic','IMDB strict r2','MIAS legacy film']
auc=np.array([
 [0.7089,0.7040,0.6299,0.6452,0.8624,0.7846],
 [0.6414,0.6474,0.6567,0.4741,0.7059,0.7137],
 [0.6693,0.6708,0.5730,0.5753,0.7426,np.nan],
 [0.5061,0.5040,0.5204,0.5632,0.5109,0.5576],
 [0.5258,0.5319,0.5567,0.4486,0.5453,np.nan],
])
sens=np.array([
 [90.07,84.77,98.01,97.35,96.03,96.69],
 [48.76,45.36,70.98,99.35,96.86,92.94],
 [95.87,94.04,92.20,89.91,93.58,np.nan],
 [91.15,88.54,98.96,98.44,96.35,99.48],
 [94.23,86.54,7.69,65.38,15.38,np.nan],
])
for fname,data,title,cmap,vmin,vmax,fmt,cbar in [
 ('Figure_07_Cross_Dataset_AUROC.png',auc,'External-cohort discrimination (AUROC)','viridis',0.4,0.9,'.3f','AUROC'),
 ('Figure_08_Cross_Dataset_Sensitivity.png',sens,'Sensitivity at frozen RSNA 98% thresholds','magma',0,100,'.1f','Sensitivity (%)')]:
    fig,ax=plt.subplots(figsize=(10.5,6.2))
    masked=np.ma.masked_invalid(data)
    im=ax.imshow(masked,aspect='auto',cmap=cmap,vmin=vmin,vmax=vmax)
    ax.set_xticks(np.arange(len(cols))); ax.set_xticklabels(cols,rotation=25,ha='right')
    ax.set_yticks(np.arange(len(rows))); ax.set_yticklabels(rows)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v=data[i,j]
            label='-' if np.isnan(v) else format(v,fmt)
            ax.text(j,i,label,ha='center',va='center',fontsize=9,color='white' if not np.isnan(v) and ((v < (0.62 if cbar=='AUROC' else 65))) else 'black')
    fig.colorbar(im,ax=ax,label=cbar)
    ax.set_title(title,fontsize=13,weight='bold')
    fig.tight_layout(); fig.savefig(OUT/fname,bbox_inches='tight'); plt.close(fig)

# Figure 9: 95% vs 98% threshold sensitivity and dismissal.
fig,axs=plt.subplots(1,2,figsize=(13,6.3))
y=np.arange(len(models))
for i,m in enumerate(models):
    axs[0].plot([sens95[i],sens98[i]],[i,i],'-o',linewidth=2,markersize=5)
    axs[1].plot([dismiss95[i],dismiss98[i]],[i,i],'-o',linewidth=2,markersize=5)
for ax in axs:
    ax.set_yticks(y); ax.set_yticklabels(models); ax.invert_yaxis(); ax.grid(axis='x',alpha=0.2)
axs[0].set_xlabel('Observed sensitivity (%)'); axs[0].set_title('Sensitivity: 95% vs 98% source targets')
axs[1].set_xlabel('Overall dismissal rate (%)'); axs[1].set_title('Dismissal: 95% vs 98% source targets'); axs[1].set_yticklabels([])
fig.suptitle('Secondary operating-point comparison on NLBS',fontsize=14,weight='bold')
fig.tight_layout(rect=[0,0,1,0.94]); fig.savefig(OUT/'Figure_09_Threshold_Comparison.png',bbox_inches='tight'); plt.close(fig)

# Figure 10: AUROC forest plot with existing 95% CIs.
fig,ax=plt.subplots(figsize=(9.5,6.2))
y=np.arange(len(models))
lo=auroc-auroc_ci[:,0]; hi=auroc_ci[:,1]-auroc
ax.errorbar(auroc,y,xerr=np.vstack([lo,hi]),fmt='o',capsize=4,linewidth=1.5,color='#1f5a85')
ax.axvline(0.5,color='#777777',linestyle='--',linewidth=1,label='Chance reference')
ax.set_yticks(y); ax.set_yticklabels(models); ax.invert_yaxis(); ax.set_xlim(0.45,0.92)
ax.set_xlabel('AUROC (95% confidence interval)'); ax.set_title('NLBS discrimination with 95% confidence intervals',weight='bold')
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT/'Figure_10_AUROC_Forest.png',bbox_inches='tight'); plt.close(fig)

# Figure 11: decomposition of dismissed examinations: correct noncancer dismissals + missed cancers.
TN=np.array([conf[m][3] for m in models]); FN=np.array([conf[m][1] for m in models])
fig,ax=plt.subplots(figsize=(10,6.2))
y=np.arange(len(models))
ax.barh(y,TN,label='Correctly dismissed noncancer examinations (TN)',color='#4c78a8')
ax.barh(y,FN,left=TN,label='Cancer examinations dismissed (FN)',color='#d95f5f')
ax.set_yticks(y); ax.set_yticklabels(models); ax.invert_yaxis()
for i,(tn,fn) in enumerate(zip(TN,FN)):
    ax.text(tn+fn+35,i,f'{tn+fn:,}',va='center',fontsize=8.5)
ax.set_xlabel('Number of examinations below the model threshold')
ax.set_title('What each model dismisses at the frozen RSNA 98% threshold',weight='bold')
ax.legend(frameon=False,loc='lower right',fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT/'Figure_11_Dismissal_Decomposition.png',bbox_inches='tight'); plt.close(fig)

# Figure 12: Experiment 2 original pretrained discrimination only (no thresholds).
pre_models=['GMIC pretrained','GLAM pretrained','NYU four-view pretrained','End2End CBIS-DDSM']
pre_auc=np.array([0.8541,0.8006,0.7925,0.5292])
pre_auprc=np.array([0.3437,0.1163,0.1490,0.0446])
fig,axs=plt.subplots(1,2,figsize=(11,5.5))
y=np.arange(len(pre_models))
axs[0].barh(y,pre_auc,color='#4c78a8'); axs[0].set_yticks(y); axs[0].set_yticklabels(pre_models); axs[0].invert_yaxis(); axs[0].set_xlim(0,1); axs[0].set_xlabel('AUROC'); axs[0].set_title('AUROC')
axs[1].barh(y,pre_auprc,color='#f28e2b'); axs[1].set_yticks(y); axs[1].set_yticklabels([]); axs[1].invert_yaxis(); axs[1].set_xlim(0,0.4); axs[1].set_xlabel('AUPRC'); axs[1].set_title('AUPRC')
fig.suptitle('Original pretrained models on NLBS (threshold-independent evaluation)',fontsize=13,weight='bold')
fig.text(0.5,0.01,'No RSNA fine-tuning and no target-derived threshold; thresholded metrics are not available for this experiment.',ha='center',fontsize=8)
fig.tight_layout(rect=[0,0.04,1,0.93]); fig.savefig(OUT/'Figure_12_Original_Pretrained_Models.png',bbox_inches='tight'); plt.close(fig)

# Figure 13: rank heatmap is exploratory only and should not be a primary result.
metric_mat=np.array([auroc,sens98,spec98,100-miss98])
metric_names=['AUROC','Sensitivity','Specificity','Fewest misses']
ranks=np.zeros_like(metric_mat)
for i,row in enumerate(metric_mat):
    order=np.argsort(-row); rank=np.empty_like(order); rank[order]=np.arange(1,len(row)+1); ranks[i]=rank
fig,ax=plt.subplots(figsize=(9.5,4.8))
im=ax.imshow(ranks,cmap='YlGn_r',vmin=1,vmax=6,aspect='auto')
ax.set_xticks(np.arange(len(models))); ax.set_xticklabels(['CE','TRUST','DINOv2','ResNet50','GMIC','NYU'],rotation=25,ha='right')
ax.set_yticks(np.arange(len(metric_names))); ax.set_yticklabels(metric_names)
for i in range(ranks.shape[0]):
    for j in range(ranks.shape[1]): ax.text(j,i,f'{int(ranks[i,j])}',ha='center',va='center',fontsize=10,weight='bold')
fig.colorbar(im,ax=ax,label='Rank (1 = highest point estimate)')
ax.set_title('Exploratory rank summary (not a statistical comparison)',weight='bold')
fig.tight_layout(); fig.savefig(OUT/'Figure_13_Exploratory_Rank_Summary_OPTIONAL.png',bbox_inches='tight'); plt.close(fig)

# Write exact plotted data to CSV for auditability.
import csv
with open(OUT/'primary_nlbs_metrics.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['model','AUROC','AUROC_CI_low','AUROC_CI_high','AUPRC','sensitivity_98_pct','specificity_98_pct','overall_dismissal_98_pct','missed_cancers_98','TP','FN','FP','TN','sensitivity_95_pct','overall_dismissal_95_pct'])
    for i,m in enumerate(models):
        tp,fn,fp,tn=conf[m]
        w.writerow([m,auroc[i],auroc_ci[i,0],auroc_ci[i,1],auprc[i],sens98[i],spec98[i],dismiss98[i],miss98[i],tp,fn,fp,tn,sens95[i],dismiss95[i]])

print('Created', len(list(OUT.glob('Figure_*.png'))), 'figures in', OUT)
