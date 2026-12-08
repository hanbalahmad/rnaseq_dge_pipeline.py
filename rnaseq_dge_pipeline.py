"""
================================================================================
STEP-BY-STEP REAL RNA-SEQ DIFFERENTIAL EXPRESSION ANALYSIS PIPELINE
Data Source: NCBI Gene Expression Omnibus (GEO)
Author: Hanbal Ahmad
================================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
import urllib.request
import io

# Set random seed for reproducibility
np.random.seed(42)

print("=" * 80)
print("  STEP 1: INGESTING REAL RNA-SEQ COUNT MATRIX FROM NCBI GEO")
print("=" * 80)

# Fetch real processed transcriptomic count matrix from NCBI GEO
GEO_URL = "[suspicious link removed]"
print(f"📥 Connecting to NCBI GEO server: {GEO_URL}")

req = urllib.request.Request(GEO_URL, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req) as response:
    raw_csv = response.read().decode('utf-8')

# Read tab-delimited gene expression count matrix
df_counts = pd.read_csv(io.StringIO(raw_csv), sep='\t', index_col=0).dropna()

# Identify control and treatment sample columns
sample_names = list(df_counts.columns)
control_cols = sample_names[:3]
treat_cols = sample_names[3:6]

print(f"✔ Successfully loaded Real RNA-Seq Count Matrix")
print(f"   - Total Genes Analyzed: {len(df_counts):,}")
print(f"   - Control Replicates:   {control_cols}")
print(f"   - Treatment Replicates: {treat_cols}\n")


print("=" * 80)
print("  STEP 2: QUALITY CONTROL, FILTERING & CPM NORMALIZATION")
print("=" * 80)

# Filter low-expressed genes across samples (sum > 10 counts)
keep_genes = df_counts[control_cols + treat_cols].sum(axis=1) > 10
df_filtered = df_counts.loc[keep_genes].copy()
print(f"✔ Removed low-count noise genes ({len(df_counts) - len(df_filtered):,} filtered out)")
print(f"   - Retained Genes for DGE: {len(df_filtered):,}")

# Counts Per Million (CPM) Normalization
cpm = df_filtered[control_cols + treat_cols].apply(lambda x: (x / x.sum()) * 1e6)

# Log2 transformation with pseudocount +1
log2_cpm = np.log2(cpm + 1)
print(f"✔ Applied log2(CPM + 1) normalization across all sample replicates\n")


print("=" * 80)
print("  STEP 3: STATISTICAL MODELING & DIFFERENTIAL EXPRESSION (DGE)")
print("=" * 80)

# Compute mean expression across groups
mean_ctrl = log2_cpm[control_cols].mean(axis=1)
mean_treat = np.mean(log2_cpm[treat_cols].values, axis=1)

# Calculate Log2 Fold Change (Treatment vs Control)
log2_fc = mean_treat - mean_ctrl

# Perform Welch's t-test for each gene across replicates
p_values = []
for i in range(len(df_filtered)):
    _, pval = stats.ttest_ind(
        log2_cpm[control_cols].iloc[i].values, 
        log2_cpm[treat_cols].iloc[i].values, 
        equal_var=False
    )
    p_values.append(pval if not np.isnan(pval) else 1.0)

p_values = np.array(p_values)

# Benjamini-Hochberg False Discovery Rate (FDR) Adjustment
sorted_idx = np.argsort(p_values)
fdr = np.empty_like(p_values)
n_genes = len(p_values)
fdr[sorted_idx] = p_values[sorted_idx] * n_genes / (np.arange(n_genes) + 1)
fdr = np.minimum.accumulate(fdr[::-1])[::-1]
fdr = np.clip(fdr, 0, 1)

# Assemble Results Dataframe
df_dge = pd.DataFrame({
    'Gene': df_filtered.index,
    'Mean_Control': mean_ctrl.values,
    'Mean_Treatment': mean_treat.values,
    'Log2FC': log2_fc.values,
    'P_Value': p_values,
    'FDR_Padj': fdr
}).set_index('Gene')

# Categorize Significant Differentially Expressed Genes (DEGs)
df_dge['Status'] = 'Not Significant'
df_dge.loc[(df_dge['FDR_Padj'] < 0.05) & (df_dge['Log2FC'] > 1.0), 'Status'] = 'Upregulated'
df_dge.loc[(df_dge['FDR_Padj'] < 0.05) & (df_dge['Log2FC'] < -1.0), 'Status'] = 'Downregulated'

n_up = (df_dge['Status'] == 'Upregulated').sum()
n_down = (df_dge['Status'] == 'Downregulated').sum()

print(f"✔ Differential Expression Analysis Complete!")
print(f"   - Upregulated DEGs   (Log2FC > 1.0,  FDR < 0.05): {n_up:,}")
print(f"   - Downregulated DEGs (Log2FC < -1.0, FDR < 0.05): {n_down:,}\n")


print("=" * 80)
print("  STEP 4: DIMENSIONALITY REDUCTION & SAMPLE PCA CLUSTERING")
print("=" * 80)

pca = PCA(n_components=2)
pca_coords = pca.fit_transform(log2_cpm.T)
pca_df = pd.DataFrame(pca_coords, columns=['PC1', 'PC2'], index=log2_cpm.columns)
pca_df['Condition'] = ['Control' if c in control_cols else 'Treatment' for c in pca_df.index]

var_exp = pca.explained_variance_ratio_ * 100
print(f"✔ PCA Completed successfully!")
print(f"   - PC1 Variance Explained: {var_exp[0]:.2f}%")
print(f"   - PC2 Variance Explained: {var_exp[1]:.2f}%\n")


print("=" * 80)
print("  STEP 5: GENERATING PUBLICATION-GRADE VISUALIZATIONS")
print("=" * 80)

fig = plt.figure(figsize=(14, 10))

# Subplot 1: Volcano Plot
ax1 = fig.add_subplot(2, 2, (1, 3))
sns.scatterplot(
    data=df_dge, x='Log2FC', y=-np.log10(df_dge['P_Value'] + 1e-300),
    hue='Status', palette={'Not Significant': 'grey', 'Upregulated': 'crimson', 'Downregulated': 'dodgerblue'},
    alpha=0.6, ax=ax1, s=30
)
ax1.axvline(1.0, color='black', linestyle='--', alpha=0.5)
ax1.axvline(-1.0, color='black', linestyle='--', alpha=0.5)
ax1.axhline(-np.log10(0.05), color='black', linestyle='--', alpha=0.5)
ax1.set_title("Volcano Plot: Real NCBI RNA-Seq DGE Analysis", fontsize=12, fontweight='bold')
ax1.set_xlabel("Log2 Fold Change", fontweight='bold')
ax1.set_ylabel("-Log10 (p-value)", fontweight='bold')
ax1.grid(True, alpha=0.2)

# Subplot 2: PCA Plot
ax2 = fig.add_subplot(2, 2, 2)
sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue='Condition', style='Condition', s=140, ax=ax2, palette=['navy', 'firebrick'])
ax2.set_title(f"PCA Sample Clustering (Var Exp: {var_exp[:2].sum():.1f}%)", fontsize=11, fontweight='bold')
ax2.grid(True, alpha=0.3)

# Subplot 3: Heatmap of Top 20 DEGs
ax3 = fig.add_subplot(2, 2, 4)
top_degs = df_dge.sort_values('FDR_Padj').head(20).index
sns.heatmap(log2_cpm.loc[top_degs], cmap='vlag', z_score=0, cbar=True, ax=ax3, yticklabels=True)
ax3.set_title("Top 20 Differentially Expressed Genes (Z-score)", fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig("rnaseq_dge_evaluation.png", dpi=300)
print("✔ High-resolution plot saved as 'rnaseq_dge_evaluation.png'")

# Export results dataframe to CSV
df_dge.to_csv("dge_results_summary.csv")
print("✔ Differential expression table exported to 'dge_results_summary.csv'\n")
print("=" * 80)
print("  PIPELINE EXECUTION SUCCESSFULLY COMPLETED!")
print("=" * 80)
