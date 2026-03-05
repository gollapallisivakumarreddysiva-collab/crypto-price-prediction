"""Visualization script for ML results."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)

# Load results
model_comp = pd.read_csv("results/model_comparison.csv", index_col=0)
predictions = pd.read_csv("results/predictions.csv")
feature_imp = pd.read_csv("results/feature_importance.csv")
summary = pd.read_csv("results/summary.csv")

print("Creating visualizations...")

# 1. Model Comparison - Metrics
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

metrics = ['MSE', 'MAE', 'R²']
# generate distinct colors for each model
colors = sns.color_palette('Set2', n_colors=len(model_comp.index))

for idx, metric in enumerate(metrics):
    axes[idx].bar(model_comp.index, model_comp[metric], color=colors)
    axes[idx].set_title(f'{metric} Comparison', fontsize=14, fontweight='bold')
    axes[idx].set_ylabel(metric, fontsize=12)
    axes[idx].tick_params(axis='x', rotation=45)
    for i, v in enumerate(model_comp[metric]):
        axes[idx].text(i, v, f'{v:.2f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('results/01_model_comparison.png', dpi=100, bbox_inches='tight', format='png')
print("✓ Saved: 01_model_comparison.png")
plt.close()

# 2. Combined Actual vs Predicted (all models)
fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(predictions['Actual'].values, label='Actual Price', linewidth=2, marker='o', markersize=4, alpha=0.7)
for col in predictions.columns:
    if col != 'Actual':
        ax.plot(predictions[col].values, label=f'{col} Prediction', linewidth=1.5, alpha=0.6)

ax.set_xlabel('Test Sample', fontsize=12)
ax.set_ylabel('BTC Price ($)', fontsize=12)
ax.set_title('Actual vs Predicted Prices (All Models)', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/02_all_predictions.png', dpi=100, bbox_inches='tight', format='png')
print("✓ Saved: 02_all_predictions.png")
plt.close()

# 3. Actual vs Predicted (Random Forest)
fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(predictions['Actual'].values, label='Actual Price', linewidth=2, marker='o', markersize=4, alpha=0.7)
ax.plot(predictions['Random_Forest'].values, label='Random Forest Prediction', linewidth=2, marker='s', markersize=4, alpha=0.7)
ax.set_xlabel('Test Sample', fontsize=12)
ax.set_ylabel('BTC Price ($)', fontsize=12)
ax.set_title('Random Forest: Actual vs Predicted Prices', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/03_rf_predictions.png', dpi=100, bbox_inches='tight', format='png')
print("✓ Saved: 03_rf_predictions.png")
plt.close()

# 4. Feature Importance (Top 10)
fig, ax = plt.subplots(figsize=(12, 6))

top_features = feature_imp.head(10)
colors_gradient = plt.cm.viridis(range(len(top_features)))

bars = ax.barh(top_features['Feature'], top_features['Importance'], color=colors_gradient)
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_title('Top 10 Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
ax.invert_yaxis()

for i, (v, bar) in enumerate(zip(top_features['Importance'], bars)):
    ax.text(v, bar.get_y() + bar.get_height()/2, f' {v:.4f}', va='center', fontsize=10)

plt.tight_layout()
plt.savefig('results/04_feature_importance.png', dpi=100, bbox_inches='tight', format='png')
print("✓ Saved: 04_feature_importance.png")
plt.close()

# 5. Residuals Analysis (all predictions)
residuals = {}
for col in predictions.columns:
    if col != 'Actual':
        residuals[col] = predictions['Actual'] - predictions[col]

fig, axes = plt.subplots(1, len(residuals), figsize=(14, 5))
if len(residuals) == 1:
    axes = [axes]

for ax, (model_name, resid) in zip(axes, residuals.items()):
    ax.scatter(predictions[model_name], resid, alpha=0.6)
    ax.axhline(y=0, color='black', linestyle='--', linewidth=2)
    ax.set_xlabel('Predicted Price', fontsize=12)
    ax.set_ylabel('Residuals', fontsize=12)
    ax.set_title(f'{model_name}: Residuals Plot', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/05_residuals.png', dpi=100, bbox_inches='tight', format='png')
print("✓ Saved: 05_residuals.png")
plt.close()

# 6. Model Performance Summary
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis('off')

# build model comparison section dynamically
model_section = ""
for name, row in model_comp.iterrows():
    model_section += f"  {name}:\n"
    model_section += f"    MSE: {row['MSE']:.2f}\n"
    model_section += f"    MAE: ${row['MAE']:.2f}\n"
    model_section += f"    R²:  {row['R²']:.4f}\n\n"

summary_text = f"""
CRYPTO PRICE PREDICTION - SUMMARY REPORT

Dataset Information:
  • Total Samples: {int(summary.loc[0, 'Value'])}
  • Training Samples: {int(summary.loc[1, 'Value'])}
  • Test Samples: {int(summary.loc[2, 'Value'])}
  • Number of Features: {int(summary.loc[3, 'Value'])}

Best Model: {summary.loc[4, 'Value']}
  • R² Score: {summary.loc[5, 'Value']}
  • Mean Absolute Error: ${summary.loc[6, 'Value']}

Model Comparison:
{model_section}
Date Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('results/06_summary_report.png', dpi=100, bbox_inches='tight', format='png')
print("✓ Saved: 06_summary_report.png")
plt.close()

print("\n✅ All visualizations created successfully!\n")
print("Generated files:")
print("  1. 01_model_comparison.png - Model metrics comparison")
print("  2. 02_lr_predictions.png - Linear Regression predictions")
print("  3. 03_rf_predictions.png - Random Forest predictions")
print("  4. 04_feature_importance.png - Top 10 important features")
print("  5. 05_residuals.png - Residuals analysis")
print("  6. 06_summary_report.png - Summary report")
print("\nAll files saved to: results/")
