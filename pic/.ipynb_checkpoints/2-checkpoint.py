import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

# 数据整理（只保留 ViT-B/16 和 ViT-B/14）
data = {
    'Model': ['ViT-B/16', 'ViT-B/16', 'ViT-B/16', 'ViT-B/16', 'ViT-B/16', 'ViT-B/16', 'ViT-B/16', 'ViT-B/16',
              'ViT-B/14', 'ViT-B/14', 'ViT-B/14', 'ViT-B/14', 'ViT-B/14', 'ViT-B/14', 'ViT-B/14', 'ViT-B/14'],
    'Attack': ['AA-Cos', 'AA-Bi', 'AW-Cos', 'AW-Bi', 'AP-Cos', 'AP-Bi', 'AF-Cos', 'AF-Bi',
               'AA-Cos', 'AA-Bi', 'AW-Cos', 'AW-Bi', 'AP-Cos', 'AP-Bi', 'AF-Cos', 'AF-Bi'],
    'TR@1': [0.0, 0.08, 0.85, 2.54, 1.69, 2.54, 1.69, 1.69, 0.85, 0.12, 0.0, 0.85, 0.0, 0.0, 0.0, 0.85],
    'TR@5': [2.54, 0.6, 2.54, 8.47, 4.24, 5.93, 6.78, 6.78, 5.93, 0.38, 6.78, 3.39, 3.39, 4.24, 1.69, 4.24],
    'TR@10': [5.93, 0.96, 9.32, 11.87, 5.08, 8.47, 6.78, 11.01, 9.32, 0.8, 10.17, 9.32, 10.17, 8.47, 8.47, 9.32],
    'IR@1': [0.85, 0.36, 0.21, 0.85, 0.85, 0.85, 0.85, 0.12, 0.0, 0.28, 0.85, 1.69, 0.85, 0.85, 0.0, 1.69],
    'IR@5': [4.24, 0.92, 3.39, 4.24, 3.39, 6.78, 4.24, 3.39, 2.54, 0.86, 3.39, 5.08, 3.39, 3.39, 3.39, 1.69],
    'IR@10': [11.02, 1.58, 5.93, 7.62, 6.78, 10.17, 8.47, 8.47, 5.93, 1.32, 8.48, 12.71, 5.08, 5.08, 5.93, 8.47],
    'R@M': [4.10, 0.75, 3.67, 5.93, 3.67, 5.79, 4.80, 5.23, 4.10, 0.63, 4.95, 5.51, 3.67, 3.67, 3.25, 4.38]
}

df = pd.DataFrame(data)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 定义共用列表
metrics = ['TR@1', 'TR@5', 'TR@10', 'IR@1', 'IR@5', 'IR@10', 'R@M']
attacks = ['AA-Cos', 'AA-Bi', 'AW-Cos', 'AW-Bi', 'AP-Cos', 'AP-Bi', 'AF-Cos', 'AF-Bi']
models = ['ViT-B/16', 'ViT-B/14']    # 只保留两个模型

# 方法一：为每个模型单独绘制热力图（2个子图）
fig, axes = plt.subplots(1, 2, figsize=(12, 8))

for idx, model in enumerate(models):
    df_model = df[df['Model'] == model]
    pivot_data = []
    for attack in attacks:
        row = [df_model[df_model['Attack'] == attack][metric].values[0] for metric in metrics]
        pivot_data.append(row)
    heatmap_data = pd.DataFrame(pivot_data, index=attacks, columns=metrics)
    
    im = axes[idx].imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=14)
    axes[idx].set_xticks(np.arange(len(metrics)))
    axes[idx].set_yticks(np.arange(len(attacks)))
    axes[idx].set_xticklabels(metrics, rotation=45, ha='right')
    axes[idx].set_yticklabels(attacks)
    axes[idx].set_title(f'{model}', fontsize=14, fontweight='bold')
    
    for i in range(len(attacks)):
        for j in range(len(metrics)):
            axes[idx].text(j, i, f'{heatmap_data.values[i, j]:.2f}',
                          ha="center", va="center", color="black", fontsize=8)
    
    if idx == 1:
        plt.colorbar(im, ax=axes[idx], fraction=0.046, pad=0.04, label='Values (%)')

plt.suptitle('Performance Heatmap for ViT Models', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('heatmap_by_model.jpg', dpi=300, bbox_inches='tight', format='jpg')
print("热力图1已保存: heatmap_by_model.jpg")

# 方法二：综合热力图（模型-攻击组合作为行）
combined_labels = []
combined_data = []
for model in models:
    df_model = df[df['Model'] == model]
    for attack in attacks:
        combined_labels.append(f'{model}\n{attack}')
        row = [df_model[df_model['Attack'] == attack][metric].values[0] for metric in metrics]
        combined_data.append(row)

combined_df = pd.DataFrame(combined_data, index=combined_labels, columns=metrics)

plt.figure(figsize=(10, 10))
sns.heatmap(combined_df, annot=True, fmt='.2f', cmap='YlOrRd',
            cbar_kws={'label': 'Values (%)'}, linewidths=0.5, linecolor='gray',
            annot_kws={'size': 8})
plt.title('Comprehensive Performance Heatmap\n(ViT Models vs Attack Types)', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Metrics', fontsize=12)
plt.ylabel('Model - Attack Combinations', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0, fontsize=10)
plt.tight_layout()
plt.savefig('comprehensive_heatmap.jpg', dpi=300, bbox_inches='tight', format='jpg')
print("热力图2已保存: comprehensive_heatmap.jpg")

# 方法三：为每个指标单独绘制热力图（攻击类型 vs 模型）
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
axes = axes.flatten()

for idx, metric in enumerate(metrics):
    pivot_metric = pd.DataFrame(index=attacks, columns=models)
    for model in models:
        df_model = df[df['Model'] == model]
        for attack in attacks:
            value = df_model[df_model['Attack'] == attack][metric].values[0]
            pivot_metric.loc[attack, model] = value
    pivot_metric = pivot_metric.astype(float)
    sns.heatmap(pivot_metric, annot=True, fmt='.2f', cmap='YlOrRd',
                ax=axes[idx], cbar=True, cbar_kws={'label': 'Value (%)'},
                annot_kws={'size': 10})
    axes[idx].set_title(f'{metric}', fontsize=12, fontweight='bold')
    axes[idx].set_xlabel('Models', fontsize=10)
    axes[idx].set_ylabel('Attack Types', fontsize=10)

if len(metrics) < len(axes):
    for idx in range(len(metrics), len(axes)):
        axes[idx].axis('off')

plt.suptitle('Performance Heatmaps for Each Metric', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('heatmap_by_metric.jpg', dpi=300, bbox_inches='tight', format='jpg')
print("热力图3已保存: heatmap_by_metric.jpg")

# 方法四：归一化热力图
normalized_data = []
for model in models:
    df_model = df[df['Model'] == model]
    for attack in attacks:
        row = [df_model[df_model['Attack'] == attack][metric].values[0] for metric in metrics]
        normalized_data.append(row)

normalized_df = pd.DataFrame(normalized_data, index=combined_labels, columns=metrics)
normalized_df_normalized = (normalized_df - normalized_df.min()) / (normalized_df.max() - normalized_df.min())

plt.figure(figsize=(10, 10))
sns.heatmap(normalized_df_normalized, annot=True, fmt='.3f', cmap='RdYlGn',
            cbar_kws={'label': 'Normalized Value (0-1)'},
            linewidths=0.5, linecolor='gray', annot_kws={'size': 8}, vmin=0, vmax=1)
plt.title('Normalized Performance Heatmap\n(Higher is Better)', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Metrics', fontsize=12)
plt.ylabel('Model - Attack Combinations', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0, fontsize=9)
plt.tight_layout()
plt.savefig('normalized_heatmap.jpg', dpi=300, bbox_inches='tight', format='jpg')
print("热力图4已保存: normalized_heatmap.jpg")