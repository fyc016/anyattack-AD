import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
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

# 设置图表参数
metrics = ['TR@1', 'TR@5', 'TR@10', 'IR@1', 'IR@5', 'IR@10', 'R@M']
attacks = ['AA-Cos', 'AA-Bi', 'AW-Cos', 'AW-Bi', 'AP-Cos', 'AP-Bi', 'AF-Cos', 'AF-Bi']
models = ['ViT-B/16', 'ViT-B/14']

x = np.arange(len(metrics))
width = 0.1

# 设置颜色方案
colors = plt.cm.Set3(np.linspace(0, 1, len(attacks)))

# 创建图形（1行2列，不共享y轴，保证每个子图独立显示纵坐标数字）
fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=False)

for i, model in enumerate(models):
    ax = axes[i]
    df_model = df[df['Model'] == model]
    
    # 为每种攻击类型绘制柱状图
    for j, (attack, color) in enumerate(zip(attacks, colors)):
        values = df_model[df_model['Attack'] == attack][metrics].values.flatten()
        if len(values) == len(metrics):
            ax.bar(x + j * width, values, width, label=attack, 
                  color=color, edgecolor='black', linewidth=0.5, alpha=0.85)
    
    # 设置x轴标签
    ax.set_xticks(x + width * (len(attacks) - 1) / 2)
    ax.set_xticklabels(metrics, rotation=45, ha='right', fontsize=10)
    
    # 设置标题和坐标轴
    ax.set_title(f'{model}', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylim(0, 14)
    # 两个子图都显示纵坐标数字（sharey=False 自动会有刻度）
    ax.set_ylabel('Values (%)', fontsize=12)   # 右图也会显示数值标签
    ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)

# 添加图例
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='center right', bbox_to_anchor=(0.96, 0.5), 
          fontsize=9, title='Attack Types', title_fontsize=10, 
          frameon=True, fancybox=True, shadow=True)

plt.tight_layout(rect=[0, 0, 0.92, 1])
plt.suptitle('Performance Comparison Across ViT Models', 
             fontsize=16, fontweight='bold', y=1.02)

# 保存为JPG图片到当前目录
output_filename = 'vit_model_comparison.jpg'
plt.savefig(output_filename, dpi=300, bbox_inches='tight', format='jpg', 
            facecolor='white', edgecolor='none')
print(f"图片已保存为: {os.path.abspath(output_filename)}")

# 显示图片
plt.show()
plt.close()