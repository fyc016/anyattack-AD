"""
生成对抗扰动热力图（用于论文图5-4）
将扰动值放大5倍并叠加到中性灰色背景上，展示不同攻击方法的扰动模式。
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch
from PIL import Image
import os

# ==================== 配置 ====================
SAVE_DIR = "autodl-tmp/AnyAttack/pic"  # 图片保存目录
os.makedirs(SAVE_DIR, exist_ok=True)

# ==================== 模拟三种类型的扰动（如果你已有真实扰动数据，请跳过这部分） ====================
def generate_simulated_perturbation(ptype, size=(224, 224)):
    """
    生成模拟的扰动，仅用于示例展示。
    ptype: 'baseline', 'physical', 'wasserstein'
    """
    if ptype == 'baseline':
        # 高频颗粒状噪声
        noise = np.random.normal(0, 0.1, size)
        # 增加高频成分
        noise = np.fft.ifft2(np.fft.fft2(noise) * (1 + np.random.rand(*size))).real
        noise = noise - noise.mean()
        noise = noise / np.abs(noise).max() * 0.3
    elif ptype == 'physical':
        # 颜色分布集中，近似灰白色块
        noise = np.random.choice([-0.1, 0.0, 0.1], size=size)
        noise = np.random.normal(0, 0.05, size)  # 平滑一点
    else:  # wasserstein
        # 平滑渐变模式
        x = np.linspace(-1, 1, size[1])
        y = np.linspace(-1, 1, size[0])
        xx, yy = np.meshgrid(x, y)
        noise = np.sin(3*xx) * np.cos(3*yy) + 0.3*np.sin(5*xx*yy)
        noise = noise / np.abs(noise).max() * 0.2
    return noise.astype(np.float32)

# ==================== 加载真实扰动（如果你已有扰动数据，替换此函数） ====================
def load_real_perturbation(version='baseline'):
    """
    实际使用时，请从你的checkpoint和生成的对抗样本计算扰动。
    例如：对抗图像 - 随机基底图像 = 扰动
    """
    # 示例：从生成的图像计算（需要根据你的文件路径调整）
    # adv_path = f"./adv_{version}/adv_image.png"
    # clean_path = "./clean_sample.png"
    # adv = np.array(Image.open(adv_path)) / 255.0
    # clean = np.array(Image.open(clean_path)) / 255.0
    # perturbation = adv - clean
    # return perturbation[:,:,0]  # 取单通道或RGB平均
    
    # 此处返回模拟数据
    return generate_simulated_perturbation(version)

# ==================== 可视化函数 ====================
def visualize_perturbation(perturbation, title, save_path, scale=5, bg_gray=0.5):
    """
    perturbation: 2D numpy array (H, W) 或 (H, W, 3)
    scale: 放大倍数
    bg_gray: 背景灰度值 (0~1)
    """
    if perturbation.ndim == 3:
        perturbation = np.mean(perturbation, axis=2)  # 转为单通道强度图
    # 放大扰动
    amplified = perturbation * scale
    # 叠加到灰色背景
    bg = np.full_like(amplified, bg_gray)
    vis = bg + amplified
    vis = np.clip(vis, 0, 1)
    
    # 使用自定义颜色映射，蓝（负）-> 灰 -> 红（正）
    cmap = LinearSegmentedColormap.from_list('rdbu', ['#3b4cc0', '#e0e0e0', '#b40426'], N=256)
    
    plt.figure(figsize=(5, 5))
    im = plt.imshow(vis, cmap=cmap, vmin=0, vmax=1)
    plt.axis('off')
    plt.title(title, fontsize=14, pad=10)
    # 添加颜色条说明
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label('扰动强度 (归一化)', rotation=270, labelpad=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")

# ==================== 主程序 ====================
def main():
    # 定义三种扰动的名称和对应的实际路径（如果已有）
    versions = {
        'baseline':    {'label': '基础版扰动 (高频颗粒状)', 'file': 'baseline_perturbation.npy'},
        'physical':    {'label': '物理约束版扰动 (颜色集中)', 'file': 'physical_perturbation.npy'},
        'wasserstein': {'label': 'Wasserstein版扰动 (平滑渐变)', 'file': 'wasserstein_perturbation.npy'}
    }
    
    for key, info in versions.items():
        pert_file = os.path.join(SAVE_DIR, info['file'])
        if os.path.exists(pert_file):
            # 从文件加载真实扰动
            perturbation = np.load(pert_file)
        else:
            # 使用模拟数据生成示例（演示用）
            print(f"未找到 {pert_file}，使用模拟数据生成 {key} 扰动示例。")
            perturbation = generate_simulated_perturbation(key)
            # 同时保存模拟数据以便复用
            np.save(pert_file, perturbation)
        
        save_path = os.path.join(SAVE_DIR, f"fig_perturbation_{key}.png")
        visualize_perturbation(perturbation, info['label'], save_path, scale=5, bg_gray=0.5)

# ==================== 如果你有真实的对抗图像，推荐用此函数生成扰动 ====================
def compute_perturbation_from_images(adv_dir, clean_dir, output_npy_path):
    """
    从对抗图像和随机基底图像计算扰动并保存为npy文件
    adv_dir: 对抗图像目录，图像命名与clean_dir一一对应
    clean_dir: 随机图像目录（用于生成对抗图像的同一批随机图像）
    """
    # 示例：只取第一张图
    adv_img = Image.open(os.path.join(adv_dir, "adv_0000.png")).convert('RGB')
    clean_img = Image.open(os.path.join(clean_dir, "random_0000.jpg")).convert('RGB')
    adv_arr = np.array(adv_img) / 255.0
    clean_arr = np.array(clean_img) / 255.0
    perturbation = adv_arr - clean_arr
    np.save(output_npy_path, perturbation)
    print(f"Saved perturbation to {output_npy_path}")

if __name__ == "__main__":
    # 如果你已经生成对抗图像，请指定路径并调用compute_perturbation_from_images生成扰动npy文件
    # 然后运行main()生成可视化图片
    
    # 例如：
    compute_perturbation_from_images('autodl-tmp/AnyAttack/outputs/3_nuscenes_retrieval/anyattack', 'autodl-tmp/samples/CAM_FRONT', 'baseline_perturbation.npy')
    compute_perturbation_from_images('autodl-tmp/AnyAttack/outputs/3_nuscenes_retrieval/physical', 'autodl-tmp/samples/CAM_FRONT', 'physical_perturbation.npy')
    compute_perturbation_from_images('autodl-tmp/AnyAttack/outputs/3_nuscenes_retrieval/2wasserstein_bi', 'autodl-tmp/samples/CAM_FRONT', 'wasserstein_perturbation.npy')
    
    main()