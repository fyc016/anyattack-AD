import os
import json
from nuscenes import NuScenes
from PIL import Image
import random

for sample in nusc.sample:
    try:
        cam_token = sample['data']['CAM_FRONT']
        cam_data  = nusc.get('sample_data', cam_token)
        src = os.path.join(nusc.dataroot, cam_data['filename'])
        # 用 token 作为唯一文件名，避免冲突
        dst = os.path.join(OUT_DIR, cam_token + '.jpg')
        shutil.copy(src, dst)
    except:
        pass

print(f"Exported {len(nusc.sample)} images.")
def prepare_nuscenes_subset(nusc_root, output_dir, num_images=400):
    """
    从nuScenes提取400张图像和对应的简单标签
    """
    nusc = NuScenes(version='v1.0-mini', dataroot=nusc_root, verbose=False)
    
    # 收集所有前视图像
    all_samples = []
    for sample in nusc.sample:
        cam_token = sample['data']['CAM_FRONT']
        cam_data = nusc.get('sample_data', cam_token)
        img_path = os.path.join(nusc.dataroot, cam_data['filename'])
        
        # 获取场景信息用于时序实验
        scene = nusc.get('scene', sample['scene_token'])
        
        all_samples.append({
            'image_path': img_path,
            'scene_name': scene['name'],
            'sample_token': sample['token'],
            'timestamp': sample['timestamp']
        })
    
    # 随机选择400张
    selected = random.sample(all_samples, min(num_images, len(all_samples)))
    
    # 创建目标文件夹
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'captions'), exist_ok=True)
    
    # 生成标注文件（用于微调）
    annotations = []
    for idx, sample in enumerate(selected):
        # 复制图像
        img_name = f"{idx:05d}.jpg"
        img_save_path = os.path.join(output_dir, 'images', img_name)
        
        from shutil import copyfile
        copyfile(sample['image_path'], img_save_path)
        
        # 生成简单的caption（基于场景信息）
        # 这是为了满足微调的数据格式要求
        caption = f"A view of {sample['scene_name'].replace('scene-', '').replace('_', ' ')}"
        
        annotations.append({
            'image': img_name,
            'caption': [caption],
            'scene': sample['scene_name'],
            'timestamp': sample['timestamp']
        })
    
    # 保存标注文件
    with open(os.path.join(output_dir, 'annotations.json'), 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"Prepared {len(selected)} images at {output_dir}")
    return output_dir

if __name__ == "__main__":
    prepare_nuscenes_subset(
        nusc_root="nusc.dataroot",  # 修改为你的路径
        output_dir="./data/nuscenes_400",
        num_images=400
    )