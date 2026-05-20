from nuscenes.nuscenes import NuScenes
import shutil, os
import random

nusc = NuScenes(version='v1.0-trainval', dataroot='/root/autodl-tmp', verbose=True)

OUT_DIR = '/root/autodl-tmp/nuscenes_mini'
os.makedirs(OUT_DIR, exist_ok=True)

# 收集所有样本
all_samples = list(nusc.sample)

# 随机选400张（如果总数大于400）
if len(all_samples) > 400:
    all_samples = random.sample(all_samples, 400)

for sample in all_samples:
    try:
        cam_token = sample['data']['CAM_FRONT']
        cam_data  = nusc.get('sample_data', cam_token)
        src = os.path.join(nusc.dataroot, cam_data['filename'])
        dst = os.path.join(OUT_DIR, cam_token + '.jpg')
        shutil.copy(src, dst)
    except:
        pass

print(f"Exported {len(all_samples)} images.")