# prepare_nuscenes.py
from nuscenes.nuscenes import NuScenes
import shutil, os

nusc = NuScenes(version='v1.0-trainval', dataroot='/root/autodl-tmp', verbose=True)

OUT_DIR = '/root/autodl-tmp/nuscenes_images'
os.makedirs(OUT_DIR, exist_ok=True)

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
