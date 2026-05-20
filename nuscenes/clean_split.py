# 构建 clean_split 的脚本
from nuscenes.nuscenes import NuScenes
import shutil, os, json

nusc = NuScenes(version='v1.0-trainval', dataroot='/root/autodl-tmp')

# 加载之前选出的 5000 个 test tokens
with open('../json/1_nuscenes_retrieval_target.json') as f:
    test_data = json.load(f)
# test_data 里 image 字段是 "cam_token.jpg"
test_fnames = set(item['image'] for item in test_data)

OUT_DIR = '/root/autodl-tmp/clean_split/nuscenes'  # 注意：必须有一层子目录
os.makedirs(OUT_DIR, exist_ok=True)

count = 0
for sample in nusc.sample:
    cam_token = sample['data']['CAM_FRONT']
    fname = cam_token + '.jpg'
    if fname in test_fnames:
        continue   # 跳过 test 帧
    src = os.path.join(nusc.dataroot, nusc.get('sample_data', cam_token)['filename'])
    shutil.copy(src, os.path.join(OUT_DIR, fname))
    count += 1
    if count >= 400:   # 数量与 target 对齐
        break

print(f"Copied {count} clean images.")
