# build_nuscenes_json.py
from nuscenes.nuscenes import NuScenes
import json, os, random
import pandas as pd

df = pd.DataFrame(os.listdir("/root/autodl-tmp/nuscenes_mini"))
nusc = NuScenes(version='v1.0-trainval', dataroot='/root/autodl-tmp')

# 加载之前生成的 captions
with open('1_nuscenes_captions.json') as f:
    captions = json.load(f)  # {filename: caption_str}

all_samples = nusc.sample
random.seed(42)
random.shuffle(all_samples)

# ── target JSON（给 generate_adv_img.py 用）──
# 格式: [{"image": "xxx.jpg", "caption": ["..."]}, ...]
target_data = []
count = 0
for sample in all_samples:
    cam_token = sample['data']['CAM_FRONT']
    fname = cam_token + '.jpg'
    if df[df[0]==fname].empty:
        continue
    cap = captions.get(fname, "a driving scene")
    target_data.append({"image": fname, "caption": [cap]})
    count += 1
    if count==400:
        break

with open('../json/1_nuscenes_retrieval_target.json', 'w') as f:
    json.dump(target_data, f, indent=2)

# ── adv JSON（给 retrieval.py 用）──
# 格式与 target 完全相同，image 字段指向对抗图片文件名
# generate_adv_img.py 保存时用 f"{img_id:05d}.png"，所以这里要对齐编号
adv_data = []
count = 0
for sample in all_samples:
    cam_token = sample['data']['CAM_FRONT']
    fname = cam_token + '.jpg'
    if df[df[0]==fname].empty:
        continue
    cap = captions.get(fname, "a driving scene")
    adv_data.append({
        "image": f"{count:05d}.png",   # 与 generate_adv_img.py 输出对齐
        "caption": [cap]
    })
    count += 1
    if count==400:
        break

with open('../json/1_nuscenes_retrieval_adv.json', 'w') as f:
    json.dump(adv_data, f, indent=2)

print("Done. Samples: 400")