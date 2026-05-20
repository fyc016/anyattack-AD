# build_nuscenes_ve_json.py
# 策略：用 caption 本身 → entailment；改写 caption → neutral/contradiction
import json, random
import os
import pandas as pd

df = pd.DataFrame(os.listdir("/root/autodl-tmp/nuscenes_mini"))

with open('1_nuscenes_captions.json') as f:
    captions = json.load(f)

from nuscenes.nuscenes import NuScenes

nusc = NuScenes(version='v1.0-trainval', dataroot='/root/autodl-tmp')
all_samples = nusc.sample
random.seed(42)
random.shuffle(all_samples)
ve_target = []
count = 0
for sample in all_samples:
    cam_token = sample['data']['CAM_FRONT']
    fname = cam_token + '.jpg'
    if df[df[0]==fname].empty:
        continue
    cap = captions.get(fname, "a driving scene")
    ve_target.append({"image": fname, "caption": [cap]})
    count += 1
    if count==3000:
        break

with open('../json/1_nuscenes_ve_target.json', 'w') as f:
    json.dump(ve_target, f, indent=2)

ve_data = []
items = list(captions.items())
random.seed(42)
random.shuffle(items)
test_items = items[:3000]

for i, (fname, cap) in enumerate(test_items):
    # 每张图生成三种配对（或按需只取一种）
    ve_data.append({
        "image": f"{i:05d}.png",
        "caption": [cap],
        "sentence": cap,           # SNLI-VE 用 sentence 字段
        "label": "entailment"      # 图像与自身 caption → entailment
    })

with open('../json/1_nuscenes_ve_adv.json', 'w') as f:
    json.dump(ve_data, f, indent=2)
    