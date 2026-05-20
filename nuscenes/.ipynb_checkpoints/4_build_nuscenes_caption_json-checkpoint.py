# build_nuscenes_caption_json.py
import json

with open('1_nuscenes_captions.json') as f:
    captions = json.load(f)

items = list(captions.items())[:5000]

# adv json（caption.py 的 --json_path）
adv_data = [{"image": f"{i:05d}.png", "caption": [cap]}
            for i, (_, cap) in enumerate(items)]
with open('../json/1_nuscenes_caption_adv.json', 'w') as f:
    json.dump(adv_data, f, indent=2)

# GT json（caption.py 的 --gt_path，COCO eval 格式）
# caption.py 用 pycocotools 计算 CIDEr/BLEU，要求严格 COCO 格式
gt = {
    "annotations": [
        {"image_id": i, "id": i, "caption": cap}
        for i, (_, cap) in enumerate(items)
    ],
    "images": [
        {"id": i} for i in range(len(items))
    ]
}
with open('../json/1_nuscenes_caption_test_gt_adv.json', 'w') as f:
    json.dump(gt, f, indent=2)


caption_target = []
for i, (fname, cap) in enumerate(items[:5000]):
    caption_target.append({"image": fname, "caption": [cap]})

with open('../json/1_nuscenes_caption_target.json', 'w') as f:
    json.dump(caption_target, f, indent=2)
