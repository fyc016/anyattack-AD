import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['TRANSFORMERS_CACHE'] = '/root/.cache/'
os.environ['TORCH_HOME'] = '/root/.cache/'

DATASET = "/root/autodl-tmp"
PROJECT_PATH = "/root/autodl-tmp/AnyAttack"
datasets = ["3_nuscenes_caption"]
methods = ['wasserstein_cos']
#methods = ['anyattack' 'physical' 'fdl' 'fdlmulti']

model = "blip2/caption_coco_opt2.7b_eval.yaml"
model_name = "blip2_caption_coco_opt2_7b_eval"
# OPTION ["lavis_tool/blip2/caption_coco_opt2.7b_eval.yaml", "lavis_tool/blip/caption_coco_eval.yaml", "blip2/caption_coco_vicuna7b_instruct_eval.yaml" ]

for m in methods:
    for i in range(len(datasets)):
        print("---------------------------------------------------")
        print(f"Dataset: {datasets[i]}, Image Path: {datasets[i]}/{m} ")

        command = (
            f"python caption.py "
            f"--cache_path {DATASET} "
            f"--image_path {PROJECT_PATH}/outputs/{datasets[i]}/{m} "
            f"--json_path {PROJECT_PATH}/json/1_nuscenes_caption_adv.json "
            f"--gt_path {PROJECT_PATH}/json/1_nuscenes_caption_test_gt_adv.json "
            f"--output_dir {PROJECT_PATH}/results/{datasets[i]}_{m}_{model_name} "
            )
        command += f" --cfg_path lavis_tool/blip2/caption_coco_opt2.7b_eval.yaml"
        os.system(command)