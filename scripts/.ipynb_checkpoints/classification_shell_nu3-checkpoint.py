import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['TRANSFORMERS_CACHE'] = '/root/autodl-tmp/.cache/'
os.environ['TORCH_HOME'] = '/root/autodl-tmp/.cache/'

DATASET = "/root/autodl-tmp"
PROJECT_PATH = "/root/autodl-tmp/AnyAttack"
datasets = ["3_nuscenes_ve"]
methods = ['wasserstein_cos']
#methods = ['anyattack' 'physical' 'fdl' 'fdlmulti']

for m in methods:
    for i in range(len(datasets)):
        print("---------------------------------------------------")
        print(f"method: {m}, Dataset: {datasets[i]}, Image Path: {datasets[i]}/{m} ")
        command = (
            f"python classification.py "
            f"--cache_path {DATASET} "
            f"--cfg_path lavis_tool/blip2/ve_snlive_vicuna7b_instruct_eval.yaml "
            f"--image_path {PROJECT_PATH}/outputs/{datasets[i]}/{m} "
            f"--json_path {PROJECT_PATH}/json/1_nuscenes_ve_adv.json "
            f"--output_dir {PROJECT_PATH}/results/{datasets[i]}_{m} "
        )
        os.system(command)