#!/bin/bash

export CUDA_VISIBLE_DEVICES=0
export TRANSFORMERS_CACHE=/root/autodl-tmp/.cache/
export TORCH_HOME=/root/autodl-tmp/.cache/
# Define base paths through environment variables
export PROJECT_PATH="/root/autodl-tmp/AnyAttack"

DATA="/root/autodl-tmp"
backbones=("vitb16" "vitl14" "vitl14x336")
#"vitb16" "vitl14" 
#datasets=("coco_retrieval" "flickr30k")
dataset="3_nuscenes_caption"


methods=("fdlmulti2")
#methods = ['anyattack' 'physical' 'fdl' 'fdlmulti' 'fdlmulti2' 'wasserstein_Bi' 'wasserstein_cos' ]

for m in "${methods[@]}"; do
  for b in "${backbones[@]}"; do
    python retrieval.py --cache_path ${DATA} \
        --cfg_path lavis_tool/clip/ret_coco_retrieval_eval_"${b}".yaml \
        --image_path "${PROJECT_PATH}/outputs/${dataset}/${m}" \
        --json_path "${PROJECT_PATH}/json/1_nuscenes_retrieval_adv.json" \
        --output_dir "${PROJECT_PATH}/results/${dataset}_${m}_${b}"
  done
done

