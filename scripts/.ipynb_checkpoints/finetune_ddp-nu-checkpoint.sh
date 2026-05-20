#!/bin/bash

# Set environment variables if necessary
export MASTER_PORT=23456
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export DATASET_BASE_PATH="/root/autodl-tmp"
# PyTorch性能优化
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512  # 减少CUDA内存碎片
export TF_ENABLE_ONEDNN_OPTS=0  # 避免可能的冲突

# 数据加载优化
export OMP_PROC_BIND=false  # 更好的CPU亲和性
NUM_GPUS=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)

# OPTION dataset=('coco_retrieval' 'flickr30k' 'coco_caption' 'snli_ve' ‘nuscenes')
# OPTION criterion=('BiContrastiveLoss' 'Cosine')

# Command to run the training script with torchrun
torchrun --nproc_per_node=${NUM_GPUS} --master_port=${MASTER_PORT} finetune_nu.py \
    --lr 1e-4 \
    --epoch=20 \
    --batch_size=8 \
    --dataset='nuscenes' \
    --criterion='Cosine' \
    --checkpoint='checkpoints/pre-trained.pt' \
    --data_dir="${DATASET_BASE_PATH}/nuscenes_images/" \
    --imagenet="${DATASET_BASE_PATH}/clean_split/nuscenes"
