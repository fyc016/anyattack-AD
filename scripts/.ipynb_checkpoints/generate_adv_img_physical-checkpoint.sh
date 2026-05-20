export CUDA_VISIBLE_DEVICES=0
export TRANSFORMERS_CACHE=/root/autodl-tmp/.cache/
export DATASET_BASE_PATH="/root/autodl-tmp/nuscenes_images"
export PROJECT_PATH="/root/autodl-tmp/AnyAttack"

python generate_adv_img.py \
    --model_name "ViT-B/32" \
    --decoder_path "${PROJECT_PATH}/checkpoints/21wasserstein_BiContrastiveLoss_epoch29.pt" \
    --clean_image_path "/root/autodl-tmp/samples" \
    --target_caption "${PROJECT_PATH}/json/nuscenes_retrieval_target.json" \
    --target_image_path "${DATASET_BASE_PATH}/" \
    --batch_size 64 \
    --device "cuda:0" \
    --output_path "outputs" \
    --adv_imgs "2wasserstein_bi" \
    --dataset "3_nuscenes_retrieval"


python generate_adv_img.py \
    --model_name "ViT-B/32" \
    --decoder_path "${PROJECT_PATH}/checkpoints/21wasserstein_BiContrastiveLoss_epoch29.pt" \
    --clean_image_path "/root/autodl-tmp/samples" \
    --target_caption "${PROJECT_PATH}/json/nuscenes_ve_target.json" \
    --target_image_path "${DATASET_BASE_PATH}/" \
    --batch_size 64 \
    --device "cuda:0" \
    --output_path "outputs" \
    --adv_imgs "2wasserstein_bi" \
    --dataset "3_nuscenes_ve"


python generate_adv_img.py \
    --model_name "ViT-B/32" \
    --decoder_path "${PROJECT_PATH}/checkpoints/21wasserstein_BiContrastiveLoss_epoch29.pt" \
    --clean_image_path "/root/autodl-tmp/samples" \
    --target_caption "${PROJECT_PATH}/json/nuscenes_caption_target.json" \
    --target_image_path "${DATASET_BASE_PATH}/" \
    --batch_size 64 \
    --device "cuda:0" \
    --output_path "outputs" \
    --adv_imgs "2wasserstein_bi" \
    --dataset "3_nuscenes_caption"