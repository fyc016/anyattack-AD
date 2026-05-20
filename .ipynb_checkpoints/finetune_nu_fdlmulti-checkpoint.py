# finetune_nu_fdl_multilevel.py - 多层特征发散损失（编码器+投影器）
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets
from torchvision import transforms
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from models.model import CLIPEncoder, Decoder
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torch.nn.parallel import DistributedDataParallel as DDP
from lavis.common.registry import registry
import timm
import torchvision
from util import train_collate_fn
import argparse
from PIL import Image


# ========== 新增：多层特征发散损失（编码器 + 投影器） ==========
class MultiLevelFeatureDivergenceLoss(nn.Module):
    """
    多层特征发散损失 - 同时攻击编码器和投影器
    参考UCA论文：alpha_e=0.4, alpha_p=0.6
    """
    def __init__(self, clip_encoder, alpha_e=0.4, alpha_p=0.6):
        super(MultiLevelFeatureDivergenceLoss, self).__init__()
        self.clip_encoder = clip_encoder
        self.alpha_e = alpha_e  # 编码器层权重
        self.alpha_p = alpha_p  # 投影器层权重
        
    def get_encoder_features(self, images):
        """获取编码器输出特征"""
        return self.clip_encoder.encode_img(images)
    
    def get_projector_features(self, images):
        """获取投影器特征（L2归一化后的特征）"""
        encoder_feat = self.clip_encoder.encode_img(images)
        # 投影器特征 = L2归一化
        projector_feat = F.normalize(encoder_feat, p=2, dim=1)
        return projector_feat
    
    def forward(self, clean_images, adv_images):
        """
        计算多层特征发散损失
        """
        # 编码器层
        enc_clean = self.get_encoder_features(clean_images)
        enc_adv = self.get_encoder_features(adv_images)
        cos_enc = F.cosine_similarity(enc_clean, enc_adv, dim=1).mean()
        
        # 投影器层
        proj_clean = self.get_projector_features(clean_images)
        proj_adv = self.get_projector_features(adv_images)
        cos_proj = F.cosine_similarity(proj_clean, proj_adv, dim=1).mean()
        
        # 加权组合（UCA论文公式）
        fdl_loss = self.alpha_e * cos_enc + self.alpha_p * cos_proj
        
        return fdl_loss
# ========== 添加结束 ==========


# ========== 备选：多尺度+多层组合版本 ==========
class MultiScaleMultiLevelFDL(nn.Module):
    """
    组合版本：多尺度 + 多层
    更强悍的特征发散攻击
    """
    def __init__(self, clip_encoder, scales=[1.0, 0.75, 0.5], alpha_e=0.4, alpha_p=0.6):
        super(MultiScaleMultiLevelFDL, self).__init__()
        self.clip_encoder = clip_encoder
        self.scales = scales
        self.alpha_e = alpha_e
        self.alpha_p = alpha_p
        
    def forward(self, clean_images, adv_images):
        total_loss = 0.0
        valid_scales = 0
        
        for scale in self.scales:
            if scale != 1.0:
                new_size = int(224 * scale)
                clean_resized = F.interpolate(clean_images, size=(new_size, new_size), 
                                              mode='bilinear', align_corners=False)
                adv_resized = F.interpolate(adv_images, size=(new_size, new_size),
                                            mode='bilinear', align_corners=False)
            else:
                clean_resized = clean_images
                adv_resized = adv_images
            
            # 编码器层
            enc_clean = self.clip_encoder.encode_img(clean_resized)
            enc_adv = self.clip_encoder.encode_img(adv_resized)
            cos_enc = F.cosine_similarity(enc_clean, enc_adv, dim=1).mean()
            
            # 投影器层
            proj_clean = F.normalize(enc_clean, p=2, dim=1)
            proj_adv = F.normalize(enc_adv, p=2, dim=1)
            cos_proj = F.cosine_similarity(proj_clean, proj_adv, dim=1).mean()
            
            # 加权组合
            scale_loss = self.alpha_e * cos_enc + self.alpha_p * cos_proj
            total_loss += scale_loss
            valid_scales += 1
        
        return total_loss / valid_scales
# ========== 添加结束 ==========


class DirectMatchingLoss(nn.Module):
    def __init__(self):
        super(DirectMatchingLoss, self).__init__()

    def forward(self, image_features, text_features):
        cos_sim = torch.cosine_similarity(image_features, text_features, dim=-1)
        loss = -cos_sim.mean()
        return loss


class BiContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(BiContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, image_features, text_features):
        image_features = F.normalize(image_features, p=2, dim=1)
        text_features = F.normalize(text_features, p=2, dim=1)

        cos_sim = torch.matmul(image_features, text_features.t()) / self.temperature
        labels = torch.eye(cos_sim.size(0), device=cos_sim.device)

        loss_i2t = -torch.sum(labels * F.log_softmax(cos_sim, dim=1), dim=1).mean()
        loss_t2i = -torch.sum(labels * F.log_softmax(cos_sim.t(), dim=1), dim=1).mean()

        loss = (loss_i2t + loss_t2i) / 2
        avg_similarity = torch.diag(torch.matmul(image_features, text_features.t())).mean()

        return loss, avg_similarity


def cycle(iterable):
    while True:
        for x in iterable:
            yield x


def select_criterion(args, criterion, embed_adv, embed_tar):
    if args.criterion == 'BiContrastiveLoss':
        loss, observer = criterion(embed_adv, embed_tar)
    elif args.criterion == 'Cosine':
        loss = criterion(embed_adv, embed_tar)
        observer = -loss
    else:
        raise NameError
    return loss, observer


class NuScenesDataset(Dataset):
    def __init__(self, ann_path, img_dir, transform=None):
        with open(ann_path, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, dict):
            self.annotations = []
            for filename, caption in data.items():
                self.annotations.append({
                    'image': filename,
                    'caption': caption
                })
        else:
            self.annotations = data
            
        self.img_dir = img_dir
        self.transform = transform
        print(f"Loaded {len(self.annotations)} annotations")
        
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_path = os.path.join(self.img_dir, ann['image'])
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        caption = ann['caption']
        if isinstance(caption, list):
            caption = caption[0]
        
        return {
            'image': image,
            'text_input': caption,
        }


def make_dataloader(args, batch_size, rank, world_size):
    """使用nuScenes数据集"""
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    
    ann_paths_to_try = [
        '/root/autodl-tmp/AnyAttack/nuscenes/1_nuscenes_captions.json',
        os.path.join(args.data_dir, '../AnyAttack/nuscenes/1_nuscenes_captions.json'),
    ]
    
    ann_path = None
    for p in ann_paths_to_try:
        if os.path.exists(p):
            ann_path = p
            break
    
    if ann_path is None:
        raise FileNotFoundError(f"Cannot find annotation file. Tried: {ann_paths_to_try}")
    
    img_dir = '/root/autodl-tmp/nuscenes_mini/'
    
    train_dataset = NuScenesDataset(ann_path, img_dir, transform=transform)
    
    print(f"[Rank {rank}] Loaded {len(train_dataset)} images")
    print(f"[Rank {rank}] Annotation: {ann_path}")
    print(f"[Rank {rank}] Image dir: {img_dir}")
    
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank
    )
    
    train_data_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        num_workers=4, 
        pin_memory=True, 
        shuffle=False,
        sampler=train_sampler, 
        collate_fn=train_collate_fn,
        drop_last=True
    )
    
    imagenet_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    
    class FlatImageDataset(Dataset):
        def __init__(self, root, transform=None):
            self.root = root
            self.transform = transform
            self.images = [os.path.join(root, f) for f in os.listdir(root) 
                          if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            print(f"[Rank {rank}] Found {len(self.images)} random images in {root}")
            
        def __len__(self):
            return len(self.images)
        
        def __getitem__(self, idx):
            img = Image.open(self.images[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img, 0
    
    random_dataset = FlatImageDataset(args.imagenet, transform=imagenet_transform)
    
    random_sampler = torch.utils.data.distributed.DistributedSampler(
        random_dataset, num_replicas=world_size, rank=rank
    )
    
    data_loader_imagenet = DataLoader(
        random_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=4, 
        pin_memory=True, 
        drop_last=True, 
        sampler=random_sampler
    )
    
    return train_data_loader, data_loader_imagenet


def train(args):
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f'cuda:{rank}')
    torch.cuda.set_device(device)

    clip_encoder = CLIPEncoder('ViT-B/32').to(device)
    decoder = Decoder(embed_dim=512).to(device)

    # Models for auxiliary loss computation
    eva_encoder = timm.create_model("hf_hub:timm/eva02_large_patch14_448.mim_m38m_ft_in1k", num_classes=0,
                                    pretrained=True).to(device).eval()
    imagenet_encoder = torchvision.models.vit_b_16(pretrained=True).to(device).eval()
    imagenet_encoder.head = torch.nn.Identity()

    if args.checkpoint != 'scratch':
        checkpoint = torch.load(args.checkpoint, map_location=device)
        decoder.load_state_dict(checkpoint['decoder_state_dict'])
        print(f"[Rank {rank}] Loaded pretrained checkpoint from {args.checkpoint}")

    decoder = DDP(decoder, device_ids=[rank])

    optimizer = torch.optim.AdamW(decoder.parameters(), args.lr)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5000, T_mult=1)
    scaler = GradScaler()

    if args.criterion == 'BiContrastiveLoss':
        criterion = BiContrastiveLoss()
    elif args.criterion == 'Cosine':
        criterion = DirectMatchingLoss()
    else:
        raise ValueError

    # ========== 初始化多层FDL损失 ==========
    if args.fdl_weight > 0:
        if args.fdl_version == 'multilevel':
            fdl_criterion = MultiLevelFeatureDivergenceLoss(
                clip_encoder, 
                alpha_e=args.fdl_alpha_e, 
                alpha_p=args.fdl_alpha_p
            )
        else:
            scales = [float(s) for s in args.fdl_scales.split(',')]
            fdl_criterion = MultiScaleMultiLevelFDL(
                clip_encoder, 
                scales=scales,
                alpha_e=args.fdl_alpha_e, 
                alpha_p=args.fdl_alpha_p
            )
        print(f"[Rank {rank}] FDL enabled: version={args.fdl_version}, weight={args.fdl_weight}")
        print(f"[Rank {rank}]   alpha_e={args.fdl_alpha_e}, alpha_p={args.fdl_alpha_p}")
    # ========== 添加结束 ==========

    train_loader, data_loader_imagenet = make_dataloader(args, args.batch_size, rank, world_size)
    data_loader_imagenet_cycle = cycle(data_loader_imagenet)

    for epoch in range(args.epoch):
        total_loss = 0
        total_observer_clip = 0
        total_observer_eva = 0
        total_observer_imagenet = 0
        total_fdl_loss = 0
        global_step = 0

        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(device)

            with autocast():
                optimizer.zero_grad()

                with torch.no_grad():
                    embed_tar = clip_encoder.encode_img(images)
                    images_ori, _ = next(data_loader_imagenet_cycle)
                    images_ori = images_ori.to(device)

                    images_eva = F.interpolate(images, size=(448, 448), mode='bilinear')
                    embed_tar_eva = eva_encoder(images_eva)
                    embed_tar_imagenet = imagenet_encoder(images)

                noise = decoder(embed_tar)
                noise = torch.clamp(noise, -args.eps, args.eps)
                images_adv = torch.clamp(noise + images_ori, 0, 1)

                embed_adv = clip_encoder.encode_img(images_adv)

                images_adv_eva = F.interpolate(images_adv, size=(448, 448), mode='bilinear')
                embed_adv_eva = eva_encoder(images_adv_eva)
                embed_adv_imagenet = imagenet_encoder(images_adv)

                loss, observer_clip = select_criterion(args, criterion, embed_adv, embed_tar)
                loss_eva, observer_eva = select_criterion(args, criterion, embed_adv_eva, embed_tar_eva)
                loss_imagenet, observer_imagenet = select_criterion(args, criterion, embed_adv_imagenet, embed_tar_imagenet)

                total_loss_combined = loss + loss_eva + loss_imagenet
                
                # ========== 添加多层FDL损失 ==========
                if args.fdl_weight > 0:
                    fdl_loss = fdl_criterion(images, images_adv)
                    total_loss_combined = total_loss_combined + args.fdl_weight * fdl_loss
                    total_fdl_loss += fdl_loss.item()
                # ========== 添加结束 ==========

                scaler.scale(total_loss_combined).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += total_loss_combined.item()
                total_observer_clip += observer_clip.item()
                total_observer_eva += observer_eva.item()
                total_observer_imagenet += observer_imagenet.item()
                global_step += 1
                scheduler.step()

            if batch_idx % 10 == 0 and rank == 0:
                avg_loss = total_loss / global_step
                avg_observer_clip = total_observer_clip / global_step
                avg_observer_eva = total_observer_eva / global_step
                avg_observer_imagenet = total_observer_imagenet / global_step
                current_lr = optimizer.param_groups[0]['lr']
                
                if args.fdl_weight > 0:
                    avg_fdl_loss = total_fdl_loss / global_step
                    print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {avg_loss:.6f}, '
                          f'FDL Loss: {avg_fdl_loss:.6f}, '
                          f'CLIP Sim: {avg_observer_clip:.4f}, '
                          f'EVA Sim: {avg_observer_eva:.4f}, '
                          f'ImageNet Sim: {avg_observer_imagenet:.4f}, lr: {current_lr}')
                else:
                    print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {avg_loss:.6f}, '
                          f'CLIP Sim: {avg_observer_clip:.4f}, '
                          f'EVA Sim: {avg_observer_eva:.4f}, '
                          f'ImageNet Sim: {avg_observer_imagenet:.4f}, lr: {current_lr}')

        avg_loss = total_loss / global_step
        if rank == 0:
            print(f"Epoch {epoch} finished, Training Loss: {avg_loss:.6f}")

        torch.save({
            'epoch': epoch,
            'global_step': global_step,
            'decoder_state_dict': decoder.module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
        }, f"checkpoints/fdl_{args.fdl_version}_{args.criterion}_epoch{epoch}.pt")

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/root/autodl-tmp/nuscenes_mini/")
    parser.add_argument("--dataset", type=str, default="nuscenes")
    parser.add_argument("--epoch", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eps", type=float, default=16 / 255)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--checkpoint", type=str, default='checkpoints/pre-trained.pt')
    parser.add_argument("--criterion", type=str, default='Cosine')
    parser.add_argument("--imagenet", type=str, default='/root/autodl-tmp/clean_split/nuscenes/')
    parser.add_argument("--cache_path", type=str, default='/root/autodl-tmp/cache')
    
    # ========== FDL参数 ==========
    parser.add_argument("--fdl_weight", type=float, default=0.3, 
                        help="Weight for Feature Divergence Loss")
    parser.add_argument("--fdl_version", type=str, default='multilevel', 
                        choices=['multilevel', 'multiscale_multilevel'],
                        help="FDL version")
    parser.add_argument("--fdl_scales", type=str, default='1.0,0.75,0.5',
                        help="Scales for multiscale version")
    parser.add_argument("--fdl_alpha_e", type=float, default=0.4,
                        help="Weight for encoder layer (UCA: 0.4)")
    parser.add_argument("--fdl_alpha_p", type=float, default=0.6,
                        help="Weight for projector layer (UCA: 0.6)")
    # ========== 添加结束 ==========
    
    args = parser.parse_args()

    os.makedirs("checkpoints", exist_ok=True)
    registry.mapping["paths"]["cache_root"] = args.cache_path

    train(args)