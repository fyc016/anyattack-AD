# finetune_nu_wasserstein.py - 修复版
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


# ========== 简化版Wasserstein风格正则化 ==========
class WassersteinRegularization(nn.Module):
    """
    简化的Wasserstein风格正则化
    通过空间梯度损失鼓励扰动平滑（像素移动而非改变）
    """
    def __init__(self, weight=0.01):
        super(WassersteinRegularization, self).__init__()
        self.weight = weight
        
    def forward(self, noise):
        """
        noise: [B, C, H, W] 扰动图像，值范围 [-eps, eps]
        """
        # 水平方向梯度（相邻像素差异）
        grad_h = torch.abs(noise[:, :, 1:, :] - noise[:, :, :-1, :])
        # 垂直方向梯度
        grad_w = torch.abs(noise[:, :, :, 1:] - noise[:, :, :, :-1])
        
        # 总变分损失（鼓励平滑）
        tv_loss = grad_h.mean() + grad_w.mean()
        
        return self.weight * tv_loss


class WassersteinRegWithSmooth(nn.Module):
    """
    带平滑预处理的Wasserstein正则化
    """
    def __init__(self, weight=0.01, smooth_kernel=3):
        super(WassersteinRegWithSmooth, self).__init__()
        self.weight = weight
        self.smooth_kernel = smooth_kernel
        
    def smooth(self, x):
        """简单平均池化平滑"""
        if self.smooth_kernel > 1:
            kernel_size = self.smooth_kernel
            padding = kernel_size // 2
            # 使用平均池化作为平滑
            x = F.avg_pool2d(x, kernel_size, stride=1, padding=padding)
        return x
    
    def forward(self, noise):
        # 先平滑再计算梯度损失
        noise_smooth = self.smooth(noise)
        
        grad_h = torch.abs(noise_smooth[:, :, 1:, :] - noise_smooth[:, :, :-1, :])
        grad_w = torch.abs(noise_smooth[:, :, :, 1:] - noise_smooth[:, :, :, :-1])
        tv_loss = grad_h.mean() + grad_w.mean()
        
        return self.weight * tv_loss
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

    # ========== 初始化Wasserstein正则化（简化版） ==========
    if args.wasserstein_smooth:
        wasserstein_reg = WassersteinRegWithSmooth(
            weight=args.wasserstein_weight,
            smooth_kernel=args.wasserstein_kernel
        ).to(device)
    else:
        wasserstein_reg = WassersteinRegularization(
            weight=args.wasserstein_weight
        ).to(device)
    
    print(f"[Rank {rank}] Wasserstein regularization: weight={args.wasserstein_weight}, smooth={args.wasserstein_smooth}")
    # ========== 添加结束 ==========

    train_loader, data_loader_imagenet = make_dataloader(args, args.batch_size, rank, world_size)
    data_loader_imagenet_cycle = cycle(data_loader_imagenet)

    for epoch in range(args.epoch):
        total_loss = 0
        total_observer_clip = 0
        total_observer_eva = 0
        total_observer_imagenet = 0
        total_wasserstein_loss = 0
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
                
                # ========== 添加Wasserstein正则化损失 ==========
                wasserstein_loss = wasserstein_reg(noise)
                total_loss_combined = total_loss_combined + wasserstein_loss
                total_wasserstein_loss += wasserstein_loss.item()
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
                avg_wasserstein = total_wasserstein_loss / global_step
                current_lr = optimizer.param_groups[0]['lr']

                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {avg_loss:.6f}, '
                      f'Wasser: {avg_wasserstein:.6f}, '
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
        }, f"checkpoints/wasserstein_{args.criterion}_epoch{epoch}.pt")

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/root/autodl-tmp/nuscenes_mini/")
    parser.add_argument("--dataset", type=str, default="nuscenes")
    parser.add_argument("--epoch", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eps", type=float, default=16 / 255)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--checkpoint", type=str, default='checkpoints/3_nuscenes_Bi.pt')
    parser.add_argument("--criterion", type=str, default='BiContrastiveLoss')
    parser.add_argument("--imagenet", type=str, default='/root/autodl-tmp/clean_split/nuscenes/')
    parser.add_argument("--cache_path", type=str, default='/root/autodl-tmp/cache')
    
    # ========== Wasserstein扰动参数（简化版） ==========
    parser.add_argument("--wasserstein_weight", type=float, default=0.01,
                        help="Weight for Wasserstein regularization")
    parser.add_argument("--wasserstein_smooth", action='store_true', default=False,
                        help="Apply smoothing before gradient computation")
    parser.add_argument("--wasserstein_kernel", type=int, default=3,
                        help="Kernel size for smoothing (only when smooth=True)")
    # ========== 添加结束 ==========
    
    args = parser.parse_args()

    os.makedirs("checkpoints", exist_ok=True)
    registry.mapping["paths"]["cache_root"] = args.cache_path

    train(args)