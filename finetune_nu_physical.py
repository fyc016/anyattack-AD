# finetune_physical.py - 基于 finetune_nu1.py 添加物理约束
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


# ========== 新增：非可打印性损失（物理约束）==========
class NonPrintabilityLoss(nn.Module):
    """约束扰动颜色在可打印范围内"""
    def __init__(self, threshold=0.05):
        super(NonPrintabilityLoss, self).__init__()
        # 常用打印机颜色（RGB值归一化到0-1）
        printable_colors = torch.tensor([
            [0.0, 0.0, 0.0],     # 黑色
            [1.0, 1.0, 1.0],     # 白色
            [1.0, 0.0, 0.0],     # 红色
            [0.0, 1.0, 0.0],     # 绿色
            [0.0, 0.0, 1.0],     # 蓝色
            [1.0, 1.0, 0.0],     # 黄色
            [1.0, 0.0, 1.0],     # 品红
            [0.0, 1.0, 1.0],     # 青色
            [0.5, 0.5, 0.5],     # 灰色
            [0.5, 0.0, 0.0],     # 暗红
            [0.0, 0.5, 0.0],     # 暗绿
            [0.0, 0.0, 0.5],     # 暗蓝
        ], dtype=torch.float32)
        self.register_buffer('printable_colors', printable_colors)
        self.threshold = threshold
    
    def forward(self, noise):
        # noise: [B, 3, H, W]，值范围 [-eps, eps]
        # 将噪声范围映射到 [0, 1] 以便与可打印颜色比较
        # 注意：扰动添加到随机图像上，最终图像 = random_img + noise
        # 这里直接约束噪声值在合理范围内
        
        # 计算噪声像素到最近可打印颜色（相对中性灰）的距离
        # 简化版本：约束噪声的L2范数，使其不易产生不可打印颜色
        # 更精确的约束需要知道随机图像的值
        
        # 简化：直接约束噪声的方差和均值
        noise_mean = noise.mean()
        noise_std = noise.std()
        
        # 鼓励噪声集中在可打印颜色附近
        # 当噪声值接近0时，原始图像颜色保持不变，更容易打印
        l2_norm = torch.norm(noise.view(noise.size(0), -1), dim=1).mean()
        
        # 返回正则化损失
        return 0.01 * l2_norm + 0.001 * torch.abs(noise_mean)


class NonPrintabilityLossV2(nn.Module):
    """更精确的NPS损失 - 推荐使用"""
    def __init__(self, threshold=0.05):
        super(NonPrintabilityLossV2, self).__init__()
        # 可打印颜色
        printable_colors = torch.tensor([
            [0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255],
            [255, 255, 0], [255, 0, 255], [0, 255, 255], [128, 128, 128],
            [255, 128, 0], [128, 0, 128], [0, 128, 128]
        ], dtype=torch.float32) / 255.0
        self.register_buffer('printable_colors', printable_colors)
        self.threshold = threshold
    
    def forward(self, noise, random_img):
        # 计算最终图像 = random_img + noise
        final_img = torch.clamp(random_img + noise, 0, 1)
        
        # 将图像像素重塑为 [B*H*W, 3]
        pixels = final_img.permute(0, 2, 3, 1).reshape(-1, 3)
        
        # 计算每个像素到最近可打印颜色的距离
        distances = torch.cdist(pixels, self.printable_colors)
        min_distances = distances.min(dim=1)[0]
        
        # 距离超过阈值的像素视为不可打印
        non_printable_mask = (min_distances > self.threshold).float()
        
        return non_printable_mask.mean()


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

    # ========== 新增：初始化物理约束损失 ==========
    nps_criterion = NonPrintabilityLossV2().to(device)

    train_loader, data_loader_imagenet = make_dataloader(args, args.batch_size, rank, world_size)
    data_loader_imagenet_cycle = cycle(data_loader_imagenet)

    start_epoch = 0
    for epoch in range(start_epoch, args.epoch):
        total_loss = 0
        total_observer_clip = 0
        total_observer_eva = 0
        total_observer_imagenet = 0
        total_nps_loss = 0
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

                # ========== 新增：计算物理约束损失 ==========
                nps_loss = nps_criterion(noise, images_ori)
                
                # 总损失 = 对抗损失 + 物理约束损失
                total_loss_combined = loss + loss_eva + loss_imagenet + args.nps_weight * nps_loss

                scaler.scale(total_loss_combined).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += total_loss_combined.item()
                total_observer_clip += observer_clip.item()
                total_observer_eva += observer_eva.item()
                total_observer_imagenet += observer_imagenet.item()
                total_nps_loss += nps_loss.item()
                global_step += 1
                scheduler.step()

            if batch_idx % 10 == 0 and rank == 0:
                avg_loss = total_loss / global_step
                avg_observer_clip = total_observer_clip / global_step
                avg_observer_eva = total_observer_eva / global_step
                avg_observer_imagenet = total_observer_imagenet / global_step
                avg_nps_loss = total_nps_loss / global_step
                current_lr = optimizer.param_groups[0]['lr']

                print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {avg_loss:.6f}, '
                      f'NPS Loss: {avg_nps_loss:.6f}, '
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
        }, f"checkpoints/physical_{args.criterion}_epoch{epoch}.pt")

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/root/autodl-tmp/nuscenes_mini/")
    parser.add_argument("--dataset", type=str, default="nuscenes")
    parser.add_argument("--epoch", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eps", type=float, default=16 / 255)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--checkpoint", type=str, default='/root/autodl-tmp/AnyAttack/checkpoints/pre-trained.pt')
    parser.add_argument("--criterion", type=str, default='Cosine')
    parser.add_argument("--imagenet", type=str, default='/root/autodl-tmp/clean_split/nuscenes/')
    parser.add_argument("--cache_path", type=str, default='/root/autodl-tmp/cache')
    # ========== 新增：物理约束权重参数 ==========
    parser.add_argument("--nps_weight", type=float, default=0.1, help="Weight for non-printability loss")
    
    args = parser.parse_args()

    os.makedirs("checkpoints", exist_ok=True)
    registry.mapping["paths"]["cache_root"] = args.cache_path

    train(args)