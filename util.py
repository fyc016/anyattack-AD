import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from PIL import Image
from torch.utils.data import Dataset
import os
import torchvision.transforms as transforms


def cycle(iterable):
    while True:
        for x in iterable:
            yield x


class EvalDataset(Dataset):
    def __init__(self, data_list, image_dir):
        self.data_list = data_list
        self.image_dir = image_dir
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))  # ImageNet标准化
        ])

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]

        # 加载图像
        image_path = os.path.join(self.image_dir, item['image'])
        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        # 获取caption
        captions = item['caption']

        return {
            'images': image,
            'captions': captions
        }

def filter_dataset(dataset):
    filtered_annotations = [ann for ann in dataset.annotation if ann['label'] != 'entailment']
    dataset.annotation = filtered_annotations
    return dataset

def train_collate_fn(batch):
    # 过滤掉 None 值
    batch = [item for item in batch if item is not None]
    
    if len(batch) == 0:
        # 修改1：返回虚拟批次而不是 None
        dummy_image = torch.zeros((3, 224, 224))
        return {
            'image': dummy_image.unsqueeze(0),
            'caption': ['']
        }
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    images = []
    captions = []
    
    for item in batch:
        if not isinstance(item, dict):
            print(f"Warning: item is not a dict: {type(item)}")
            continue
            
        if 'image' not in item:
            print(f"Warning: 'image' key not found in item: {item.keys()}")
            continue
            
        image = item['image']
        
        if image is None:
            print("Warning: image is None, skipping")
            continue
            
        caption = item.get('caption', item.get('text_input', ''))
        
        if isinstance(image, Image.Image):
            image = transform(image)
        elif isinstance(image, torch.Tensor):
            if image.dim() == 3 and image.shape[0] != 3:
                pass
        else:
            print(f"Warning: unexpected image type: {type(image)}")
            continue

        images.append(image)
        captions.append(caption)
    
    # 修改2：返回虚拟批次而不是 None
    if len(images) == 0:
        dummy_image = torch.zeros((3, 224, 224))
        return {
            'image': dummy_image.unsqueeze(0),
            'caption': ['']
        }
    
    images = torch.stack(images)

    return {
        'image': images,
        'caption': captions
    }
    
def eval_collate_fn(batch):
    # 定义图像转换
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))  # ImageNet标准化
    ])

    images = []
    captions = []
    for item in batch:
        image = item['image']
        caption = item['text_input']

        # 转换图像
        if isinstance(image, Image.Image):
            image = transform(image)

        images.append(image)
        captions.append(caption)

    # 将图像堆叠成一个批次
    images = torch.stack(images)

    return {
        'image': images,
        'caption': captions
    }


def custom_collate(batch):
    images = torch.stack([item['images'] for item in batch])
    captions = [item['captions'] for item in batch]

    # 获取每个样本的caption数量
    caption_lengths = [len(c) for c in captions]

    return {
        'images': images,
        'captions': captions,
        'caption_lengths': caption_lengths
    }
