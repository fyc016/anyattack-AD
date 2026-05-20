from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
import torch, json, os
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ["HF_HOME"] = "/root/autodl-tmp/.cache/huggingface"
os.environ['TRANSFORMERS_CACHE'] = '/root/autodl-tmp/.cache/'
os.environ['TORCH_HOME'] = '/root/autodl-tmp/.cache/'


processor = Blip2Processor.from_pretrained("/root/autodl-tmp/blip2-opt-2.7b",use_fast=False)
model = Blip2ForConditionalGeneration.from_pretrained(
    "/root/autodl-tmp/blip2-opt-2.7b", torch_dtype=torch.float16
).to("cuda")

BATCH_SIZE = 8
IMG_DIR = '/root/autodl-tmp/nuscenes_mini'
# captions = {}
# for fname in os.listdir(IMG_DIR):
#     img = Image.open(os.path.join(IMG_DIR, fname)).convert('RGB')
#     inputs = processor(images=img, return_tensors="pt").to("cuda", torch.float16)
#     ids = model.generate(**inputs, max_new_tokens=50)
#     caption = processor.decode(ids[0], skip_special_tokens=True).strip()
#     captions[fname] = caption

# ── Dataset ──────────────────────────────────────────────────────────────────
class ImageDataset(Dataset):
    def __init__(self, img_dir):
        self.img_dir = img_dir
        self.fnames = os.listdir(img_dir)

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        fname = self.fnames[idx]
        img = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
        return fname, img

# ── Collate：用 processor 统一 padding ───────────────────────────────────────
def collate_fn(batch):
    fnames, imgs = zip(*batch)
    inputs = processor(images=list(imgs), return_tensors="pt", padding=True)
    return fnames, inputs

# ── 推理 ─────────────────────────────────────────────────────────────────────
dataset = ImageDataset(IMG_DIR)
loader  = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn,
                     num_workers=4, pin_memory=True)

captions = {}
model.eval()
with torch.no_grad():
    for fnames, inputs in loader:
        inputs = {k: v.to("cuda", torch.float16) for k, v in inputs.items()}
        ids = model.generate(**inputs, max_new_tokens=50)
        for fname, id_seq in zip(fnames, ids):
            captions[fname] = processor.decode(id_seq, skip_special_tokens=True).strip()

with open('1_nuscenes_captions.json', 'w') as f:
    json.dump(captions, f)