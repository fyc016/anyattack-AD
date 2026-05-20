import os
import shutil

val_dir = "/root/autodl-tmp/ILSVRC2012/val/"
label_file = "ILSVRC2012_validation_ground_truth.txt"

with open(label_file) as f:
    labels = [int(x.strip()) for x in f.readlines()]

images = sorted(os.listdir(val_dir))

for img, label in zip(images, labels):
    class_dir = os.path.join(val_dir, str(label))
    os.makedirs(class_dir, exist_ok=True)
    shutil.move(
        os.path.join(val_dir, img),
        os.path.join(class_dir, img)
    )