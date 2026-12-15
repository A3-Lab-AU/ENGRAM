"""
Adapted from: https://github.com/mariodoebler/test-time-adaptation
"""
import os
from PIL import Image
from torch.utils.data import Dataset


class ImageList(Dataset):
    def __init__(self, image_root, label_files, transform=None):
        self.image_root = image_root
        self.transform = transform

        # list of <image path, class label, domain name> items
        self.samples = []
        for label_file in label_files:
            with open(label_file, "r") as file:
                for line in file:
                    if line.strip():
                        img_file, label = line.strip().split()
                        self.samples.append((os.path.join(image_root, *img_file.split("/")), int(label), img_file.split("/")[0]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, domain = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)

        return img, label, domain, img_path
