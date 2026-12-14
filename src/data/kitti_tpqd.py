import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# Mapping from raw KITTI class names to (exit1_id, exit2_id, exit3_id)
KITTI_TO_TPQD: Dict[str, Tuple[int, int, int]] = {
    "FreeSpace":      (0, 0, 0),
    "Misc":           (1, 1, 1),  # Static/avoidable road objects
    "Car":            (1, 2, 2),
    "Van":            (1, 2, 2),
    "Truck":          (1, 2, 3),
    "Tram":           (1, 2, 3),
    "Cyclist":        (1, 2, 4),
    "Pedestrian":     (1, 2, 5),
    "Person_sitting": (1, 2, 5),
}


def boxes_overlap(box_a: List[float], box_b: List[float]) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (ax2 <= bx1 or ax1 >= bx2 or ay2 <= by1 or ay1 >= by2)


class KittiTPQDDataset(Dataset):
    """Extracts object crops and non-overlapping FreeSpace patches from KITTI."""

    def __init__(
        self,
        kitti_root: str,
        split_ids: List[str],
        img_size: int = 224,
        pad_ratio: float = 0.15,
        neg_samples_per_img: int = 2,
        is_train: bool = True,
    ):
        self.img_dir = Path(kitti_root) / "training" / "image_2"
        self.lbl_dir = Path(kitti_root) / "training" / "label_2"
        self.pad_ratio = pad_ratio
        self.samples: List[Tuple[Path, List[float], Tuple[int, int, int]]] = []

        for sample_id in split_ids:
            img_path = self.img_dir / f"{sample_id}.png"
            lbl_path = self.lbl_dir / f"{sample_id}.txt"
            if not img_path.exists() or not lbl_path.exists():
                continue

            gt_boxes: List[List[float]] = []
            with open(lbl_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    cls_name = parts[0]
                    bbox = [float(x) for x in parts[4:8]]  # x1, y1, x2, y2
                    if cls_name != "DontCare":
                        gt_boxes.append(bbox)
                    if cls_name in KITTI_TO_TPQD:
                        # Filter tiny far-away boxes (< 20px)
                        if (bbox[2] - bbox[0]) >= 20 and (bbox[3] - bbox[1]) >= 20:
                            self.samples.append((img_path, bbox, KITTI_TO_TPQD[cls_name]))

            # Sample FreeSpace patches from lower half of frame (road plane)
            # Standard KITTI image size is ~1242x375
            added_neg = 0
            for _ in range(neg_samples_per_img * 10):
                if added_neg >= neg_samples_per_img:
                    break
                w, h = random.randint(64, 160), random.randint(64, 160)
                x1 = random.randint(0, max(1, 1220 - w))
                y1 = random.randint(170, max(171, 370 - h))
                cand = [float(x1), float(y1), float(x1 + w), float(y1 + h)]
                if not any(boxes_overlap(cand, b) for b in gt_boxes):
                    self.samples.append((img_path, cand, KITTI_TO_TPQD["FreeSpace"]))
                    added_neg += 1

        aug = [transforms.ToPILImage(), transforms.Resize((img_size, img_size))]
        if is_train:
            aug.extend([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            ])
        aug.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.transform = transforms.Compose(aug)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, bbox, targets = self.samples[idx]
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W, _ = img.shape

        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        px1 = max(0, int(x1 - bw * self.pad_ratio))
        py1 = max(0, int(y1 - bh * self.pad_ratio))
        px2 = min(W, int(x2 + bw * self.pad_ratio))
        py2 = min(H, int(y2 + bh * self.pad_ratio))

        crop = img[py1:py2, px1:px2]
        tensor_x = self.transform(crop)
        y_exit1 = torch.tensor(targets[0], dtype=torch.long)
        y_exit2 = torch.tensor(targets[1], dtype=torch.long)
        y_exit3 = torch.tensor(targets[2], dtype=torch.long)
        return tensor_x, (y_exit1, y_exit2, y_exit3)
