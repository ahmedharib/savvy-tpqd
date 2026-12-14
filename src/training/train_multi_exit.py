import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.kitti_tpqd import KittiTPQDDataset
from src.models.branchy_resnet import BranchyResNet34


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kitti_root = "data/kitti"

    all_ids = sorted([p.stem for p in (Path(kitti_root) / "training" / "image_2").glob("*.png")])
    split_idx = int(0.85 * len(all_ids))
    train_ids, val_ids = all_ids[:split_idx], all_ids[split_idx:]

    train_ds = KittiTPQDDataset(kitti_root, train_ids, is_train=True)
    val_ds = KittiTPQDDataset(kitti_root, val_ids, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    model = BranchyResNet34(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    weights = (0.30, 0.30, 0.40)
    best_val_acc3 = 0.0

    for epoch in range(1, 16):
        model.train()
        total_loss = 0.0
        for x, (y1, y2, y3) in train_loader:
            x, y1, y2, y3 = x.to(device), y1.to(device), y2.to(device), y3.to(device)
            optimizer.zero_grad()
            out1, out2, out3 = model.forward_all(x)
            loss = (
                weights[0] * criterion(out1, y1)
                + weights[1] * criterion(out2, y2)
                + weights[2] * criterion(out3, y3)
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        # Validation across all 3 exits
        model.eval()
        correct = [0, 0, 0]
        total = 0
        with torch.no_grad():
            for x, (y1, y2, y3) in val_loader:
                x, y1, y2, y3 = x.to(device), y1.to(device), y2.to(device), y3.to(device)
                o1, o2, o3 = model.forward_all(x)
                correct[0] += (o1.argmax(1) == y1).sum().item()
                correct[1] += (o2.argmax(1) == y2).sum().item()
                correct[2] += (o3.argmax(1) == y3).sum().item()
                total += x.size(0)

        acc1, acc2, acc3 = [c / total * 100.0 for c in correct]
        print(
            f"Epoch {epoch:02d} | Loss: {total_loss/len(train_loader):.4f} | "
            f"Exit1 Acc: {acc1:.2f}% | Exit2 Acc: {acc2:.2f}% | Exit3 Acc: {acc3:.2f}%"
        )

        if acc3 > best_val_acc3:
            best_val_acc3 = acc3
            os.makedirs("checkpoints", exist_ok=True)
            torch.save(model.state_dict(), "checkpoints/branchy_resnet34_best.pth")


if __name__ == "__main__":
    train()
