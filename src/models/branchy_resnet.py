import torch
import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34


class EarlyExitHead(nn.Module):
    """Lightweight spatial reduction + MLP classifier attached at intermediate blocks."""

    def __init__(self, in_channels: int, num_classes: int, hidden_dim: int = 128):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.branch(feat)


class BranchyResNet34(nn.Module):
    """
    3-Exit Perception Network aligned with Savvy's TPQD Semantic Hierarchy:
      - Exit 1 (after layer1): L1 Binary Obstacle vs. FreeSpace (2 classes)
      - Exit 2 (after layer2): L4-L5 Static/Avoidable vs. Dynamic Hazard (3 classes)
      - Exit 3 (after layer4): L6-L7 Fine-Grained Semantic Classification (6 classes)
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1  # Output: (B, 64, 56, 56)
        self.layer2 = backbone.layer2  # Output: (B, 128, 28, 28)
        self.layer3 = backbone.layer3  # Output: (B, 256, 14, 14)
        self.layer4 = backbone.layer4  # Output: (B, 512, 7, 7)

        # Intermediate and final exit heads
        self.exit1_head = EarlyExitHead(in_channels=64, num_classes=2, hidden_dim=64)
        self.exit2_head = EarlyExitHead(in_channels=128, num_classes=3, hidden_dim=128)
        self.exit3_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 6),
        )

    def forward_all(self, x: torch.Tensor):
        """Runs all 3 exits simultaneously for joint training."""
        x = self.stem(x)
        f1 = self.layer1(x)
        out1 = self.exit1_head(f1)

        f2 = self.layer2(f1)
        out2 = self.exit2_head(f2)

        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        out3 = self.exit3_head(f4)

        return out1, out2, out3

    def forward_exit(self, x: torch.Tensor, exit_id: int) -> torch.Tensor:
        """Executes strictly up to exit_id and halts to guarantee bounded latency."""
        x = self.stem(x)
        f1 = self.layer1(x)
        if exit_id == 1:
            return self.exit1_head(f1)

        f2 = self.layer2(f1)
        if exit_id == 2:
            return self.exit2_head(f2)

        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return self.exit3_head(f4)
