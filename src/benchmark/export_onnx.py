from pathlib import Path
import torch
import torch.nn as nn
from src.models.branchy_resnet import BranchyResNet34


class StaticExitWrapper(nn.Module):
    """Wraps a single exit path as a static computation graph for clean ONNX export."""

    def __init__(self, base_model: BranchyResNet34, exit_id: int):
        super().__init__()
        self.base = base_model
        self.exit_id = exit_id

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base.forward_exit(x, self.exit_id)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BranchyResNet34(pretrained=False).to(device).eval()
    model.load_state_dict(
        torch.load("checkpoints/branchy_resnet34_best.pth", map_location=device, weights_only=True)
    )

    out_dir = Path("checkpoints/onnx")
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 224, 224, device=device)

    for eid in (1, 2, 3):
        wrapper = StaticExitWrapper(model, eid).eval()
        onnx_path = out_dir / f"branchy_resnet34_exit{eid}.onnx"
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            input_names=["crop_rgb"],
            output_names=[f"logits_exit{eid}"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
        print(f"Exported static graph: {onnx_path}")
