import csv
import time
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from src.models.branchy_resnet import BranchyResNet34

# Preload PyTorch's bundled CUDA 12 & cuDNN 9 shared libraries into process scope
ort.preload_dlls()


def profile_pytorch(model, exit_id: int, device, runs: int = 1000):
    dummy = torch.randn(1, 3, 224, 224, device=device)
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    with torch.inference_mode():
        for _ in range(100):
            _ = model.forward_exit(dummy, exit_id)
        torch.cuda.synchronize()
        times = []
        for _ in range(runs):
            starter.record()
            _ = model.forward_exit(dummy, exit_id)
            ender.record()
            torch.cuda.synchronize()
            times.append(starter.elapsed_time(ender))
    arr = np.array(times)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99))


def profile_onnx(onnx_path: str, runs: int = 1000):
    sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider"])
    assert "CUDAExecutionProvider" in sess.get_providers(), f"CUDA EP failed to load: {sess.get_providers()}"
    in_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, 224, 224).astype(np.float32)
    for _ in range(100):
        _ = sess.run(None, {in_name: dummy})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {in_name: dummy})
        times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99))


if __name__ == "__main__":
    device = torch.device("cuda")
    model = BranchyResNet34(pretrained=False).to(device).eval()
    model.load_state_dict(
        torch.load("checkpoints/branchy_resnet34_best.pth", map_location=device, weights_only=True)
    )

    rows = []
    print(f"{'Exit':<6} | {'Backend':<14} | {'p50 (ms)':<9} | {'p95 (ms)':<9} | {'p99 (ms)':<9} | {'Tail Ratio (p99/p50)'}")
    print("-" * 74)
    for eid in (1, 2, 3):
        pt = profile_pytorch(model, eid, device)
        ox = profile_onnx(f"checkpoints/onnx/branchy_resnet34_exit{eid}.onnx")
        for backend, (p50, p95, p99) in [("PyTorch FP32", pt), ("ONNX CUDA", ox)]:
            ratio = p99 / max(p50, 1e-4)
            print(f"Exit {eid:<1} | {backend:<14} | {p50:<9.3f} | {p95:<9.3f} | {p99:<9.3f} | {ratio:.2f}x")
            rows.append({
                "exit_id": eid, "backend": backend,
                "p50_ms": round(p50, 3), "p95_ms": round(p95, 3),
                "p99_ms": round(p99, 3), "tail_ratio": round(ratio, 3),
            })

    Path("results/phase4").mkdir(parents=True, exist_ok=True)
    with open("results/phase4/onnx_wcet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nSaved results/phase4/onnx_wcet.csv")
