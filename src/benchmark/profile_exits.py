import json
from pathlib import Path
import numpy as np
import torch
from src.models.branchy_resnet import BranchyResNet34


@torch.inference_mode()
def benchmark_exit(model: BranchyResNet34, exit_id: int, device: torch.device, runs: int = 1000):
    dummy = torch.randn(1, 3, 224, 224, device=device)

    for _ in range(100):
        _ = model.forward_exit(dummy, exit_id)
    torch.cuda.synchronize()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    timings_ms = []

    for _ in range(runs):
        starter.record()
        _ = model.forward_exit(dummy, exit_id)
        ender.record()
        torch.cuda.synchronize()
        timings_ms.append(starter.elapsed_time(ender))

    arr = np.array(timings_ms)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
    }


if __name__ == "__main__":
    device = torch.device("cuda")
    model = BranchyResNet34(pretrained=False).to(device).eval()
    model.load_state_dict(torch.load("checkpoints/branchy_resnet34_best.pth", map_location=device))

    tiers = {1: "L1_Binary", 2: "L4_L5_Coarse", 3: "L6_L7_Fine"}
    profile = {"device": torch.cuda.get_device_name(0), "exits": {}}

    print(f"{'Exit':<6} | {'Savvy Tier':<16} | {'p50 (ms)':<10} | {'p95 (ms)':<10} | {'p99 (ms)':<10}")
    print("-" * 64)

    for eid in [1, 2, 3]:
        stats = benchmark_exit(model, eid, device)
        profile["exits"][str(eid)] = {"tier": tiers[eid], **stats}
        print(
            f"Exit {eid:<1} | {tiers[eid]:<16} | "
            f"{stats['p50_ms']:<10.3f} | {stats['p95_ms']:<10.3f} | {stats['p99_ms']:<10.3f}"
        )

    Path("configs").mkdir(exist_ok=True)
    with open("configs/latency_profile.json", "w") as f:
        json.dump(profile, f, indent=2)
    print("\nSaved worst-case latency bounds to configs/latency_profile.json")
