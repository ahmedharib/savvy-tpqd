import csv
import subprocess
import sys
from pathlib import Path
import numpy as np

from src.sim.carla_runner import SEMANTIC_UTILITY


def calibrated_cutin_distance(speed_kmh: float) -> float:
    """Places cut-in obstacle 0.75 m outside kinematic stopping distance at target speed."""
    v = speed_kmh / 3.6
    d_stop = (v ** 2) / 15.0 + v * 0.025 + 3.0
    return round(d_stop + 0.75, 2)


def load_existing_summary(csv_path: Path, policy: str, speed: float, scale: float, dist: float, max_ticks: int = 200):
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return None
    with open(csv_path, "r", newline="") as f:
        logs = list(csv.DictReader(f))
    if not logs:
        return None
    n_ticks = len(logs)
    deadline_misses = sum(int(r["deadline_missed"]) for r in logs)
    eff_util = float(np.mean([
        0.0 if int(r["deadline_missed"]) else SEMANTIC_UTILITY[int(r["chosen_exit"])] for r in logs
    ]))
    exit_counts = {e: sum(1 for r in logs if int(r["chosen_exit"]) == e) for e in (0, 1, 2, 3)}
    return {
        "policy": policy,
        "speed_kmh": speed,
        "latency_scale": scale,
        "cutin_dist_m": round(dist, 2),
        "ticks": n_ticks,
        "collision": int(n_ticks < max_ticks),
        "deadline_misses": deadline_misses,
        "deadline_miss_pct": round(100.0 * deadline_misses / max(n_ticks, 1), 2),
        "total_gpu_ms": round(sum(float(r["exec_ms"]) for r in logs), 1),
        "mean_gpu_ms": round(sum(float(r["exec_ms"]) for r in logs) / max(n_ticks, 1), 2),
        "eff_semantic_utility": round(eff_util, 4),
        "final_dist_m": float(logs[-1]["radar_dist_m"]),
        "exit0_ticks": exit_counts[0],
        "exit1_ticks": exit_counts[1],
        "exit2_ticks": exit_counts[2],
        "exit3_ticks": exit_counts[3],
    }


def main():
    policies = ["static_exit3", "static_exit1", "ssc_adaptive", "linucb"]
    speeds = [30.0, 60.0, 90.0]
    scales = [1.0, 5.0, 10.0]
    run_dir = Path("results/phase4/episodes")
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for scale in scales:
        for speed in speeds:
            dist = calibrated_cutin_distance(speed)
            for policy in policies:
                csv_path = run_dir / f"{policy}_{int(speed)}kmh_{int(scale)}x.csv"
                cached = load_existing_summary(csv_path, policy, speed, scale, dist)
                if cached is not None:
                    print(f"[SKIP/CACHED  | {int(speed):>2} km/h | {int(scale):>2}x] {csv_path.name}")
                    rows.append(cached)
                    continue

                cmd = [
                    sys.executable, "-m", "src.sim.carla_runner",
                    "--policy", policy,
                    "--speed", str(speed),
                    "--distance", str(dist),
                    "--cutin-tick", "30",
                    "--latency-scale", str(scale),
                    "--out-dir", str(run_dir),
                ]
                subprocess.run(cmd, check=False)

                res = load_existing_summary(csv_path, policy, speed, scale, dist)
                if res is None:
                    raise RuntimeError(
                        f"Episode failed before writing {csv_path.name}. "
                        "Check that CarlaUE4.sh is running in Terminal 1, then re-run this script."
                    )
                rows.append(res)

    out_path = Path("results/phase4/summary.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nPhase 4 sweep complete ({len(rows)} episodes) -> saved {out_path}")


if __name__ == "__main__":
    main()
