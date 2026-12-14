import argparse
import csv
import gc
import math
import queue
import time
from pathlib import Path
from typing import Dict, List, Optional

import carla
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from src.control.ssc_supervisor import RadarHazard, SafetyCriticalSupervisor
from src.models.branchy_resnet import BranchyResNet34


IMG_W, IMG_H, FOV_DEG = 640, 480, 90.0
FOCAL_PX = IMG_W / (2.0 * math.tan(math.radians(FOV_DEG) / 2.0))
SEMANTIC_UTILITY = {0: 0.0, 1: 0.35, 2: 0.70, 3: 1.00}


def project_radar_to_crop(rgb_frame: np.ndarray, hazard: RadarHazard) -> np.ndarray:
    if not hazard.detected:
        cx, cy, half = IMG_W // 2, int(IMG_H * 0.56), 96
    else:
        u = int(IMG_W / 2.0 + FOCAL_PX * math.tan(hazard.azimuth_rad))
        v = int(IMG_H / 2.0 - FOCAL_PX * math.tan(hazard.altitude_rad))
        half = int(np.clip(900.0 / max(hazard.distance_m, 4.0), 48, 160))
        cx = int(np.clip(u, half, IMG_W - half))
        cy = int(np.clip(v, half, IMG_H - half))

    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(IMG_W, cx + half), min(IMG_H, cy + half)
    crop = rgb_frame[y1:y2, x1:x2]
    return crop if crop.size > 0 else rgb_frame


def wait_for_frame(sensor_q: queue.Queue, target_frame: int, timeout: float = 10.0):
    while True:
        data = sensor_q.get(timeout=timeout)
        if data.frame >= target_frame:
            return data


def run_episode(
    policy: str = "ssc_adaptive",
    target_kmh: float = 70.0,
    cutin_distance_m: float = 29.25,
    cutin_tick: int = 30,
    latency_scale: float = 1.0,
    max_ticks: int = 200,
    town: str = "Town01",
    bandit_path: str = "checkpoints/linucb_scheduler.npz",
    out_dir: str = "results",
    preloaded_model: Optional[BranchyResNet34] = None,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if preloaded_model is not None:
        model = preloaded_model
    else:
        model = BranchyResNet34(pretrained=False).to(device).eval()
        model.load_state_dict(
            torch.load("checkpoints/branchy_resnet34_best.pth", map_location=device, weights_only=True)
        )
        dummy_in = torch.randn(1, 3, 224, 224, device=device)
        with torch.inference_mode():
            for _ in range(10):
                for eid in (1, 2, 3):
                    _ = model.forward_exit(dummy_in, eid)
        if device.type == "cuda":
            torch.cuda.synchronize()

    bandit = None
    if policy == "linucb":
        from src.scheduler.linucb_bandit import LinUCBScheduler
        bandit = LinUCBScheduler.load(bandit_path)

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    target_mps = target_kmh / 3.6
    supervisor = SafetyCriticalSupervisor(
        latency_profile_path="configs/latency_profile.json",
        latency_scale_factor=latency_scale,
        target_speed_mps=target_mps,
    )

    client = carla.Client("localhost", 2000)
    client.set_timeout(30.0)
    world = client.get_world()
    if town not in world.get_map().name:
        world = client.load_world(town)

    original_settings = world.get_settings()
    actors: List[carla.Actor] = []
    sensors: List[carla.Sensor] = []

    try:
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.025
        world.apply_settings(settings)

        # Purge any lingering vehicles/sensors from prior interrupted episodes
        stale_sensors = [a for a in world.get_actors().filter("sensor.*") if a.is_alive]
        for s in stale_sensors:
            try:
                s.stop()
            except RuntimeError:
                pass
        if stale_sensors:
            client.apply_batch([carla.command.DestroyActor(s.id) for s in stale_sensors])
        stale_vehicles = [a for a in world.get_actors().filter("vehicle.*") if a.is_alive]
        if stale_vehicles:
            client.apply_batch([carla.command.DestroyActor(v.id) for v in stale_vehicles])
        if stale_sensors or stale_vehicles:
            world.tick()

        bp_lib = world.get_blueprint_library()
        spawn_points = world.get_map().get_spawn_points()
        ego_spawn = spawn_points[12] if len(spawn_points) > 12 else spawn_points[0]

        ego_vehicle = world.spawn_actor(bp_lib.find("vehicle.tesla.model3"), ego_spawn)
        actors.append(ego_vehicle)

        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(IMG_W))
        cam_bp.set_attribute("image_size_y", str(IMG_H))
        cam_bp.set_attribute("fov", str(FOV_DEG))
        cam_bp.set_attribute("sensor_tick", "0.0")
        cam_sensor = world.spawn_actor(
            cam_bp, carla.Transform(carla.Location(x=1.6, z=1.5)), attach_to=ego_vehicle
        )
        actors.append(cam_sensor)
        sensors.append(cam_sensor)

        radar_bp = bp_lib.find("sensor.other.radar")
        radar_bp.set_attribute("horizontal_fov", "20.0")
        radar_bp.set_attribute("vertical_fov", "6.0")
        radar_bp.set_attribute("range", "75.0")
        radar_bp.set_attribute("sensor_tick", "0.0")
        radar_sensor = world.spawn_actor(
            radar_bp, carla.Transform(carla.Location(x=2.2, z=0.8)), attach_to=ego_vehicle
        )
        actors.append(radar_sensor)
        sensors.append(radar_sensor)

        col_sensor = world.spawn_actor(
            bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=ego_vehicle
        )
        actors.append(col_sensor)
        sensors.append(col_sensor)

        cam_q: queue.Queue = queue.Queue()
        radar_q: queue.Queue = queue.Queue()
        collisions: List[int] = []

        cam_sensor.listen(cam_q.put)
        radar_sensor.listen(radar_q.put)
        col_sensor.listen(lambda event: collisions.append(event.frame))

        for _ in range(3):
            world.tick()
        while not cam_q.empty():
            cam_q.get_nowait()
        while not radar_q.empty():
            radar_q.get_nowait()
        collisions.clear()

        fwd = ego_spawn.get_forward_vector()
        ego_vehicle.set_target_velocity(carla.Vector3D(fwd.x * target_mps, fwd.y * target_mps, 0.0))

        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)

        logs = []
        deadline_misses = 0
        obs_vehicle: Optional[carla.Actor] = None

        for tick in range(max_ticks):
            if tick == cutin_tick and obs_vehicle is None:
                curr_tf = ego_vehicle.get_transform()
                curr_fwd = curr_tf.get_forward_vector()
                spawn_dist = cutin_distance_m + 4.5
                obs_loc = carla.Location(
                    x=curr_tf.location.x + curr_fwd.x * spawn_dist,
                    y=curr_tf.location.y + curr_fwd.y * spawn_dist,
                    z=curr_tf.location.z + 0.3,
                )
                obs_rot = carla.Rotation(yaw=curr_tf.rotation.yaw + 90.0)
                obs_vehicle = world.try_spawn_actor(
                    bp_lib.find("vehicle.audi.tt"), carla.Transform(obs_loc, obs_rot)
                )
                if obs_vehicle is not None:
                    actors.append(obs_vehicle)

            frame_id = world.tick()
            image = wait_for_frame(cam_q, frame_id, timeout=10.0)
            radar_data = wait_for_frame(radar_q, frame_id, timeout=10.0)

            raw_bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((IMG_H, IMG_W, 4))
            rgb_frame = raw_bgra[:, :, :3][:, :, ::-1].copy()

            radar_pts = [
                (det.velocity, det.azimuth, det.altitude, det.depth) for det in radar_data
            ]
            hazard = supervisor.parse_radar_points(radar_pts)

            vel_vec = ego_vehicle.get_velocity()
            ego_speed = math.sqrt(vel_vec.x ** 2 + vel_vec.y ** 2 + vel_vec.z ** 2)
            budget = supervisor.compute_budget(ego_speed, hazard)

            if policy == "static_exit3":
                chosen_exit = 3
            elif policy == "static_exit1":
                chosen_exit = 1
            elif policy == "linucb" and bandit is not None:
                ctx = bandit.build_context(
                    ego_speed_mps=ego_speed,
                    radar_dist_m=hazard.distance_m,
                    ttc_sec=budget.ttc_sec,
                    rolling_gpu_ms=supervisor.get_rolling_gpu_latency_ms(),
                    budget_ms=budget.time_budget_ms,
                )
                chosen_exit = bandit.select_action(ctx, budget.admissible_exits)
            else:
                chosen_exit = budget.recommended_exit

            exec_ms = 0.0
            pred_cls = None
            deadline_missed = False

            if chosen_exit in (1, 2, 3):
                crop = project_radar_to_crop(rgb_frame, hazard)
                tensor_in = preprocess(Image.fromarray(crop)).unsqueeze(0).to(device)

                with torch.inference_mode():
                    starter.record()
                    logits = model.forward_exit(tensor_in, chosen_exit)
                    ender.record()
                    torch.cuda.synchronize()

                exec_ms = starter.elapsed_time(ender) * latency_scale
                supervisor.record_latency(chosen_exit, exec_ms)
                pred_cls = int(logits.argmax(dim=1).item())

                if exec_ms > budget.time_budget_ms and hazard.detected:
                    deadline_missed = True
                    deadline_misses += 1
            else:
                # Apply gentle history decay during Exit-0 so perception recovers cleanly
                supervisor.decay_latency_history()

            cmd = supervisor.decide_control(
                ego_speed_mps=ego_speed,
                hazard=hazard,
                budget=budget,
                executed_exit=chosen_exit,
                pred_class_id=pred_cls,
                deadline_missed=deadline_missed,
                is_static_baseline=(policy in ("static_exit3", "static_exit1")),
            )

            ego_vehicle.apply_control(
                carla.VehicleControl(throttle=cmd.throttle, brake=cmd.brake, steer=cmd.steer)
            )

            logs.append({
                "tick": tick,
                "speed_mps": round(ego_speed, 2),
                "radar_dist_m": round(hazard.distance_m, 2),
                "budget_ms": round(budget.time_budget_ms, 3),
                "chosen_exit": chosen_exit,
                "exec_ms": round(exec_ms, 3),
                "deadline_missed": int(deadline_missed),
                "brake": cmd.brake,
                "reason": cmd.reason,
            })

            if collisions:
                break

        Path(out_dir).mkdir(parents=True, exist_ok=True)
        out_csv = Path(out_dir) / f"{policy}_{int(target_kmh)}kmh_{int(latency_scale)}x.csv"
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(logs[0].keys()))
            writer.writeheader()
            writer.writerows(logs)

        n_ticks = len(logs)
        eff_util = float(np.mean([
            0.0 if r["deadline_missed"] else SEMANTIC_UTILITY[r["chosen_exit"]] for r in logs
        ]))
        exit_counts = {e: sum(1 for r in logs if r["chosen_exit"] == e) for e in (0, 1, 2, 3)}
        summary = {
            "policy": policy,
            "speed_kmh": target_kmh,
            "latency_scale": latency_scale,
            "cutin_dist_m": round(cutin_distance_m, 2),
            "ticks": n_ticks,
            "collision": int(len(collisions) > 0),
            "deadline_misses": deadline_misses,
            "deadline_miss_pct": round(100.0 * deadline_misses / max(n_ticks, 1), 2),
            "total_gpu_ms": round(sum(r["exec_ms"] for r in logs), 1),
            "mean_gpu_ms": round(sum(r["exec_ms"] for r in logs) / max(n_ticks, 1), 2),
            "eff_semantic_utility": round(eff_util, 4),
            "final_dist_m": logs[-1]["radar_dist_m"],
            "exit0_ticks": exit_counts[0],
            "exit1_ticks": exit_counts[1],
            "exit2_ticks": exit_counts[2],
            "exit3_ticks": exit_counts[3],
        }
        print(
            f"[{policy:<12} | {int(target_kmh):>2} km/h | {int(latency_scale):>2}x] "
            f"Crash={summary['collision']} | Miss={summary['deadline_miss_pct']:>5.1f}% | "
            f"GPU={summary['total_gpu_ms']:>6.1f}ms | Util={summary['eff_semantic_utility']:.3f} | "
            f"Exits={exit_counts}"
        )
        return summary

    finally:
        for s in sensors:
            try:
                if s.is_alive:
                    s.stop()
            except RuntimeError:
                pass
        try:
            world.apply_settings(original_settings)
        except RuntimeError:
            pass
        time.sleep(0.05)
        try:
            sensor_cmds = [carla.command.DestroyActor(s.id) for s in sensors if s.is_alive]
            if sensor_cmds:
                client.apply_batch(sensor_cmds)
            time.sleep(0.05)
            actor_cmds = [
                carla.command.DestroyActor(a.id)
                for a in actors
                if a not in sensors and a.is_alive
            ]
            if actor_cmds:
                client.apply_batch(actor_cmds)
        except RuntimeError:
            pass
        sensors.clear()
        actors.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy",
        choices=["ssc_adaptive", "static_exit3", "static_exit1", "linucb"],
        default="ssc_adaptive",
    )
    parser.add_argument("--speed", type=float, default=70.0)
    parser.add_argument("--distance", type=float, default=29.25)
    parser.add_argument("--cutin-tick", type=int, default=30)
    parser.add_argument("--latency-scale", type=float, default=1.0)
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    run_episode(
        policy=args.policy,
        target_kmh=args.speed,
        cutin_distance_m=args.distance,
        cutin_tick=args.cutin_tick,
        latency_scale=args.latency_scale,
        out_dir=args.out_dir,
    )
