import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class RadarHazard:
    """Closest forward-corridor obstacle detected by quick bird's-eye Radar sensing."""
    detected: bool
    distance_m: float
    closing_speed_mps: float
    azimuth_rad: float
    altitude_rad: float


@dataclass
class SSCBudgetDecision:
    """Output of the deterministic SSC pre-perception supervisor."""
    time_budget_ms: float
    raw_kinematic_budget_ms: float
    ttc_sec: float
    stopping_distance_m: float
    admissible_exits: List[int]
    emergency_override: bool
    recommended_exit: int


@dataclass
class VehicleCommand:
    throttle: float
    brake: float
    steer: float
    reason: str


class SafetyCriticalSupervisor:
    """
    Deterministic Safety-Critical Control (SSC) Plane implementing Savvy's
    inverted control ownership, monotonic live latency tracking, Exit-0
    history decay, and Radar-veto brake-release hysteresis.
    """

    EXIT1_LABELS = {0: "FreeSpace", 1: "Obstacle"}
    EXIT2_LABELS = {0: "FreeSpace", 1: "Static_Avoidable", 2: "Dynamic_Agent"}
    EXIT3_LABELS = {
        0: "FreeSpace",
        1: "Static_Misc",
        2: "Car_Van",
        3: "Truck_Tram",
        4: "Cyclist",
        5: "Pedestrian",
    }

    def __init__(
        self,
        latency_profile_path: str = "configs/latency_profile.json",
        max_decel_mps2: float = 7.5,
        actuation_delay_sec: float = 0.025,
        safety_margin_m: float = 3.0,
        frame_budget_ms: float = 25.0,
        latency_scale_factor: float = 1.0,
        target_speed_mps: float = 19.44,
        exit0_decay: float = 0.985,
        brake_hysteresis_ticks: int = 3,
    ):
        with open(Path(latency_profile_path), "r") as f:
            profile = json.load(f)

        self.base_p99_ms: Dict[int, float] = {
            int(k): float(v["p99_ms"]) * latency_scale_factor
            for k, v in profile["exits"].items()
        }
        self.latency_history: Dict[int, Deque[float]] = {
            1: deque([self.base_p99_ms[1]], maxlen=20),
            2: deque([self.base_p99_ms[2]], maxlen=20),
            3: deque([self.base_p99_ms[3]], maxlen=20),
        }

        self.max_decel = max_decel_mps2
        self.actuation_delay = actuation_delay_sec
        self.safety_margin = safety_margin_m
        self.frame_budget_ms = frame_budget_ms
        self.target_speed = target_speed_mps
        self.exit0_decay = exit0_decay
        self.brake_hysteresis_ticks = brake_hysteresis_ticks
        self._active_brake_hold = 0

    def record_latency(self, exit_id: int, exec_ms: float) -> None:
        """Records live execution latency to track real-time GPU contention."""
        if exit_id in self.latency_history and exec_ms > 0.0:
            self.latency_history[exit_id].append(exec_ms)

    def decay_latency_history(self) -> None:
        """
        Fix for Rolling-Deque Latch: gently decays stale elevated latency samples
        toward base_p99_ms during Exit-0 ticks so perception recovers once load clears.
        """
        for eid in (1, 2, 3):
            base = self.base_p99_ms[eid]
            decayed = [
                max(base, base + (val - base) * self.exit0_decay)
                for val in self.latency_history[eid]
            ]
            self.latency_history[eid] = deque(decayed, maxlen=20)

    def get_all_effective_p99_ms(self) -> Dict[int, float]:
        """
        Fix for Unobserved-Branch Inversion: enforces physical monotonicity
        (L1 <= L2 <= L3) and propagates live GPU slowdown ratios to deeper exits.
        """
        raw = {
            eid: max(self.base_p99_ms[eid], float(np.percentile(self.latency_history[eid], 90)))
            for eid in (1, 2, 3)
        }
        # Observed slowdown multiplier across all branches
        observed_mult = max(raw[eid] / max(self.base_p99_ms[eid], 1e-3) for eid in (1, 2, 3))

        eff = {}
        prev = 0.0
        for eid in (1, 2, 3):
            propagated = self.base_p99_ms[eid] * observed_mult
            eff[eid] = max(raw[eid], propagated, prev)
            prev = eff[eid]
        return eff

    def get_effective_p99_ms(self, exit_id: int) -> float:
        return self.get_all_effective_p99_ms()[exit_id]

    def get_rolling_gpu_latency_ms(self) -> float:
        return self.get_all_effective_p99_ms()[3]

    @staticmethod
    def parse_radar_points(
        radar_points: List[Tuple[float, float, float, float]],
        corridor_half_angle_rad: float = 0.05,  # ~2.9 deg lane cone (filters roadside clutter)
        min_altitude_rad: float = -0.01,        # Ground hit > 80m (beyond 75m radar range)
        max_range_m: float = 75.0,
    ) -> RadarHazard:
        closest: Optional[Tuple[float, float, float, float]] = None

        for vel, az, alt, depth in radar_points:
            if depth <= 0.5 or depth > max_range_m:
                continue
            if abs(az) > corridor_half_angle_rad or alt < min_altitude_rad:
                continue
            if closest is None or depth < closest[3]:
                closest = (vel, az, alt, depth)

        if closest is None:
            return RadarHazard(False, max_range_m, 0.0, 0.0, 0.0)

        vel, az, alt, depth = closest
        return RadarHazard(True, depth, max(0.0, -vel), az, alt)

    def compute_budget(self, ego_speed_mps: float, hazard: RadarHazard) -> SSCBudgetDecision:
        stopping_dist = (
            (ego_speed_mps ** 2) / (2.0 * self.max_decel)
            + ego_speed_mps * self.actuation_delay
            + self.safety_margin
        )

        if not hazard.detected:
            raw_budget = self.frame_budget_ms
            ttc_sec = 99.0
        else:
            effective_closing = max(ego_speed_mps, hazard.closing_speed_mps, 0.5)
            ttc_sec = hazard.distance_m / max(hazard.closing_speed_mps, 0.1)
            raw_budget = ((hazard.distance_m - stopping_dist) / effective_closing) * 1000.0

        time_budget_ms = min(raw_budget, self.frame_budget_ms)
        eff_p99 = self.get_all_effective_p99_ms()
        admissible = [eid for eid in (1, 2, 3) if eff_p99[eid] <= time_budget_ms]

        if not admissible:
            return SSCBudgetDecision(
                time_budget_ms=time_budget_ms,
                raw_kinematic_budget_ms=raw_budget,
                ttc_sec=ttc_sec,
                stopping_distance_m=stopping_dist,
                admissible_exits=[],
                emergency_override=True,
                recommended_exit=0,
            )

        return SSCBudgetDecision(
            time_budget_ms=time_budget_ms,
            raw_kinematic_budget_ms=raw_budget,
            ttc_sec=ttc_sec,
            stopping_distance_m=stopping_dist,
            admissible_exits=admissible,
            emergency_override=False,
            recommended_exit=max(admissible),
        )

    def _apply_hysteresis(self, cmd: VehicleCommand, hazard_in_caution: bool) -> VehicleCommand:
        """Prevents 1-2 tick shallow-exit FreeSpace flickers from releasing brakes prematurely."""
        if cmd.brake >= 0.4:
            self._active_brake_hold = self.brake_hysteresis_ticks
            return cmd
        if hazard_in_caution and self._active_brake_hold > 0:
            self._active_brake_hold -= 1
            return VehicleCommand(0.0, 0.85, 0.0, "SSC_HYSTERESIS_BRAKE_HOLD")
        self._active_brake_hold = 0
        return cmd

    def decide_control(
        self,
        ego_speed_mps: float,
        hazard: RadarHazard,
        budget: SSCBudgetDecision,
        executed_exit: int,
        pred_class_id: Optional[int],
        deadline_missed: bool,
        is_static_baseline: bool = False,
    ) -> VehicleCommand:
        if is_static_baseline and deadline_missed:
            return VehicleCommand(0.0, 0.0, 0.0, "STATIC_DEADLINE_MISS_DELAYED_ACTUATION")

        if budget.emergency_override or executed_exit == 0:
            self._active_brake_hold = self.brake_hysteresis_ticks
            return VehicleCommand(0.0, 1.0, 0.0, "SSC_EMERGENCY_BRAKE_BUDGET_ZERO")

        if deadline_missed:
            self._active_brake_hold = self.brake_hysteresis_ticks
            return VehicleCommand(0.0, 1.0, 0.0, "SSC_DEADLINE_MISS_FALLBACK_BRAKE")

        caution_zone_m = max(budget.stopping_distance_m * 1.35, 22.0)
        in_caution = hazard.detected and hazard.distance_m <= caution_zone_m
        if not in_caution:
            self._active_brake_hold = 0
            throttle = 0.75 if ego_speed_mps < self.target_speed else 0.15
            return VehicleCommand(throttle, 0.0, 0.0, "CRUISE_CLEAR")

        if executed_exit == 1:
            label = self.EXIT1_LABELS.get(pred_class_id, "Obstacle")
            raw_cmd = (
                VehicleCommand(0.0, 1.0, 0.0, "L1_OBSTACLE_CONSERVATIVE_BRAKE")
                if label == "Obstacle"
                else VehicleCommand(0.3, 0.0, 0.0, "L1_FREESPACE_PROCEED")
            )
            return self._apply_hysteresis(raw_cmd, in_caution)

        if executed_exit == 2:
            label = self.EXIT2_LABELS.get(pred_class_id, "Dynamic_Agent")
            if label == "Dynamic_Agent":
                raw_cmd = VehicleCommand(0.0, 0.90, 0.0, "L4_L5_DYNAMIC_HAZARD_BRAKE")
            elif label == "Static_Avoidable":
                raw_cmd = VehicleCommand(0.0, 0.55, 0.0, "L4_L5_STATIC_SLOWDOWN")
            else:
                raw_cmd = VehicleCommand(0.45, 0.0, 0.0, "L4_L5_FREESPACE_PROCEED")
            return self._apply_hysteresis(raw_cmd, in_caution)

        label = self.EXIT3_LABELS.get(pred_class_id, "Pedestrian")
        if label in ("Pedestrian", "Cyclist"):
            raw_cmd = VehicleCommand(0.0, 1.0, 0.0, f"L6_L7_{label.upper()}_FULL_STOP")
        elif label in ("Car_Van", "Truck_Tram"):
            brake_val = 0.90 if budget.ttc_sec < 2.2 else 0.65
            raw_cmd = VehicleCommand(0.0, brake_val, 0.0, f"L6_L7_{label.upper()}_YIELD")
        elif label == "Static_Misc":
            raw_cmd = VehicleCommand(0.0, 0.50, 0.0, "L6_L7_STATIC_MISC_CAUTION")
        else:
            raw_cmd = VehicleCommand(0.55, 0.0, 0.0, "L6_L7_FREESPACE_PROCEED")
        return self._apply_hysteresis(raw_cmd, in_caution)
