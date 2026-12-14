import json
import numpy as np
from src.scheduler.linucb_bandit import LinUCBScheduler


def compute_reward(exit_id: int, exec_ms: float, budget_ms: float) -> float:
    semantic_utility = {1: 0.35, 2: 0.70, 3: 1.00}[exit_id]
    if exec_ms > budget_ms:
        return -2.5  # Heavy penalty for deadline violation
    latency_cost = 0.25 * (exec_ms / max(budget_ms, 1.0))
    return semantic_utility - latency_cost


def train_bandit(episodes: int = 3000, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    with open("configs/latency_profile.json", "r") as f:
        profile = json.load(f)["exits"]

    base_p50 = {int(k): float(v["p50_ms"]) for k, v in profile.items()}
    base_p99 = {int(k): float(v["p99_ms"]) for k, v in profile.items()}

    bandit = LinUCBScheduler(n_arms=3, context_dim=6, alpha=0.55)
    rewards_log = []
    misses_log = []

    for ep in range(episodes):
        # Sample diverse speeds (30-95 km/h), obstacle distances, and GPU load multipliers (1x-12x)
        v = rng.uniform(8.3, 26.4)
        d = rng.uniform(14.0, 55.0)
        load_mult = rng.choice([1.0, 1.5, 2.5, 5.0, 8.0, 10.0, 12.0])
        rolling_gpu_ms = base_p99[3] * load_mult * rng.uniform(1.0, 1.45)

        for step in range(40):
            d_stop = (v ** 2) / 15.0 + v * 0.025 + 3.0
            raw_budget = ((d - d_stop) / max(v, 0.5)) * 1000.0
            budget_ms = min(raw_budget, 25.0)
            ttc = d / max(v, 0.1)

            # Admissible set using offline p99 scaled by nominal contention
            admissible = [
                e for e in (1, 2, 3) if (base_p99[e] * load_mult) <= budget_ms
            ]
            if not admissible:
                # Emergency override: apply full braking
                v = max(0.0, v - 7.5 * 0.025)
                d = max(0.0, d - v * 0.025)
                continue

            ctx = bandit.build_context(v, d, ttc, rolling_gpu_ms, budget_ms)
            chosen_exit = bandit.select_action(ctx, admissible)

            # Sample realistic concurrent GPU execution jitter (log-normal tail)
            jitter = rng.lognormal(mean=0.25, sigma=0.30)
            exec_ms = base_p50[chosen_exit] * load_mult * jitter
            rolling_gpu_ms = 0.8 * rolling_gpu_ms + 0.2 * (exec_ms * (base_p99[3] / base_p50[3]))

            reward = compute_reward(chosen_exit, exec_ms, budget_ms)
            bandit.update(ctx, chosen_exit, reward)

            rewards_log.append(reward)
            misses_log.append(int(exec_ms > budget_ms))

            # Advance simple braking kinematics
            decel = {1: 7.5, 2: 6.8, 3: 5.5}[chosen_exit] if exec_ms <= budget_ms else 0.0
            d = max(0.0, d - v * 0.025)
            v = max(0.0, v - decel * 0.025)
            if v <= 0.1 or d <= 0.5:
                break

    bandit.save("checkpoints/linucb_scheduler.npz")
    early_miss = np.mean(misses_log[:1000]) * 100.0
    late_miss = np.mean(misses_log[-1000:]) * 100.0
    print(f"Trained LinUCB across {episodes} episodes -> saved checkpoints/linucb_scheduler.npz")
    print(f"Deadline Miss Rate: Initial={early_miss:.2f}% -> Converged={late_miss:.2f}%")


if __name__ == "__main__":
    train_bandit()
