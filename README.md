# Savvy-TPQD: Time-Aware Predictive Quality Degradation & Deterministic Safety-Critical Control

A proof-of-concept implementation of **Time-Aware Predictive Quality Degradation (TPQD)** and **Deterministic Safety-Critical Control (SSC)** for autonomous driving under real-time GPU contention, inspired by the KAUST RC3 *Savvy* semantic hierarchy and evaluated closed-loop in **CARLA 0.9.16**.

> **Primary Technical Paper:** Read **[`savvy_tpqd_final_report.pdf`](savvy_tpqd_final_report.pdf)** for the complete end-to-end research report spanning Phases 1–4 (KITTI perception, SSC control invariants, LinUCB bandit scheduling, ONNX WCET tail study, and the 36-episode CARLA benchmark).

---

## Overview & Motivation

Autonomous perception stacks typically execute monolithic deep networks at fixed complexity, causing catastrophic deadline misses and delayed braking when GPU contention spikes or time-to-collision (TTC) shrinks. **Savvy-TPQD** inverts control ownership:

1. **Deterministic Safety-Critical Control (SSC) Plane** (`SafetyCriticalSupervisor`): Computes a kinematic stopping-distance millisecond budget capped at the 40 Hz CARLA tick (`25.0 ms`), tracks rolling 90th-percentile GPU latency per exit with monotonic slowdown propagation, and defines a safe `admissible_exits` envelope (or triggers `Exit 0` emergency braking when budget hits zero).
2. **Multi-Exit Perception Backbone** (`BranchyResNet34`): A 3-exit ResNet-34 trained jointly on KITTI 2D Object Detection crops aligned with Savvy semantic tiers:
   - **Exit 1 (`layer1`):** 2 classes (`FreeSpace`, `Obstacle`) — L1 binary occupancy
   - **Exit 2 (`layer2`):** 3 classes (`FreeSpace`, `Static_Avoidable`, `Dynamic_Agent`) — L4–L5 coarse semantics
   - **Exit 3 (`layer4`):** 6 classes (`FreeSpace`, `Static_Misc`, `Car_Van`, `Truck_Tram`, `Cyclist`, `Pedestrian`) — L6–L7 fine-grained classification
3. **Contextual Bandit Runtime Scheduler** (`LinUCBScheduler`): A disjoint 6D LinUCB bandit (`n_arms=3`, `context_dim=6`, `alpha=0.55`) trained across 3,000 randomized cut-in and GPU-contention episodes that optimizes semantic utility vs. latency strictly inside the SSC `admissible_exits` envelope.

---

## System Architecture

```mermaid
flowchart LR
    C["CARLA 0.9.16 (40 Hz Sync)"] --> R["Forward Radar Filter<br/>(0.05 rad, 75 m)"]
    C --> CAM["RGB Camera + ROI Crop<br/>(project_radar_to_crop)"]
    R --> SSC["SafetyCriticalSupervisor<br/>(Kinematic Budget & Monotonic p90)"]
    SSC -->|admissible_exits = empty| E0["Exit 0: Deterministic<br/>Emergency Brake"]
    SSC -->|admissible_exits| RL["LinUCBScheduler<br/>(6D Context Bandit)"]
    RL -->|selected exit 1/2/3| NN["BranchyResNet34<br/>(Early-Exit Forward)"]
    CAM --> NN
    NN -->|logits + exec_ms| ACT["SSC Control &<br/>3-Tick Hysteresis"]
    E0 --> ACT
    ACT --> C
```

---

## Hardware Latency Profile (RTX 4050 Laptop GPU)

Offline CUDA-event profiling from [`configs/latency_profile.json`](configs/latency_profile.json):

| Exit | Backbone Stage | Savvy Semantic Tier | Classes | p50 (ms) | p95 (ms) | p99 (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Exit 1** | `layer1` | `L1_Binary` | 2 | 0.440 | 0.502 | 0.702 |
| **Exit 2** | `layer2` | `L4_L5_Coarse` | 3 | 0.756 | 0.841 | 0.881 |
| **Exit 3** | `layer4` | `L6_L7_Fine` | 6 | 2.273 | 2.328 | 2.404 |

---

## Key Safety & Real-Time Invariants

Implemented in [`src/control/ssc_supervisor.py`](src/control/ssc_supervisor.py):
- **Kinematic Stopping-Distance Budget:** $d_{\text{stop}} = \frac{v^2}{2 a_{\max}} + v \cdot \tau_{\text{act}} + d_{\text{margin}}$ mapped to millisecond budget $\min\left(\frac{d - d_{\text{stop}}}{v_{\text{close}}} \cdot 1000,\ 25.0\right)$.
- **Monotonic Slowdown Propagation:** `get_all_effective_p99_ms()` propagates observed GPU slowdown ratios to deeper branches and enforces $\text{eff}[1] \le \text{eff}[2] \le \text{eff}[3]$, preventing unobserved-branch inversion.
- **Exit-0 Exponential History Decay:** `decay_latency_history()` (`exit0_decay = 0.985`) gently decays stale latency spikes during `Exit 0` ticks so perception recovers once GPU load clears.
- **3-Tick Brake-Release Hysteresis:** `brake_hysteresis_ticks = 3` prevents 1–2 tick shallow-exit false-negative `FreeSpace` flickers from releasing brakes inside the caution zone.

---

## Phase 4 Verification Results

### 1. ONNX Runtime CUDA vs. PyTorch FP32 WCET Study

Benchmarked over 1,000 runs per exit ([`results/phase4/onnx_wcet.csv`](results/phase4/onnx_wcet.csv)):

| Exit | Backend | p50 (ms) | p95 (ms) | p99 (ms) | Tail Ratio (`p99/p50`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | PyTorch FP32 | 0.394 | 0.499 | 0.501 | 1.270× |
| **1** | ONNX CUDA | 0.517 | 0.531 | 0.545 | 1.055× |
| **2** | PyTorch FP32 | 0.736 | 0.810 | 0.852 | 1.157× |
| **2** | ONNX CUDA | 0.868 | 0.876 | 0.889 | 1.024× |
| **3** | PyTorch FP32 | 2.282 | 2.301 | 2.336 | 1.023× |
| **3** | ONNX CUDA | 2.495 | 2.544 | 2.572 | 1.031× |

*(Note: Closed-loop CARLA episodes execute PyTorch FP32 via `BranchyResNet34.forward_exit` while ONNX CUDA graphs in `checkpoints/onnx/` provide the static WCET tail-variance comparison.)*

### 2. Closed-Loop 36-Episode CARLA Sweep

Subprocess-isolated sweep across `4 policies × 3 speeds (30, 60, 90 km/h) × 3 GPU contention scales (1×, 5×, 10×)` ([`results/phase4/summary.csv`](results/phase4/summary.csv)):

| GPU Load | Policy | Episodes | Collisions | Mean Miss Rate | Mean GPU / Tick | Mean Utility (0–1) | Exits (`0 / 1 / 2 / 3`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1×** | `linucb` | 3 | **0** | 0.00% | 1.87 ms | 0.655 | `38 / 2 / 560 / 0` |
| **1×** | `ssc_adaptive` | 3 | **0** | 0.00% | 3.32 ms | 0.828 | `103 / 0 / 0 / 497` |
| **1×** | `static_exit1` | 3 | 1 | 15.96% | 1.37 ms | 0.294 | `0 / 494 / 0 / 0` |
| **1×** | `static_exit3` | 3 | 3 | 47.21% | 3.94 ms | 0.528 | `0 / 0 / 0 / 375` |
| **5×** | `linucb` | 3 | **0** | 0.00% | 9.04 ms | 0.657 | `36 / 1 / 563 / 0` |
| **5×** | `ssc_adaptive` | 3 | **0** | 0.00% | 9.67 ms | 0.668 | `37 / 0 / 540 / 23` |
| **5×** | `static_exit1` | 3 | 1 | 15.96% | 6.85 ms | 0.294 | `0 / 494 / 0 / 0` |
| **5×** | `static_exit3` | 3 | 3 | 49.71% | 20.06 ms | 0.503 | `0 / 0 / 0 / 376` |
| **10×** | `linucb` | 3 | **0** | **1.67%** | 14.59 ms | 0.395 | `19 / 468 / 113 / 0` |
| **10×** | `ssc_adaptive` | 3 | **0** | 2.17% | 15.30 ms | 0.418 | `17 / 430 / 150 / 3` |
| **10×** | `static_exit1` | 3 | 1 | 16.99% | 14.50 ms | 0.291 | `0 / 493 / 0 / 0` |
| **10×** | `static_exit3` | 3 | 3 | 73.58% | 39.28 ms | 0.264 | `0 / 0 / 0 / 278` |

![Phase 4 Pareto Frontier](results/figures/fig1_phase4_pareto_frontier.png)
![Phase 4 Speed Stress Test](results/figures/fig2_phase4_speed_stress.png)

---

## Repository Structure

```text
savvy-tpqd/
├── savvy_tpqd_final_report.pdf            # Primary Technical Paper (Phases 1–4 synthesis)
├── requirements.txt                       # Python dependencies (PyTorch CUDA 12.1, ONNX, CARLA)
├── configs/latency_profile.json           # Offline RTX 4050 CUDA latency profile
├── checkpoints/linucb_scheduler.npz       # Trained 6D LinUCB bandit matrices
├── docs/reports/                          # Supporting engineering audit trail (Phase 2–3 PDFs)
├── results/
│   ├── figures/                           # Phase 2–4 diagnostic & Pareto figures
│   ├── phase4/
│   │   ├── summary.csv                    # 36-episode aggregated benchmark table
│   │   ├── onnx_wcet.csv                  # PyTorch vs. ONNX CUDA WCET table
│   │   └── episodes/                      # 36 closed-loop CARLA episode CSV logs
│   └── archive/                           # Earlier Phase 2 & Phase 3 calibration runs
└── src/
    ├── models/branchy_resnet.py           # 3-exit BranchyResNet34 backbone
    ├── data/kitti_tpqd.py                 # KITTI 2D crop + FreeSpace dataset
    ├── training/
    │   ├── train_multi_exit.py            # Joint multi-exit ResNet-34 trainer
    │   └── train_linucb.py                # 3,000-episode LinUCB bandit trainer
    ├── control/ssc_supervisor.py          # SafetyCriticalSupervisor (SSC plane)
    ├── scheduler/linucb_bandit.py         # Disjoint LinUCB runtime selector
    ├── sim/carla_runner.py                # 40 Hz synchronous CARLA 0.9.16 client
    └── benchmark/
        ├── profile_exits.py               # Offline CUDA-event exit profiler
        ├── export_onnx.py                 # Static opset-17 ONNX exporter
        ├── profile_onnx.py                # PyTorch vs. ONNX CUDA WCET benchmarker
        ├── run_phase4_suite.py            # Automated 36-episode CARLA sweep
        └── plot_phase4_results.py         # Phase 4 portfolio figure generator
```

---

## Reproducibility & Usage

Activate the environment:
```bash
source .venv/bin/activate
```

**Phase 1 — Train Multi-Exit Perception & Profile GPU Latencies**
```bash
python -m src.training.train_multi_exit
python -m src.benchmark.profile_exits
```

**Phase 3 — Train LinUCB Latency Scheduler**
```bash
python -m src.training.train_linucb
```

**Phase 4 — ONNX WCET Benchmark, CARLA Closed-Loop Sweep & Plots**
```bash
python -m src.benchmark.export_onnx
python -m src.benchmark.profile_onnx

# With CARLA 0.9.16 server running on localhost:2000:
python -m src.benchmark.run_phase4_suite
python -m src.benchmark.plot_phase4_results
```

---

## Technical Reports

### Primary Research Paper
- **[Savvy-TPQD Final Technical Report (Phases 1–4)](savvy_tpqd_final_report.pdf)** — End-to-end architecture, mathematical formulations, diagnostic resolutions, ONNX WCET study, and 36-episode CARLA verification.

### Supporting Engineering Audit Trail (`docs/reports/`)
- [Phase 2 (Run 1) Evaluation Report](docs/reports/phase2_run1_evaluation_report.pdf) — Initial closed-loop verification & root-cause calibration findings.
- [Phase 2 (Run 2) Calibrated Evaluation Report](docs/reports/phase2_run2_evaluation_report.pdf) — Post-patch 70 km/h cut-in & exit-degradation proof.
- [Phase 3 Evaluation Report](docs/reports/phase3_evaluation_report.pdf) — LinUCB contextual bandit ablation & Tick-66/Exit-0 diagnostic discovery.
