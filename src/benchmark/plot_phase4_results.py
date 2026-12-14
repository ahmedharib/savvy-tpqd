from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv("results/phase4/summary.csv")
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    policies = ["static_exit3", "static_exit1", "ssc_adaptive", "linucb"]
    labels = {
        "static_exit3": "Static Exit 3",
        "static_exit1": "Static Exit 1",
        "ssc_adaptive": "SSC Adaptive",
        "linucb": "LinUCB RL",
    }
    colors = {
        "static_exit3": "#dc2626",
        "static_exit1": "#d97706",
        "ssc_adaptive": "#0f766e",
        "linucb": "#2563eb",
    }

    offsets = {
        "static_exit3": (8, 6, "left"),
        "static_exit1": (0, -24, "center"),
        "ssc_adaptive": (-8, 10, "right"),
        "linucb": (-8, -22, "right"),
    }

    # --- Figure 1: Pareto Frontier Across Contention Regimes ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), dpi=160, sharey=True)
    fig.suptitle("Phase 4 Pareto Frontier: Deadline Compliance vs. Semantic Utility (Averaged Across 30/60/90 km/h)",
                 fontsize=12, fontweight="bold")

    for ax, scale in zip(axes, [1.0, 5.0, 10.0]):
        sub = df[df["latency_scale"] == scale]
        agg = sub.groupby("policy").agg(
            compliance=("deadline_miss_pct", lambda s: 100.0 - s.mean()),
            utility=("eff_semantic_utility", "mean"),
            gpu_ms=("mean_gpu_ms", "mean"),
            crashes=("collision", "sum"),
        )
        local_offsets = dict(offsets)
        if "ssc_adaptive" in agg.index and "linucb" in agg.index:
            u_ssc = agg.loc["ssc_adaptive", "utility"]
            u_rl = agg.loc["linucb", "utility"]
            if abs(u_ssc - u_rl) < 0.08 and min(u_ssc, u_rl) < 0.5:
                # Stack both adaptive labels cleanly above the Static Exit 1 marker
                if u_ssc >= u_rl:
                    local_offsets["ssc_adaptive"] = (-8, 28, "right")
                    local_offsets["linucb"] = (-10, 0, "right")
                else:
                    local_offsets["linucb"] = (-8, 28, "right")
                    local_offsets["ssc_adaptive"] = (-10, 0, "right")
            elif u_rl > u_ssc:
                local_offsets["linucb"] = (-8, 10, "right")
                local_offsets["ssc_adaptive"] = (-8, -22, "right")

        for p in policies:
            if p not in agg.index:
                continue
            r = agg.loc[p]
            marker = "X" if r["crashes"] > 0 else "o"
            dx, dy, ha = local_offsets[p]
            ax.scatter(r["compliance"], r["utility"], s=140, color=colors[p], marker=marker,
                       edgecolor="black", linewidth=0.8, label=f"{labels[p]} ({int(r['crashes'])} crashes)")
            ax.annotate(f"{labels[p]}\n({r['gpu_ms']:.1f} ms/t)",
                        xy=(r["compliance"], r["utility"]),
                        xytext=(dx, dy), textcoords="offset points", ha=ha,
                        fontsize=7.5, fontweight="bold", color=colors[p])
        ax.set_title(f"{int(scale)}× GPU Load Regime", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Deadline Compliance (%)", fontsize=9)
        ax.set_xlim(-5, 110)
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.3, loc="upper left")

    axes[0].set_ylabel("Effective Semantic Utility (0–1)", fontsize=9.5)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_dir / "fig1_phase4_pareto_frontier.png", dpi=160)
    plt.close(fig)

    # --- Figure 2: Collision & Deadline-Miss Breakdown Across Speeds (10x Contention) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    fig.suptitle("Severe Contention Stress Test (10× GPU Load) Across Urban, Arterial & Highway Speeds",
                 fontsize=12, fontweight="bold")

    sub10 = df[df["latency_scale"] == 10.0]
    speeds = [30.0, 60.0, 90.0]
    x = np.arange(len(speeds))
    w = 0.2

    for i, p in enumerate(policies):
        p_df = sub10[sub10["policy"] == p].set_index("speed_kmh")
        miss_vals = [p_df.loc[s, "deadline_miss_pct"] if s in p_df.index else 0 for s in speeds]
        gpu_vals = [p_df.loc[s, "total_gpu_ms"] / 1000.0 if s in p_df.index else 0 for s in speeds]
        axes[0].bar(x + (i - 1.5) * w, miss_vals, width=w, color=colors[p], label=labels[p])
        axes[1].bar(x + (i - 1.5) * w, gpu_vals, width=w, color=colors[p], label=labels[p])

    axes[0].set_title("Deadline Miss Rate (%) by Speed", fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{int(s)} km/h" for s in speeds])
    axes[0].set_ylabel("Deadline Miss Rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, axis="y", alpha=0.25)

    axes[1].set_title("Total GPU Inference Compute (s) per Episode", fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{int(s)} km/h" for s in speeds])
    axes[1].set_ylabel("Cumulative GPU Time (seconds)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_dir / "fig2_phase4_speed_stress.png", dpi=160)
    plt.close(fig)
    print(f"Saved portfolio figures to {out_dir}/")


if __name__ == "__main__":
    main()
