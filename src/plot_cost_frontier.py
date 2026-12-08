from pathlib import Path
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Resolve paths relative to the repository root
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "verified_gpqa_final_15models.csv"
OUTPUT_PATH = REPO_ROOT / "outputs" / "gpqa_cost_frontier.png"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Verified launch-date API prices ($ per 1M input / output tokens)
VERIFIED_PRICES = {
    "gpt-4-0314":                  (30.00, 60.00),
    "gpt-4-0613":                  (30.00, 60.00),
    "claude-2.0":                  (8.00,  24.00),
    "gpt-4-1106-preview":          (10.00, 30.00),
    "claude-3-opus-20240229":      (15.00, 75.00),
    "claude-3-5-sonnet-20240620":  (3.00,  15.00),
    "o1-mini-2024-09-12_high":     (3.00,  12.00),
    "o1-2024-12-17_high":          (15.00, 60.00),
    "gemini-2.5-pro":              (1.25,  10.00),
    "gpt-5-2025-08-07_high":       (1.25,  10.00),
    "gemini-3-pro-preview":        (2.00,  12.00),
    "gemini-3.1-pro-preview_high": (2.00,  12.00),
    "gpt-5.5-pre-release_xhigh":   (5.00,  30.00),
    "gpt-6-astra_max":             (10.00, 50.00),
    "gemini-4-hydrogen_xhigh":     (1.50,   7.50),
}

def main():
    df = pd.read_csv(DATA_PATH)

    # Filter to the 15 commercially priced models and compute total run cost
    df = df[df["model_version"].isin(VERIFIED_PRICES)].copy()
    df["price_in_per_1m"] = df["model_version"].map(lambda m: VERIFIED_PRICES[m][0])
    df["price_out_per_1m"] = df["model_version"].map(lambda m: VERIFIED_PRICES[m][1])
    df["date"] = pd.to_datetime(df["release_date"])
    df["total_cost_usd"] = (
        (df["norm_input_tokens_198q"] / 1e6) * df["price_in_per_1m"]
        + (df["norm_output_thinking_tokens_198q"] / 1e6) * df["price_out_per_1m"]
    )
    df = df.sort_values("date").reset_index(drop=True)

    print("--- Verified Benchmark Cost per 198-Question Run (2023\u20132026) ---")
    print(df[["label", "release_date", "score", "total_cost_usd"]].to_string(index=False))

    # Compute step-down frontiers and log-linear annual cost-reduction rates
    tiers = [
        (0.50, "#0284c7", "\u226550% Score Frontier (Baseline)"),
        (0.70, "#d97706", "\u226570% Score Frontier (Human-Expert)"),
        (0.80, "#7c3aed", "\u226580% Score Frontier (Top Frontier)"),
    ]

    print("\n--- Log-Linear Annual Cost Reduction Rates ---")
    frontier_curves = {}
    for threshold, color, tier_label in tiers:
        sub = df[df["score"] >= threshold].sort_values("date")
        f_dates, f_costs = [], []
        min_cost = np.inf
        for _, r in sub.iterrows():
            if r["total_cost_usd"] < min_cost:
                min_cost = r["total_cost_usd"]
                f_dates.append(r["date"])
                f_costs.append(min_cost)
        frontier_curves[threshold] = (f_dates, f_costs, color, tier_label)

        if len(f_dates) >= 2:
            years = np.array([(d - f_dates[0]).days / 365.25 for d in f_dates])
            slope, _ = np.polyfit(years, np.log10(f_costs), 1)
            annual_factor = 10 ** (-slope)
            print(f"{tier_label}: ~{annual_factor:.2f}x per year (from ${f_costs[0]:.2f} down to ${f_costs[-1]:.2f})")

    # Plot final verified chart
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=300)

    fast = df[~df["is_reasoning"]]
    reas = df[df["is_reasoning"]]

    ax.scatter(
        fast["date"], fast["total_cost_usd"],
        marker="o", s=60, color="#64748b", alpha=0.9,
        label="Standard (fast) model", zorder=4
    )
    ax.scatter(
        reas["date"], reas["total_cost_usd"],
        marker="^", s=70, color="#0f766e", alpha=0.95,
        label="Reasoning (thinking) model", zorder=4
    )

    max_date = df["date"].max() + pd.Timedelta(days=45)
    for threshold, (f_dates, f_costs, color, tier_label) in frontier_curves.items():
        if not f_dates:
            continue
        ax.step(
            f_dates + [max_date], f_costs + [f_costs[-1]],
            where="post", color=color, linewidth=2.2, label=tier_label, zorder=3
        )

    custom_offsets = {
        "GPT-4":             (6, 5),
        "GPT-4 (0613)":      (-48, -13),
        "Claude 2.0":        (6, -12),
        "GPT-4 Turbo":       (6, 5),
        "Claude 3 Opus":     (6, 5),
        "Claude 3.5 Sonnet": (6, -12),
        "o1-mini (high)":    (6, 5),
        "o1 (high)":         (6, 5),
        "Gemini 2.5 Pro":    (-85, -13),
        "GPT-5 (high)":      (6, -11),
        "Gemini 3 Pro":      (6, 5),
        "Gemini 3.1 Pro":    (6, 5),
        "GPT-5.5 (xhigh)":   (-45, -13),
        "GPT-6 Astra":       (6, -11),
        "Gemini 4 Hydrogen": (-112, 6),
    }

    for _, r in df.iterrows():
        dx, dy = custom_offsets.get(r["label"], (6, 5))
        ax.annotate(
            f"{r['label']} ({r['score']*100:.0f}%)",
            (r["date"], r["total_cost_usd"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.6,
            color="#1e293b",
            zorder=5,
        )

    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100])
    ax.set_ylim(0.9, 120)
    ax.set_xlim(df["date"].min() - pd.Timedelta(days=45), max_date + pd.Timedelta(days=60))
    ax.set_ylabel("Total Benchmark Inference Cost per 198 Questions (USD, log scale)", fontsize=9.8, fontweight="bold", color="#1e293b")
    ax.set_xlabel("Model Release Date", fontsize=10, fontweight="bold", color="#1e293b")
    ax.set_title(
        "Total Inference Cost to Reach GPQA Diamond Capability Tiers (2023\u20132026)",
        fontsize=11.5, fontweight="bold", pad=14, color="#0f172a"
    )

    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"${y:,.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(True, which="major", axis="y", linestyle="--", linewidth=0.6, color="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300)
    print(f"\nSaved polished chart to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()

