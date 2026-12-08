# GPQA Diamond Inference Cost Frontier (2023–2026)

An empirical analysis tracking the **true total inference cost** (including hidden test-time reasoning tokens) required to reach fixed capability thresholds on **GPQA Diamond** across 15 quarterly milestone models from 2023 to 2026.

![GPQA Diamond Inference Cost Frontier](outputs/gpqa_cost_frontier.png)

## Key Findings

* **Rapid 2025 Cost Drop for Human-Expert Reasoning (≥70%):** The minimum cost to run a standardized 198-question GPQA Diamond evaluation at ≥70% accuracy dropped **5.5× in eight months**, from **\$76.30** (`o1 (high)`, Dec 2024) down to **\$13.79** (`GPT-5 (high)`, Aug 2025).
* **2026 Plateau as Reasoning Token Budgets Expanded:** Across 2026 releases, models pushed accuracy to **93%–97%** (`Gemini 3 Pro`, `Gemini 3.1 Pro`, `GPT-5.5`, `GPT-6 Astra`, `Gemini 4 Hydrogen`), but spent up to **5.88 million** output and reasoning tokens per 198-question pass—keeping total benchmark cost above the **\$13.79** floor set in August 2025.
* **Standard Models Remain Cheapest at Baseline (≥50%):** For basic scientific reasoning above the 25% random-guessing baseline, `Claude 3.5 Sonnet` (**\$1.42** per 198 questions, June 2024) remains cheaper than subsequent reasoning models due to low output token counts.

## Data Sources & Methodology

1. **Benchmark Scores & Release Dates:** Sourced from Epoch AI’s public GPQA Diamond dataset (`data/gpqa_diamond.csv`).
2. **Token Usage Normalization:** Extracted from Epoch AI’s Inspect AI evaluation logs (`logs.epoch.ai/inspect-viewer`) for 15 quarterly milestone releases. All evaluations are normalized to a standard **198-question pass** (adjusting for 8× and 16× multi-sample runs), and billable completion tokens are computed as `Total Tokens − Input Tokens` to avoid double-counting across providers that bundle reasoning tokens into output totals.
3. **Launch-Date API Pricing:** Matched against Epoch AI’s Frontier/Notable AI Models dataset (`API prices`) and official provider launch pricing pages (`data/verified_gpqa_final_15models.csv`).

## Repository Structure

```text
gpqa-inference-cost-frontier/
├── README.md
├── requirements.txt
├── data/
│   ├── gpqa_diamond.csv                  # Epoch AI GPQA Diamond benchmark data
│   └── verified_gpqa_final_15models.csv  # Normalized token counts, launch prices, & costs
├── src/
│   └── plot_cost_frontier.py             # Reproducible analysis & plotting script
└── outputs/
    └── gpqa_cost_frontier.png            # 300 DPI output chart
```

## Quickstart

```bash
pip install -r requirements.txt
python src/plot_cost_frontier.py
```
