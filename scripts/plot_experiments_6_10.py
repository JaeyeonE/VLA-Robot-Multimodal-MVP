"""
실험 6, 7, 8, 9, 10의 성능을 한 그래프로 비교하는 스크립트.

실행 예:

    python scripts/plot_experiments_6_10.py

실행 후에는 `experiments/report/experiments_6_10_comparison.png`가 생성됩니다.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "experiments" / "report"


CONFIGS = {
    "Exp #6\n(Global Baseline)": REPORT_DIR / "6" / "results.json",
    "Exp #7\n(Region Baseline)": REPORT_DIR / "7" / "results.json",
    "Exp #8\n(Hybrid+Fusion)": REPORT_DIR / "8" / "results.json",
    "Exp #9\n(+Target Prior)": REPORT_DIR / "9" / "results.json",
    "Exp #10\n(Full Config)": REPORT_DIR / "10" / "results.json",
}

METRIC_KEYS = [
    "object_selection_accuracy",
    "target_grounding_accuracy",
    "instruction_success_rate",
]

METRIC_LABELS = [
    "Object Selection",
    "Target Grounding",
    "Instruction Success",
]


def load_metrics():
    exp_names = list(CONFIGS.keys())
    values = []

    for name in exp_names:
        path = CONFIGS[name]
        if not path.exists():
            print(f"[WARNING] {path} not found, skipping...")
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        m = data["metrics"]
        values.append([m[k] for k in METRIC_KEYS])

    return exp_names, values


def plot_overall(exp_names, values, output_path: Path):
    x = list(range(len(exp_names)))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, label in enumerate(METRIC_LABELS):
        xs = [v + (i - 1) * width for v in x]
        ys = [row[i] for row in values]
        ax.bar(xs, ys, width, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels(exp_names, rotation=0, ha="center")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Vision–Language Grounding MVP: Experiments 6-10 Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # Add value labels on bars
    for i, label in enumerate(METRIC_LABELS):
        xs = [v + (i - 1) * width for v in x]
        ys = [row[i] for row in values]
        for j, (x_pos, y_pos) in enumerate(zip(xs, ys)):
            ax.text(x_pos, y_pos + 0.02, f"{y_pos:.2f}", 
                   ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Saved overall comparison plot -> {output_path}")


def main():
    exp_names, values = load_metrics()
    out_path = REPORT_DIR / "experiments_6_10_comparison.png"
    plot_overall(exp_names, values, out_path)


if __name__ == "__main__":
    main()
