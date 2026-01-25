"""
실험 6-10에 대한 고급 시각화 생성 스크립트.

생성되는 그래프:
1. 실험 진행 추이 (Line Chart) - 단계별 개선 추이
2. Scene-wise Heatmap - 실험별 scene 성공률
3. Object vs Target Scatter Plot - 두 메트릭의 관계

실행 예:
    python scripts/plot_experiments_6_10_advanced.py
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Any

# seaborn이 있으면 사용
try:
    import seaborn as sns
    sns.set_style("whitegrid")
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "experiments" / "report"

EXPERIMENT_NUMBERS = [6, 7, 8, 9, 10]
EXPERIMENT_LABELS = {
    6: "Exp #6\n(Global Baseline)",
    7: "Exp #7\n(Region Baseline)",
    8: "Exp #8\n(Hybrid+Fusion)",
    9: "Exp #9\n(+Target Prior)",
    10: "Exp #10\n(Full Config)"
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


def load_experiment_data(exp_num: int) -> Dict[str, Any]:
    """실험 데이터 로드"""
    results_path = REPORT_DIR / str(exp_num) / "results.json"
    if not results_path.exists():
        return None
    
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_progress_trend(output_path: Path):
    """실험 진행 추이 (Line Chart)"""
    exp_nums = []
    metrics_data = {key: [] for key in METRIC_KEYS}
    
    for exp_num in EXPERIMENT_NUMBERS:
        data = load_experiment_data(exp_num)
        if data is None:
            continue
        
        exp_nums.append(exp_num)
        metrics = data.get("metrics", {})
        for key in METRIC_KEYS:
            metrics_data[key].append(metrics.get(key, 0.0))
    
    if not exp_nums:
        print("실험 데이터를 찾을 수 없습니다.")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Line plot
    for i, (key, label) in enumerate(zip(METRIC_KEYS, METRIC_LABELS)):
        ax.plot(exp_nums, metrics_data[key], 
               marker='o', linewidth=2, markersize=8, 
               label=label, alpha=0.8)
    
    ax.set_xlabel("Experiment Number", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Vision–Language Grounding MVP: Experiment Progress Trend (6-10)", 
                fontsize=14, fontweight="bold", pad=20)
    ax.set_ylim(0, 1)
    ax.set_xticks(exp_nums)
    ax.set_xticklabels([EXPERIMENT_LABELS.get(n, f"Exp #{n}") for n in exp_nums], 
                      rotation=15, ha="right")
    ax.legend(loc="best", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3)
    
    # 값 표시
    for key, label in zip(METRIC_KEYS, METRIC_LABELS):
        for i, (exp_num, value) in enumerate(zip(exp_nums, metrics_data[key])):
            ax.text(exp_num, value + 0.03, f"{value:.2f}", 
                   ha="center", va="bottom", fontsize=8)
    
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Progress trend plot saved -> {output_path}")


def plot_scene_wise_heatmap(output_path: Path):
    """Scene-wise 성공률 Heatmap"""
    all_scenes = set()
    scene_data = {}  # {exp_number: {scene_id: success_rate}}
    
    for exp_num in EXPERIMENT_NUMBERS:
        data = load_experiment_data(exp_num)
        if data is None:
            continue
        
        detailed_results = data.get("detailed_results", [])
        exp_scenes = {}
        
        for result in detailed_results:
            scene_id = result.get("scene_id", "")
            success = result.get("success", False)
            all_scenes.add(scene_id)
            
            if scene_id not in exp_scenes:
                exp_scenes[scene_id] = {"success": 0, "total": 0}
            
            exp_scenes[scene_id]["total"] += 1
            if success:
                exp_scenes[scene_id]["success"] += 1
        
        # 성공률 계산
        scene_rates = {}
        for scene_id, counts in exp_scenes.items():
            if counts["total"] > 0:
                scene_rates[scene_id] = counts["success"] / counts["total"]
            else:
                scene_rates[scene_id] = 0.0
        
        scene_data[exp_num] = scene_rates
    
    if not all_scenes:
        print("Scene 데이터가 없습니다.")
        return
    
    # 데이터 매트릭스 준비
    sorted_scenes = sorted(all_scenes)
    sorted_exp_nums = [n for n in EXPERIMENT_NUMBERS if n in scene_data]
    
    data_matrix = []
    for exp_num in sorted_exp_nums:
        row = [scene_data[exp_num].get(scene_id, 0.0) for scene_id in sorted_scenes]
        data_matrix.append(row)
    
    data_matrix = np.array(data_matrix)
    
    # Heatmap 생성
    fig, ax = plt.subplots(figsize=(max(14, len(sorted_scenes) * 0.9), 
                                    max(6, len(sorted_exp_nums) * 0.7)))
    
    if HAS_SEABORN:
        sns.heatmap(
            data_matrix,
            annot=True,
            fmt='.2f',
            cmap='RdYlGn',
            vmin=0,
            vmax=1,
            xticklabels=sorted_scenes,
            yticklabels=[EXPERIMENT_LABELS.get(n, f"Exp #{n}") for n in sorted_exp_nums],
            cbar_kws={'label': 'Success Rate'},
            linewidths=0.5,
            linecolor='gray',
            ax=ax
        )
    else:
        im = ax.imshow(data_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Success Rate', fontsize=10)
        
        ax.set_xticks(range(len(sorted_scenes)))
        ax.set_yticks(range(len(sorted_exp_nums)))
        ax.set_xticklabels(sorted_scenes)
        ax.set_yticklabels([EXPERIMENT_LABELS.get(n, f"Exp #{n}") for n in sorted_exp_nums])
        
        for i in range(len(sorted_exp_nums)):
            for j in range(len(sorted_scenes)):
                text = ax.text(j, i, f'{data_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)
    
    ax.set_title(
        'Vision–Language Grounding MVP: Scene-wise Success Rate (Experiments 6-10)',
        fontsize=14,
        fontweight='bold',
        pad=20
    )
    ax.set_xlabel('Scene ID', fontsize=12, fontweight="bold")
    ax.set_ylabel('Experiments', fontsize=12, fontweight="bold")
    
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Scene-wise heatmap saved -> {output_path}")


def plot_object_target_scatter(output_path: Path):
    """Object vs Target 정확도 Scatter Plot"""
    exp_nums = []
    object_accs = []
    target_accs = []
    success_rates = []
    
    for exp_num in EXPERIMENT_NUMBERS:
        data = load_experiment_data(exp_num)
        if data is None:
            continue
        
        metrics = data.get("metrics", {})
        exp_nums.append(exp_num)
        object_accs.append(metrics.get("object_selection_accuracy", 0.0))
        target_accs.append(metrics.get("target_grounding_accuracy", 0.0))
        success_rates.append(metrics.get("instruction_success_rate", 0.0))
    
    if not exp_nums:
        print("실험 데이터를 찾을 수 없습니다.")
        return
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Scatter plot with size based on instruction success rate
    scatter = ax.scatter(object_accs, target_accs, 
                        s=[s*500 + 100 for s in success_rates],
                        c=exp_nums, cmap='viridis',
                        alpha=0.7, edgecolors='black', linewidths=2)
    
    # 라벨 추가
    for i, exp_num in enumerate(exp_nums):
        label = f"Exp #{exp_num}"
        ax.annotate(label, (object_accs[i], target_accs[i]),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, fontweight="bold")
    
    ax.set_xlabel("Object Selection Accuracy", fontsize=12, fontweight="bold")
    ax.set_ylabel("Target Grounding Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Object vs Target Accuracy: Experiments 6-10\n" +
                "(Marker size = Instruction Success Rate)",
                fontsize=14, fontweight="bold", pad=20)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1)  # 대각선
    
    # Colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Experiment Number', fontsize=10)
    
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Object vs Target scatter plot saved -> {output_path}")


def main():
    """메인 함수"""
    print("실험 6-10 고급 시각화 생성 중...\n")
    
    # 1. 실험 진행 추이
    print("1. 실험 진행 추이 그래프 생성 중...")
    progress_path = REPORT_DIR / "experiments_6_10_progress_trend.png"
    plot_progress_trend(progress_path)
    
    # 2. Scene-wise heatmap
    print("\n2. Scene-wise heatmap 생성 중...")
    heatmap_path = REPORT_DIR / "experiments_6_10_scene_heatmap.png"
    plot_scene_wise_heatmap(heatmap_path)
    
    # 3. Object vs Target scatter
    print("\n3. Object vs Target scatter plot 생성 중...")
    scatter_path = REPORT_DIR / "experiments_6_10_scatter.png"
    plot_object_target_scatter(scatter_path)
    
    print("\n✅ 모든 시각화 생성 완료!")


if __name__ == "__main__":
    main()
