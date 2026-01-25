"""
데이터셋 고급 분석: 실험 결과와 연관된 분석

생성되는 분석:
1. Affordance Prior와 데이터셋 분포의 연관성
2. Scene별 난이도 분석 (실험 결과 기반)
3. 데이터셋이 실험 설계에 적합한 이유

실행 예:
    python scripts/analyze_dataset_advanced.py
"""

import json
from pathlib import Path
from collections import Counter, defaultdict
import matplotlib.pyplot as plt
import numpy as np

# seaborn이 있으면 사용
try:
    import seaborn as sns
    sns.set_style("whitegrid")
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "experiments" / "report"

# Affordance priority (실험에서 사용하는 것과 동일)
AFFORDANCE_PRIORITY = {
    "block": 1.0,
    "cube": 0.6,
    "cylinder": 0.5,
    "sphere": 0.3
}


def parse_object_name(name: str):
    """객체 이름에서 색상과 형태 추출"""
    parts = name.split()
    if len(parts) >= 2:
        return parts[0], parts[1]
    return None, None


def load_dataset():
    """데이터셋 로드"""
    scenes = []
    scene_dirs = sorted([d for d in DATA_DIR.iterdir() if d.is_dir() and d.name.startswith("scene_")])
    
    for scene_dir in scene_dirs:
        annotation_path = scene_dir / "annotation.json"
        if not annotation_path.exists():
            continue
        
        with open(annotation_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            scenes.append(data)
    
    return scenes


def load_experiment_results(exp_num: int):
    """실험 결과 로드"""
    results_path = REPORT_DIR / str(exp_num) / "results.json"
    if not results_path.exists():
        return None
    
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


def analyze_affordance_distribution(scenes):
    """Affordance 분포 분석"""
    target_shapes = []
    target_affordance_scores = []
    
    for scene in scenes:
        action = scene.get("action", {})
        target_name = action.get("target", "")
        _, target_shape = parse_object_name(target_name)
        
        if target_shape:
            target_shapes.append(target_shape)
            target_affordance_scores.append(AFFORDANCE_PRIORITY.get(target_shape, 0.0))
    
    return target_shapes, target_affordance_scores


def analyze_scene_difficulty():
    """Scene별 난이도 분석 (실험 결과 기반)"""
    # 실험 6 (baseline)과 실험 9 (best) 결과 비교
    exp6 = load_experiment_results(6)
    exp9 = load_experiment_results(9)
    
    if not exp6 or not exp9:
        return None
    
    scene_difficulty = {}
    
    for result6, result9 in zip(exp6["detailed_results"], exp9["detailed_results"]):
        scene_id = result6["scene_id"]
        success6 = result6.get("success", False)
        success9 = result9.get("success", False)
        
        # 난이도: 둘 다 실패 = 어려움, 하나만 성공 = 보통, 둘 다 성공 = 쉬움
        if not success6 and not success9:
            difficulty = "Hard"
        elif success6 != success9:
            difficulty = "Medium"
        else:
            difficulty = "Easy"
        
        scene_difficulty[scene_id] = {
            "difficulty": difficulty,
            "baseline_success": success6,
            "best_success": success9,
            "improved": not success6 and success9
        }
    
    return scene_difficulty


def plot_affordance_analysis(target_shapes, target_affordance_scores, output_path: Path):
    """Affordance 분포 분석 시각화"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Target 형태 분포
    shape_counts = Counter(target_shapes)
    shapes = sorted(shape_counts.keys(), key=lambda x: AFFORDANCE_PRIORITY.get(x, 0), reverse=True)
    counts = [shape_counts[s] for s in shapes]
    colors_list = [plt.cm.viridis(AFFORDANCE_PRIORITY.get(s, 0)) for s in shapes]
    
    axes[0].bar(shapes, counts, color=colors_list, alpha=0.7, edgecolor='black')
    axes[0].set_title("Target Shape Distribution\n(Higher = Better Affordance)", 
                     fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Shape", fontsize=10)
    axes[0].set_ylabel("Count", fontsize=10)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Affordance score 분포
    axes[1].hist(target_affordance_scores, bins=10, color='steelblue', alpha=0.7, edgecolor='black')
    axes[1].set_title("Target Affordance Score Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Affordance Priority Score", fontsize=10)
    axes[1].set_ylabel("Frequency", fontsize=10)
    axes[1].axvline(np.mean(target_affordance_scores), color='red', linestyle='--', 
                    label=f'Mean: {np.mean(target_affordance_scores):.2f}')
    axes[1].legend()
    
    plt.suptitle("Dataset Affordance Analysis: Why Target Prior Works", 
                fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Affordance analysis plot saved -> {output_path}")


def plot_scene_difficulty_analysis(scene_difficulty, output_path: Path):
    """Scene 난이도 분석 시각화"""
    if not scene_difficulty:
        print("Scene difficulty data not available")
        return
    
    difficulty_counts = Counter([s["difficulty"] for s in scene_difficulty.values()])
    improved_count = sum(1 for s in scene_difficulty.values() if s["improved"])
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 난이도 분포
    difficulties = ["Easy", "Medium", "Hard"]
    counts = [difficulty_counts.get(d, 0) for d in difficulties]
    colors = ['lightgreen', 'orange', 'coral']
    
    axes[0].bar(difficulties, counts, color=colors, alpha=0.7, edgecolor='black')
    axes[0].set_title("Scene Difficulty Distribution\n(Based on Exp #6 vs #9)", 
                     fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Difficulty", fontsize=10)
    axes[0].set_ylabel("Number of Scenes", fontsize=10)
    
    # 값 표시
    for i, (d, c) in enumerate(zip(difficulties, counts)):
        axes[0].text(i, c + 0.1, str(c), ha="center", va="bottom", fontsize=10, fontweight="bold")
    
    # 개선된 scene 비율
    total = len(scene_difficulty)
    improved_pct = (improved_count / total) * 100
    
    axes[1].pie([improved_count, total - improved_count], 
               labels=[f'Improved\n({improved_count})', f'Not Improved\n({total - improved_count})'],
               colors=['lightgreen', 'lightgray'],
               autopct='%1.1f%%',
               startangle=90,
               textprops={'fontsize': 10, 'fontweight': 'bold'})
    axes[1].set_title(f"Scenes Improved by Affordance Prior\n(Exp #6 → #9)", 
                      fontsize=12, fontweight="bold")
    
    plt.suptitle("Dataset Difficulty Analysis: Experimental Validation", 
                fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Scene difficulty analysis plot saved -> {output_path}")


def main():
    """메인 함수"""
    print("데이터셋 고급 분석 시작...\n")
    
    # 데이터셋 로드
    scenes = load_dataset()
    if not scenes:
        print("데이터셋을 찾을 수 없습니다.")
        return
    
    # Affordance 분석
    print("1. Affordance 분포 분석 중...")
    target_shapes, target_affordance_scores = analyze_affordance_distribution(scenes)
    affordance_path = REPORT_DIR / "dataset_affordance_analysis.png"
    plot_affordance_analysis(target_shapes, target_affordance_scores, affordance_path)
    
    # Scene 난이도 분석
    print("\n2. Scene 난이도 분석 중...")
    scene_difficulty = analyze_scene_difficulty()
    difficulty_path = REPORT_DIR / "dataset_scene_difficulty.png"
    plot_scene_difficulty_analysis(scene_difficulty, difficulty_path)
    
    print("\n✅ 모든 고급 분석 완료!")


if __name__ == "__main__":
    main()
