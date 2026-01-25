"""
데이터셋 통계 및 시각화 생성 스크립트.

생성되는 분석:
1. 색상/형태 분포
2. Object/Target의 색상/형태 분포
3. Scene별 객체 수 분포
4. 데이터셋 다양성 분석

실행 예:
    python scripts/analyze_dataset.py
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


def parse_object_name(name: str):
    """객체 이름에서 색상과 형태 추출"""
    parts = name.split()
    if len(parts) >= 2:
        return parts[0], parts[1]  # color, shape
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


def analyze_dataset(scenes):
    """데이터셋 통계 분석"""
    stats = {
        "total_scenes": len(scenes),
        "colors": Counter(),
        "shapes": Counter(),
        "object_colors": Counter(),
        "object_shapes": Counter(),
        "target_colors": Counter(),
        "target_shapes": Counter(),
        "objects_per_scene": [],
        "color_shape_combinations": Counter(),
    }
    
    for scene in scenes:
        objects = scene.get("objects", [])
        action = scene.get("action", {})
        object_name = action.get("object", "")
        target_name = action.get("target", "")
        
        # Scene별 객체 수
        stats["objects_per_scene"].append(len(objects))
        
        # 전체 객체 색상/형태 분포
        for obj_name in objects:
            color, shape = parse_object_name(obj_name)
            if color and shape:
                stats["colors"][color] += 1
                stats["shapes"][shape] += 1
                stats["color_shape_combinations"][f"{color} {shape}"] += 1
        
        # Object 색상/형태
        obj_color, obj_shape = parse_object_name(object_name)
        if obj_color and obj_shape:
            stats["object_colors"][obj_color] += 1
            stats["object_shapes"][obj_shape] += 1
        
        # Target 색상/형태
        tgt_color, tgt_shape = parse_object_name(target_name)
        if tgt_color and tgt_shape:
            stats["target_colors"][tgt_color] += 1
            stats["target_shapes"][tgt_shape] += 1
    
    return stats


def plot_color_distribution(stats, output_path: Path):
    """색상 분포 시각화"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 전체 색상 분포
    colors = list(stats["colors"].keys())
    counts = list(stats["colors"].values())
    axes[0].bar(colors, counts, color='steelblue', alpha=0.7)
    axes[0].set_title("Overall Color Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Color", fontsize=10)
    axes[0].set_ylabel("Count", fontsize=10)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Object 색상 분포
    obj_colors = list(stats["object_colors"].keys())
    obj_counts = list(stats["object_colors"].values())
    axes[1].bar(obj_colors, obj_counts, color='coral', alpha=0.7)
    axes[1].set_title("Object Color Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Color", fontsize=10)
    axes[1].set_ylabel("Count", fontsize=10)
    axes[1].tick_params(axis='x', rotation=45)
    
    # Target 색상 분포
    tgt_colors = list(stats["target_colors"].keys())
    tgt_counts = list(stats["target_colors"].values())
    axes[2].bar(tgt_colors, tgt_counts, color='lightgreen', alpha=0.7)
    axes[2].set_title("Target Color Distribution", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Color", fontsize=10)
    axes[2].set_ylabel("Count", fontsize=10)
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.suptitle("Dataset Color Distribution Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Color distribution plot saved -> {output_path}")


def plot_shape_distribution(stats, output_path: Path):
    """형태 분포 시각화"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 전체 형태 분포
    shapes = list(stats["shapes"].keys())
    counts = list(stats["shapes"].values())
    axes[0].bar(shapes, counts, color='steelblue', alpha=0.7)
    axes[0].set_title("Overall Shape Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Shape", fontsize=10)
    axes[0].set_ylabel("Count", fontsize=10)
    axes[0].tick_params(axis='x', rotation=45)
    
    # Object 형태 분포
    obj_shapes = list(stats["object_shapes"].keys())
    obj_counts = list(stats["object_shapes"].values())
    axes[1].bar(obj_shapes, obj_counts, color='coral', alpha=0.7)
    axes[1].set_title("Object Shape Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Shape", fontsize=10)
    axes[1].set_ylabel("Count", fontsize=10)
    axes[1].tick_params(axis='x', rotation=45)
    
    # Target 형태 분포
    tgt_shapes = list(stats["target_shapes"].keys())
    tgt_counts = list(stats["target_shapes"].values())
    axes[2].bar(tgt_shapes, tgt_counts, color='lightgreen', alpha=0.7)
    axes[2].set_title("Target Shape Distribution", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Shape", fontsize=10)
    axes[2].set_ylabel("Count", fontsize=10)
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.suptitle("Dataset Shape Distribution Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Shape distribution plot saved -> {output_path}")


def plot_object_target_comparison(stats, output_path: Path):
    """Object vs Target 비교 시각화"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # 색상 비교
    all_colors = sorted(set(list(stats["object_colors"].keys()) + list(stats["target_colors"].keys())))
    obj_color_counts = [stats["object_colors"].get(c, 0) for c in all_colors]
    tgt_color_counts = [stats["target_colors"].get(c, 0) for c in all_colors]
    
    x = np.arange(len(all_colors))
    width = 0.35
    
    axes[0].bar(x - width/2, obj_color_counts, width, label='Object', color='coral', alpha=0.7)
    axes[0].bar(x + width/2, tgt_color_counts, width, label='Target', color='lightgreen', alpha=0.7)
    axes[0].set_xlabel("Color", fontsize=10)
    axes[0].set_ylabel("Count", fontsize=10)
    axes[0].set_title("Object vs Target: Color Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(all_colors, rotation=45, ha="right")
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # 형태 비교
    all_shapes = sorted(set(list(stats["object_shapes"].keys()) + list(stats["target_shapes"].keys())))
    obj_shape_counts = [stats["object_shapes"].get(s, 0) for s in all_shapes]
    tgt_shape_counts = [stats["target_shapes"].get(s, 0) for s in all_shapes]
    
    x = np.arange(len(all_shapes))
    axes[1].bar(x - width/2, obj_shape_counts, width, label='Object', color='coral', alpha=0.7)
    axes[1].bar(x + width/2, tgt_shape_counts, width, label='Target', color='lightgreen', alpha=0.7)
    axes[1].set_xlabel("Shape", fontsize=10)
    axes[1].set_ylabel("Count", fontsize=10)
    axes[1].set_title("Object vs Target: Shape Distribution", fontsize=12, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(all_shapes, rotation=45, ha="right")
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.suptitle("Object vs Target Comparison", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Object vs Target comparison plot saved -> {output_path}")


def plot_objects_per_scene(stats, output_path: Path):
    """Scene별 객체 수 분포"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    objects_per_scene = stats["objects_per_scene"]
    unique_counts, counts = np.unique(objects_per_scene, return_counts=True)
    
    ax.bar(unique_counts, counts, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xlabel("Number of Objects per Scene", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Scenes", fontsize=12, fontweight="bold")
    ax.set_title("Distribution of Objects per Scene", fontsize=14, fontweight="bold", pad=20)
    ax.grid(axis='y', alpha=0.3)
    
    # 값 표시
    for x, y in zip(unique_counts, counts):
        ax.text(x, y + 0.1, str(int(y)), ha="center", va="bottom", fontsize=10, fontweight="bold")
    
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"[OK] Objects per scene plot saved -> {output_path}")


def print_statistics(stats):
    """통계 출력"""
    print("\n" + "="*60)
    print("Dataset Statistics")
    print("="*60)
    print(f"Total Scenes: {stats['total_scenes']}")
    print(f"Average Objects per Scene: {np.mean(stats['objects_per_scene']):.2f}")
    print(f"Min Objects per Scene: {min(stats['objects_per_scene'])}")
    print(f"Max Objects per Scene: {max(stats['objects_per_scene'])}")
    print(f"\nTotal Unique Colors: {len(stats['colors'])}")
    print(f"Total Unique Shapes: {len(stats['shapes'])}")
    print(f"Total Unique Color-Shape Combinations: {len(stats['color_shape_combinations'])}")
    print("\n" + "="*60 + "\n")


def main():
    """메인 함수"""
    print("데이터셋 분석 시작...\n")
    
    # 데이터셋 로드
    scenes = load_dataset()
    if not scenes:
        print("데이터셋을 찾을 수 없습니다.")
        return
    
    # 통계 분석
    stats = analyze_dataset(scenes)
    print_statistics(stats)
    
    # 시각화 생성
    print("시각화 생성 중...\n")
    
    # 1. 색상 분포
    color_path = REPORT_DIR / "dataset_color_distribution.png"
    plot_color_distribution(stats, color_path)
    
    # 2. 형태 분포
    shape_path = REPORT_DIR / "dataset_shape_distribution.png"
    plot_shape_distribution(stats, shape_path)
    
    # 3. Object vs Target 비교
    comparison_path = REPORT_DIR / "dataset_object_target_comparison.png"
    plot_object_target_comparison(stats, comparison_path)
    
    # 4. Scene별 객체 수
    objects_per_scene_path = REPORT_DIR / "dataset_objects_per_scene.png"
    plot_objects_per_scene(stats, objects_per_scene_path)
    
    print("\n✅ 모든 데이터셋 분석 완료!")


if __name__ == "__main__":
    main()
