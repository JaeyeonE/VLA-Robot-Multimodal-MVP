import sys
from pathlib import Path

# 프로젝트 루트를 sys.path에 추가
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

import json
from models.vision_encoder import CLIPMatcher
from models.fusion import resolve_object, resolve_with_exclusion
from scripts.report_generator import ReportGenerator
from scripts.experiment_tracker import ExperimentTracker

DATA_DIR = Path("data/processed")
REPORT_DIR = Path("experiments/report")

# 기본 실험 설정 (최종 실험 설정)
DEFAULT_EXPERIMENT_CONFIG = {
    "matching_method": "hybrid",  # "basic", "context", "decomposed", "hybrid"
    "action_context": "pick",  # "pick", "place", "target"
    "use_decomposed": True,
    "color_weight": 0.6,  # Color-first: 색상에 더 높은 가중치
    "shape_weight": 0.4,  # Shape-second: 형태는 보조
    "decomposed_weight": 0.5,  # hybrid에서 분해 매칭의 가중치
    "use_target_prior": True,  # Target affordance prior 사용 여부
    "use_role_aware_prompt": True,  # Role-aware prompt 사용 여부 (효과 큼)
    "use_region": False,  # region-level CLIP 사용 여부 (bbox가 있을 때만 의미 있음)
}


def run(
    config: dict | None = None,
    scene_ids: list[str] | None = None,
    generate_report: bool = True,
    track_experiment: bool = True,
):
    """
    단일 실험 실행 함수.

    - config: 실험 설정 딕셔너리 (None이면 DEFAULT_EXPERIMENT_CONFIG 사용)
    - scene_ids: 특정 scene_id 리스트만 대상으로 실험 (None이면 전체)
    - generate_report: 보고서/그래프/CSV/JSON 생성 여부
    - track_experiment: ExperimentTracker에 요약 기록 여부
    """
    matcher = CLIPMatcher()
    results: list[dict] = []
    detailed_results: list[dict] = []

    config = {**DEFAULT_EXPERIMENT_CONFIG, **(config or {})}

    print("실험 시작...")
    print(f"설정: {config}\n")

    # scene 필터링을 위한 set (성능 이유로 미리 생성)
    scene_filter = set(scene_ids) if scene_ids is not None else None

    for scene_dir in sorted(DATA_DIR.iterdir()):
        if not scene_dir.is_dir():
            continue

        if scene_filter is not None and scene_dir.name not in scene_filter:
            continue

        annotation_path = scene_dir / "annotation.json"
        image_path = scene_dir / "image.png"

        if not annotation_path.exists() or not image_path.exists():
            continue

        with open(annotation_path, "r", encoding="utf-8") as f:
            ann = json.load(f)

        scene_id = ann.get("scene_id", scene_dir.name)
        objects = ann["objects"]
        instruction = ann.get("instruction", "")
        gt_object = ann["action"]["object"]
        gt_target = ann["action"]["target"]

        # region 정보 (scene.json) 로드
        scene_json_path = scene_dir / "scene.json"
        region_map: dict[str, list[int]] = {}
        if scene_json_path.exists():
            with open(scene_json_path, "r", encoding="utf-8") as f:
                scene_data = json.load(f)
            for obj in scene_data.get("objects", []):
                bbox = obj.get("bbox")
                if isinstance(bbox, list) and len(bbox) == 4:
                    region_map[obj["name"]] = bbox

        # 매칭 방식에 따라 다른 메서드 사용
        matching_method = config["matching_method"]
        use_role_aware = config.get("use_role_aware_prompt", True)
        use_region = bool(region_map) and config.get("use_region", False)

        # 매 iteration마다 target_clip_scores를 초기화 (이전 루프의 값이 남지 않도록)
        target_clip_scores: dict | None = None

        if matching_method == "basic":
            if use_region:
                # Region-aware + role-aware prompt
                object_scores = matcher.match_region_basic(
                    str(image_path), region_map, objects, prompt_type="object"
                )
                target_scores = matcher.match_region_basic(
                    str(image_path), region_map, objects, prompt_type="target"
                )
                clip_scores = object_scores
                target_clip_scores = target_scores
            elif use_role_aware:
                object_scores = matcher.match(str(image_path), objects, prompt_type="object")
                target_scores = matcher.match(str(image_path), objects, prompt_type="target")
                clip_scores = object_scores
                target_clip_scores = target_scores
            else:
                clip_scores = matcher.match(str(image_path), objects)
        elif matching_method == "context":
            # 현재 context 모드는 global CLIP만 사용 (region-aware 확장은 추후 가능)
            # object는 pick, target은 target 컨텍스트 사용
            object_scores = matcher.match_with_context(
                str(image_path),
                objects,
                action_context=config["action_context"],
                use_target_prior=False,  # object에는 prior 불필요
            )
            target_scores = matcher.match_with_context(
                str(image_path),
                objects,
                action_context="target",
                use_target_prior=config.get("use_target_prior", True),
            )
            clip_scores = object_scores  # object 선택용
            target_clip_scores = target_scores  # target 선택용
        elif matching_method == "decomposed":
            # Decomposed는 색상/형태 분리 매칭이므로 role-aware / region-aware는 적용 안 함
            clip_scores = matcher.match_decomposed(
                str(image_path),
                objects,
                color_weight=config["color_weight"],
                shape_weight=config["shape_weight"],
            )
        elif matching_method == "hybrid":
            # Object는 (옵션에 따라) region-aware 또는 global hybrid 사용
            if use_region:
                # ✅ Object만 region crop을 사용 (Target은 global 유지)
                object_scores = matcher.match_region_basic(
                    str(image_path), region_map, objects, prompt_type="object"
                )
            else:
                object_scores = matcher.match_hybrid(
                    str(image_path),
                    objects,
                    action_context=config["action_context"],
                    use_decomposed=config["use_decomposed"],
                    decomposed_weight=config["decomposed_weight"],
                    color_weight=config["color_weight"],
                    shape_weight=config["shape_weight"],
                    use_target_prior=False,  # object에는 prior 불필요
                )

            # Target은 항상 global hybrid + affordance prior (현재 Final 구조 유지)
            target_scores = matcher.match_hybrid(
                str(image_path),
                objects,
                action_context="target",
                use_decomposed=config["use_decomposed"],
                decomposed_weight=config["decomposed_weight"],
                color_weight=config["color_weight"],
                shape_weight=config["shape_weight"],
                use_target_prior=config.get("use_target_prior", True),
            )
            clip_scores = object_scores
            target_clip_scores = target_scores
        else:
            clip_scores = matcher.match(str(image_path), objects)

        pred_object = resolve_object(gt_object, clip_scores)
        
        # target 선택 시 별도 점수 사용 (있는 경우)
        # basic + role_aware/region, context, hybrid 모두 target_clip_scores 사용 가능
        if target_clip_scores is not None:
            pred_target = resolve_with_exclusion(
                gt_target,
                target_clip_scores,
                exclude=pred_object
            )
        else:
            pred_target = resolve_with_exclusion(
                gt_target,
                clip_scores,
                exclude=pred_object
            )
        
        success = pred_object == gt_object and pred_target == gt_target
        
        result = {
            "pred_object": pred_object,
            "pred_target": pred_target,
            "success": success
        }
        results.append(result)
        
        detailed_result = {
            "scene_id": scene_id,
            "instruction": instruction,
            "gt_object": gt_object,
            "pred_object": pred_object,
            "gt_target": gt_target,
            "pred_target": pred_target,
            "success": success,
            "clip_scores": clip_scores
        }
        detailed_results.append(detailed_result)

        status = "✅" if success else "❌"
        print(f"{status} {scene_id}: {instruction[:50]}...")

    # 메트릭 계산 및 출력
    total = len(results)
    if total == 0:
        print("처리된 결과가 없습니다.")
        return {
            "config": config,
            "metrics": None,
            "detailed_results": detailed_results,
        }

    object_correct = sum(1 for dr in detailed_results if dr["pred_object"] == dr["gt_object"])
    target_correct = sum(1 for dr in detailed_results if dr["pred_target"] == dr["gt_target"])
    success_count = sum(1 for r in results if r["success"])

    object_selection_accuracy = object_correct / total
    target_grounding_accuracy = target_correct / total
    instruction_success_rate = success_count / total

    metrics = {
        "object_selection_accuracy": object_selection_accuracy,
        "target_grounding_accuracy": target_grounding_accuracy,
        "instruction_success_rate": instruction_success_rate,
        "total_samples": total,
        "object_correct": object_correct,
        "target_correct": target_correct,
        "both_correct": success_count,
    }

    print(f"\n{'='*60}")
    print("실험 결과 요약")
    print(f"{'='*60}")
    print(f"Object Selection Accuracy: {object_selection_accuracy:.2%} ({object_correct}/{total})")
    print(f"Target Grounding Accuracy: {target_grounding_accuracy:.2%} ({target_correct}/{total})")
    print(f"Instruction Success Rate: {instruction_success_rate:.2%} ({success_count}/{total})")
    print(f"{'='*60}\n")

    # 보고서 생성 (선택적)
    if generate_report:
        print("보고서 생성 중...")
        report_generator = ReportGenerator(REPORT_DIR)
        report_generator.generate_all_reports(results, detailed_results)
        report_number = report_generator.report_number
    else:
        report_number = None

    # 실험 포인트 추적 (선택적)
    if track_experiment:
        tracker = ExperimentTracker(REPORT_DIR)
        tracker.add_experiment(config, metrics, report_number or -1)

    return {
        "config": config,
        "metrics": metrics,
        "detailed_results": detailed_results,
    }


if __name__ == "__main__":
    # 기본 설정으로 전체 scene에 대해 단일 실험 실행
    run()
