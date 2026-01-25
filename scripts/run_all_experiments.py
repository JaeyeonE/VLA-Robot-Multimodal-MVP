"""
Baseline / Ablation / Final 설정을 일괄 실행하는 스크립트.

실행 예:

    python scripts/run_all_experiments.py

각 설정은 `experiments/run_experiment.py`의 `run()`을 호출하며,
별도의 report 폴더와 experiment summary에 기록된다.
"""

from copy import deepcopy
from pathlib import Path
import sys

# 프로젝트 루트를 sys.path에 추가하여 `experiments` 모듈을 import 가능하게 함
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from experiments.run_experiment import DEFAULT_EXPERIMENT_CONFIG, run


BASE_CONFIG = deepcopy(DEFAULT_EXPERIMENT_CONFIG)


EXPERIMENT_CONFIGS = {
    # Report #1: 가장 단순한 baseline (global CLIP + exclusion only)
    "baseline": {
        "matching_method": "basic",
        "use_role_aware_prompt": False,
        "use_decomposed": False,
        "use_target_prior": False,
        "use_region": False,
    },
    # Baseline + region-only: bbox crop만 사용 (role-aware / prior / fusion 없음)
    "baseline_region": {
        "matching_method": "basic",
        "use_role_aware_prompt": False,
        "use_decomposed": False,
        "use_target_prior": False,
        "use_region": True,
    },
    # Report #2: prompt 중심 개선 (role-aware / instruction-aware), prior는 사용 X
    "intermediate": {
        "matching_method": "hybrid",
        "use_role_aware_prompt": True,
        "use_decomposed": True,
        "use_target_prior": False,
        # color / shape / decomposed_weight는 기본값 사용
        "use_region": False,
    },
    # Report #4: 최종 설정 (paper-style Final)
    "final": {
        # DEFAULT_EXPERIMENT_CONFIG 그대로 사용 (hybrid + prior + fusion)
        # (use_region은 DEFAULT_EXPERIMENT_CONFIG 값을 따름)
    },
}


def merge_config(overrides: dict | None) -> dict:
    cfg = deepcopy(BASE_CONFIG)
    if overrides:
        cfg.update(overrides)
    return cfg


def main():
    print("[INFO] Running Baseline / Intermediate / Final experiments\n")
    project_root = Path(__file__).resolve().parent.parent
    print(f"[INFO] Project root: {project_root}")

    for name, overrides in EXPERIMENT_CONFIGS.items():
        print(f"\n===== Running experiment: {name} =====")
        cfg = merge_config(overrides)
        result = run(config=cfg)
        print(f"[DONE] {name} metrics: {result['metrics']}")


if __name__ == "__main__":
    main()

