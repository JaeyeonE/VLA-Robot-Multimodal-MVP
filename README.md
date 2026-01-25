# 🤖 VLA Grounding MVP: CLIP based Spatial Reasoning (Experiments 6-10)
**Vision–Language–Action 로봇 시스템을 위한 Grounding 실험 (Zero-shot, CLIP 기반)**

---

## 🔍 Project Overview

본 프로젝트는 로봇 조작 명령  
**"Place the {Object} onto the {Target}"**  
과 같은 **관계 기반 자연어 명령**을 대상으로

> **Pretrained CLIP 모델이 별도 학습 없이  
Object–Target 역할 분리 및 시각적 관계(Relational Grounding)를  
어디까지 해석할 수 있는가?**

를 실험적으로 분석한 **Vision–Language Grounding MVP**이다.

본 실험은 VLA 파이프라인 중  
👉 **Vision–Language Grounding 단계에만 집중**하며,  
👉 Prompt Engineering + Heuristic Score Fusion을 통해  
👉 CLIP의 구조적 한계를 어디까지 보완할 수 있는지 검증한다.

---

## 🎯 Key Objectives

- **Semantic Grounding**  
  - CLIP의 global image–text embedding을 활용한 object 인식 정확도 평가
- **Role Disambiguation**  
  - instruction 내 *Object* vs *Target* 역할 혼동 문제 분석
- **Affordance Integration**  
  - "위에 올릴 수 있음"이라는 물리적 affordance를 prior로 반영했을 때의 효과 검증
- **Region-level vs Global Embedding**  
  - Bounding box 기반 region crop과 global embedding의 성능 차이 분석
- **Upper Bound Analysis**  
  - 학습 없는 zero-shot + heuristic 기반 접근의 성능 상한 규명

---

## 🧩 Task Definition

### Instruction Format

```
Place the {object} onto the {target}.
```


### Examples
- Place the yellow cube onto the purple block.
- Place the pink sphere onto the orange block.

### Evaluation Targets
- **Object Grounding**: 집어 올릴 대상(object) 정확도
- **Target Grounding**: 놓일 대상(target) 정확도
- **Instruction Success**: object + target 모두 정확히 예측

---

## 🗂 Dataset

### Dataset Overview

데이터셋은 총 **15개의 synthetic scene**으로 구성되어 있으며, 각 scene은 평균 **3개의 객체**를 포함합니다. 모든 scene은 동일한 수의 객체를 포함하여 공정한 비교가 가능합니다.

![Dataset Grid](experiments/report/dataset_grid.jpg)

위 이미지는 데이터셋의 모든 scene을 한눈에 보여줍니다. 각 scene은 다양한 색상과 형태의 객체 조합으로 구성되어 있어 CLIP 모델의 일반화 능력을 평가하기에 적합합니다.

### Dataset Structure

각 scene 구성:
- `image.png` - Scene 이미지
- `annotation.json`
  - `objects`: scene 내 모든 객체 리스트
  - `action.object`: 집어 올릴 대상
  - `action.target`: 놓일 대상

> 모든 실험은 fine-tuning 없이 **zero-shot**으로 수행됨

### Dataset Statistics

#### Color and Shape Distribution

![Dataset Color Distribution](experiments/report/dataset_color_distribution.png)

![Dataset Shape Distribution](experiments/report/dataset_shape_distribution.png)

데이터셋의 색상과 형태 분포를 보여줍니다. 다양한 색상과 형태 조합으로 구성되어 있어 CLIP 모델의 일반화 능력을 평가하기에 적합합니다.

#### Object vs Target Distribution

![Object vs Target Comparison](experiments/report/dataset_object_target_comparison.png)

Object와 Target의 색상/형태 분포를 비교합니다. Target은 block/cube 계열이 더 많아 affordance prior의 효과를 검증하기에 적합한 데이터셋 구성을 보여줍니다.

#### Objects per Scene

![Objects per Scene Distribution](experiments/report/dataset_objects_per_scene.png)

Scene별 객체 수 분포입니다. 모든 scene이 동일한 수의 객체를 포함하여 공정한 비교가 가능합니다.

### Dataset Analysis: Why This Dataset is Suitable

#### Affordance Distribution Analysis

![Dataset Affordance Analysis](experiments/report/dataset_affordance_analysis.png)

Target 객체의 affordance 분포를 분석합니다. 실험에서 사용하는 affordance prior (block > cube > cylinder > sphere)와 데이터셋의 Target 분포가 일치하여, affordance prior의 효과를 명확하게 검증할 수 있습니다.

**핵심 인사이트:**
- Target 객체 중 block/cube 계열이 많아 affordance prior가 효과적으로 작동
- 다양한 affordance 레벨의 Target이 포함되어 prior의 효과를 정량적으로 평가 가능

#### Scene Difficulty Analysis

![Dataset Scene Difficulty](experiments/report/dataset_scene_difficulty.png)

실험 결과를 기반으로 scene별 난이도를 분석합니다. 실험 6 (baseline)과 실험 9 (affordance prior 적용)의 결과를 비교하여, 어떤 scene에서 affordance prior가 가장 효과적인지 확인할 수 있습니다.

**핵심 인사이트:**
- Affordance prior가 적용된 실험 9에서 많은 scene이 개선됨
- 데이터셋이 실험 설계(affordance prior 검증)에 적합함을 실증적으로 확인

> **데이터셋 분석 스크립트**: 
> - `python scripts/analyze_dataset.py` - 기본 통계 및 시각화
> - `python scripts/analyze_dataset_advanced.py` - 고급 분석 (affordance, 난이도)
> - `python scripts/create_dataset_grid.py` - 데이터셋 grid 이미지 생성

---

## 🛠 Model & Baseline

### Model
- **CLIP (ViT-B/32)**

### Baseline Logic
1. Scene 이미지 ↔ 객체 후보 텍스트 간 CLIP similarity 계산
2. similarity score 최대값 기준 object / target 선택
3. annotation과 비교하여 성공 여부 판단

---

## 🔄 Experimental Approach: Step-wise Evolution (Experiments 6-10)

CLIP의 **Global Embedding 기반 공간 정보 손실(Spatial Information Loss)**을  
heuristic으로 보완하기 위해 다음 전략들을 단계적으로 적용함

---

### Phase 1. Global vs Region Baseline

#### Experiment #6: Global Baseline
- Global image embedding만 사용
- Role-aware prompt 미사용
- Decomposed matching 미사용
- Target prior 미사용

**Purpose**  
- 가장 단순한 baseline 성능 측정
- Global embedding의 기본 한계 확인

---

#### Experiment #7: Region Baseline
- Bounding box 기반 region crop 사용
- Global embedding 대신 객체 영역만 crop하여 CLIP 계산
- Role-aware prompt 미사용
- Decomposed matching 미사용
- Target prior 미사용

**Purpose**  
- Region-level CLIP이 global embedding보다 우수한지 검증
- Object 인식 정확도 개선 가능성 확인

---

### Phase 2. Feature Decomposition & Role-aware Prompting

#### Experiment #8: Hybrid + Decomposed + Role-aware
- Hybrid matching method 사용
- Color–Shape 분해 매칭 적용
- Role-aware prompt 사용
- Target prior 미사용
- Global embedding 사용 (region 미사용)

**Purpose**  
- Color와 Shape를 분리하여 CLIP score 계산 후 가중 결합
- 역할(role) 차이를 명시적으로 분리
- CLIP의 특정 속성(color or shape) 편향 완화

---

### Phase 3. Affordance Prior Integration

#### Experiment #9: Hybrid + Decomposed + Role-aware + Target Prior
- Experiment #8 설정 + Target affordance prior 추가
- 형태 기반 적치 가능성에 따라 target score 가중치 부여

Priority:
``` 
block > cube > cylinder > sphere
```

**Purpose**  
- 물리적 affordance를 확률적 prior로 반영
- Target Grounding 성능 개선 검증

---

#### Experiment #10: Full Configuration (Region + All Features)
- Experiment #9 설정 + Region crop 추가
- 모든 최적화 기법 통합

**Purpose**  
- Region-level CLIP과 affordance prior의 시너지 효과 확인
- 최종 성능 상한 규명

---

## 📊 Performance Benchmark

### Experimental Setup
- 동일한 **15개 scene**
- Zero-shot CLIP (ViT-B/32)
- Exclusion-based matching 공통 적용

### Quantitative Results

![Experiment Performance Comparison](experiments/report/experiments_6_10_comparison.png)


| Experiment | Configuration | Object Acc. | Target Acc. | Instruction Success |
|-----------|---------------|-------------|-------------|---------------------|
| #6 Global Baseline | Global + Exclusion only | 26.7% | 26.7% | **6.7%** |
| #7 Region Baseline | Region crop + Exclusion only | 46.7% | 20.0% | **13.3%** |
| #8 Hybrid + Fusion | Hybrid + Role-aware / Color–Shape Fusion | 46.7% | 20.0% | **13.3%** |
| #9 Final (Global) | Hybrid + Affordance Prior (+ Prompt / Fusion) | 46.7% | **66.7%** | **40.0%** |
| #10 Final (Region) | Hybrid + Affordance Prior + Region | 46.7% | **80.0%** | **40.0%** |


---

### Experiment Progress Trend

![Experiment Progress Trend](experiments/report/experiments_6_10_progress_trend.png)

실험 6→7→8→9→10으로 진행되면서 각 메트릭의 개선 추이를 보여줍니다. Affordance Prior 추가(실험 9)에서 Target Grounding과 Instruction Success가 급격히 상승하는 것을 확인할 수 있습니다.

---

### Key Observation

- **Global → Region Baseline (#6 → #7)**  
  - Region crop을 사용하면 Object Acc.는 상승 (26.7% → 46.7%)하지만,  
    Target Acc.는 오히려 하락 (26.7% → 20.0%)
  - Region crop은 Object 인식에는 도움이 되지만, Target Grounding에는 부정적 영향

- **Feature Decomposition (#8)**  
  - Hybrid matching + Role-aware prompt + Color–Shape fusion은  
    Object 인식 안정성에는 기여하지만 (46.7% 유지),  
    Target Grounding을 근본적으로 해결하지는 못함 (20.0% 유지)

- **Affordance Prior 추가 (#9) - 핵심 발견**  
  - Target Grounding이 **≈ 3.3×** (20.0 → 66.7%), Instruction Success가 **≈ 3×** (13.3 → 40.0%)로 상승  
  - 즉, 물리적 affordance와 역할 설계가 없이는 Target grounding 개선이 거의 일어나지 않음
  - **이 실험이 핵심 메시지를 전달**: Affordance prior가 Target Grounding의 핵심 해결책

- **Region + Affordance Prior (#10) - 최종 성능**  
  - Target Grounding이 **80.0%**까지 상승 (66.7% → 80.0%)
  - Region crop과 affordance prior의 결합이 Target 인식에 가장 효과적
  - 하지만 Instruction Success는 40.0%로 유지 (Object Acc.가 46.7%로 제한되어 있음)
  - Target은 개선되었지만, 최종 목표인 Instruction Success는 실험 9와 동일 → Object Selection이 병목

---

### Scene-wise Performance Analysis

![Scene-wise Success Rate Heatmap](experiments/report/experiments_6_10_scene_heatmap.png)

각 scene별로 실험 6-10의 성공률을 비교한 heatmap입니다. 특정 scene에서 실험이 어려운지, 그리고 실험별로 어떤 scene에서 성능 차이가 나는지 한눈에 파악할 수 있습니다.

---

### Object vs Target Accuracy Relationship

![Object vs Target Accuracy Scatter](experiments/report/experiments_6_10_scatter.png)

Object Selection Accuracy와 Target Grounding Accuracy의 관계를 보여주는 scatter plot입니다. 마커 크기는 Instruction Success Rate를 나타냅니다. 실험 9와 10이 Target Grounding에서 큰 개선을 보이지만, Object Selection이 병목이 되어 최종 성공률이 제한되는 것을 시각적으로 확인할 수 있습니다.

---

## 🔍 Failure Analysis: Why It Still Fails

위의 시각화를 통해 확인할 수 있듯이, 실험 10에서도 Target Grounding은 80%까지 개선되었지만, 최종 Instruction Success는 40%에서 정체되어 있습니다. 이는 Object Selection Accuracy가 46.7%에서 개선되지 않았기 때문입니다.

### 1. Spatial Relation Blindness
- CLIP은 **객체 존재 여부**에는 민감하지만  
  "A 위에 B"와 같은 **관계적·공간적 구조**는 명시적으로 인코딩하지 못함

### 2. Attribute Confusion
- 유사한 색상 객체 다수 존재 시  
  shape 정보보다 color feature에 과도하게 의존하는 경향

### 3. Object Selection Bottleneck
- Target Grounding은 80.0%까지 개선되었지만,  
  Object Selection Accuracy는 46.7%에서 정체
- Object 인식 실패가 전체 Instruction Success를 제한하는 주요 원인

### 4. Heuristic Overfitting
- Affordance prior가 block 계열에 편향될 경우  
  예외적 장면(cylinder 위 적치 등)에서 오판 발생

---

## ⚠️ Limitations

- **Global Embedding 한계**
  - Object–Target 관계
  - Action 구조
  - Role 분리
  를 명시적으로 표현 불가
- **Heuristic 기반 접근의 성능 상한**
  - Multi-object / Multi-step manipulation으로 확장 시 한계 명확
- **Object Selection 정체**
  - Region crop과 다양한 최적화 기법에도 불구하고  
    Object Selection Accuracy가 46.7%에서 개선되지 않음
  - 이는 CLIP의 근본적인 한계를 시사함

---

## 🧠 Key Takeaways

- CLIP 기반 zero-shot grounding은  
  👉 *Object 인식*은 제한적으로 가능 (46.7%)  
  👉 *Target grounding*은 강한 구조적 제약이 존재하지만,  
     Region crop + Affordance prior 조합으로 80.0%까지 개선 가능
- Prompt + heuristic은 **성능을 올릴 수는 있지만 문제를 해결하지는 못함**
- **Region-level CLIP과 Affordance Prior의 결합**이 Target Grounding에 가장 효과적
- VLA 시스템에서 **관계 기반 추론은 구조적 모델링이 필수**임을 실증적으로 확인

---

## 🚀 Future Work

- [ ] **Object Selection 개선**: Region crop 외 추가 기법으로 Object 인식 정확도 향상
- [ ] **Region-level Grounding**: Bounding box / mask 기반 CLIP alignment 고도화
- [ ] **Advanced VLMs**: BLIP, LLaVA 기반 instruction reasoning
- [ ] **Scene Graph Modeling**: Object–Relation–Target 구조 명시화
- [ ] **Planner Integration**: Action token / symbolic planner 결합

---

## 📌 Project Scope

본 프로젝트는  
**End-to-End VLA 시스템 구현이 아닌**
Vision–Language Grounding 단계의 **실험적 분석과 한계 규명**을 목표로 함.
