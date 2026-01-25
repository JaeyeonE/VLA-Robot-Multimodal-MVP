# Vision–Language Grounding MVP for VLA-Robot Systems Experiment Report

**생성 시간**: 2026-01-25 00:33:04

---

## 📊 평가 메트릭 요약

| 메트릭 | 값 |
|--------|-----|
| Object Selection Accuracy | 46.67% (7/15) |
| Target Grounding Accuracy | 20.00% (3/15) |
| Instruction Success Rate | 13.33% (2/15) |
| 총 샘플 수 | 15 |

## 📋 상세 결과

| Scene ID | Instruction | GT Object | Pred Object | GT Target | Pred Target | Success |
|----------|-------------|-----------|-------------|-----------|-------------|---------|
| scene_001 | Place the red cube onto the bl... | red cube | red cube | blue cylinder | green sphere | ❌ |
| scene_002 | Place the orange sphere onto t... | orange sphere | yellow cube | yellow cube | orange sphere | ❌ |
| scene_003 | Place the pink cube onto the g... | pink cube | pink cube | green block | green block | ✅ |
| scene_004 | Place the blue cube onto the y... | blue cube | red sphere | yellow cylinder | blue cube | ❌ |
| scene_005 | Place the white sphere onto th... | white sphere | orange cube | green cylinder | green cylinder | ❌ |
| scene_006 | Place the blue sphere onto the... | blue sphere | blue sphere | yellow block | black cube | ❌ |
| scene_007 | Place the green cube onto the ... | green cube | green cube | orange cylinder | purple sphere | ❌ |
| scene_008 | Place the gray sphere onto the... | gray sphere | blue cube | red block | gray sphere | ❌ |
| scene_009 | Place the yellow sphere onto t... | yellow sphere | yellow sphere | blue cylinder | blue cylinder | ✅ |
| scene_010 | Place the purple cube onto the... | purple cube | purple cube | orange block | red sphere | ❌ |
| scene_011 | Place the pink cube onto the b... | pink cube | green sphere | blue block | pink cube | ❌ |
| scene_012 | Place the gray cube onto the y... | gray cube | orange sphere | yellow block | gray cube | ❌ |
| scene_013 | Place the white cube onto the ... | white cube | green cylinder | red block | white cube | ❌ |
| scene_014 | Place the yellow cube onto the... | yellow cube | blue sphere | purple block | yellow cube | ❌ |
| scene_015 | Place the pink sphere onto the... | pink sphere | pink sphere | orange block | gray cylinder | ❌ |

---

## 🔍 오류 분석

총 13개의 실패 케이스가 있습니다.

### 실패 케이스 1: scene_001

- **Instruction**: Place the red cube onto the blue cylinder.
- **GT Object**: red cube → **Pred Object**: red cube
- **GT Target**: blue cylinder → **Pred Target**: green sphere

### 실패 케이스 2: scene_002

- **Instruction**: Place the orange sphere onto the yellow cube.
- **GT Object**: orange sphere → **Pred Object**: yellow cube
- **GT Target**: yellow cube → **Pred Target**: orange sphere

### 실패 케이스 3: scene_004

- **Instruction**: Place the blue cube onto the yellow cylinder.
- **GT Object**: blue cube → **Pred Object**: red sphere
- **GT Target**: yellow cylinder → **Pred Target**: blue cube

### 실패 케이스 4: scene_005

- **Instruction**: Place the white sphere onto the green cylinder.
- **GT Object**: white sphere → **Pred Object**: orange cube
- **GT Target**: green cylinder → **Pred Target**: green cylinder

### 실패 케이스 5: scene_006

- **Instruction**: Place the blue sphere onto the yellow block.
- **GT Object**: blue sphere → **Pred Object**: blue sphere
- **GT Target**: yellow block → **Pred Target**: black cube

### 실패 케이스 6: scene_007

- **Instruction**: Place the green cube onto the orange cylinder.
- **GT Object**: green cube → **Pred Object**: green cube
- **GT Target**: orange cylinder → **Pred Target**: purple sphere

### 실패 케이스 7: scene_008

- **Instruction**: Place the gray sphere onto the red block.
- **GT Object**: gray sphere → **Pred Object**: blue cube
- **GT Target**: red block → **Pred Target**: gray sphere

### 실패 케이스 8: scene_010

- **Instruction**: Place the purple cube onto the orange block.
- **GT Object**: purple cube → **Pred Object**: purple cube
- **GT Target**: orange block → **Pred Target**: red sphere

### 실패 케이스 9: scene_011

- **Instruction**: Place the pink cube onto the blue block.
- **GT Object**: pink cube → **Pred Object**: green sphere
- **GT Target**: blue block → **Pred Target**: pink cube

### 실패 케이스 10: scene_012

- **Instruction**: Place the gray cube onto the yellow block.
- **GT Object**: gray cube → **Pred Object**: orange sphere
- **GT Target**: yellow block → **Pred Target**: gray cube

