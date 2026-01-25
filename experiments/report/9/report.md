# Vision–Language Grounding MVP for VLA-Robot Systems Experiment Report

**생성 시간**: 2026-01-25 00:34:02

---

## 📊 평가 메트릭 요약

| 메트릭 | 값 |
|--------|-----|
| Object Selection Accuracy | 46.67% (7/15) |
| Target Grounding Accuracy | 66.67% (10/15) |
| Instruction Success Rate | 40.00% (6/15) |
| 총 샘플 수 | 15 |

## 📋 상세 결과

| Scene ID | Instruction | GT Object | Pred Object | GT Target | Pred Target | Success |
|----------|-------------|-----------|-------------|-----------|-------------|---------|
| scene_001 | Place the red cube onto the bl... | red cube | red cube | blue cylinder | blue cylinder | ✅ |
| scene_002 | Place the orange sphere onto t... | orange sphere | yellow cube | yellow cube | blue block | ❌ |
| scene_003 | Place the pink cube onto the g... | pink cube | pink cube | green block | green block | ✅ |
| scene_004 | Place the blue cube onto the y... | blue cube | yellow cylinder | yellow cylinder | purple block | ❌ |
| scene_005 | Place the white sphere onto th... | white sphere | orange cube | green cylinder | green cylinder | ❌ |
| scene_006 | Place the blue sphere onto the... | blue sphere | red cylinder | yellow block | yellow block | ❌ |
| scene_007 | Place the green cube onto the ... | green cube | orange cylinder | orange cylinder | green cube | ❌ |
| scene_008 | Place the gray sphere onto the... | gray sphere | gray sphere | red block | red block | ✅ |
| scene_009 | Place the yellow sphere onto t... | yellow sphere | yellow sphere | blue cylinder | green block | ❌ |
| scene_010 | Place the purple cube onto the... | purple cube | white cylinder | orange block | orange block | ❌ |
| scene_011 | Place the pink cube onto the b... | pink cube | pink cube | blue block | blue block | ✅ |
| scene_012 | Place the gray cube onto the y... | gray cube | orange sphere | yellow block | yellow block | ❌ |
| scene_013 | Place the white cube onto the ... | white cube | red block | red block | white cube | ❌ |
| scene_014 | Place the yellow cube onto the... | yellow cube | yellow cube | purple block | purple block | ✅ |
| scene_015 | Place the pink sphere onto the... | pink sphere | pink sphere | orange block | orange block | ✅ |

---

## 🔍 오류 분석

총 9개의 실패 케이스가 있습니다.

### 실패 케이스 1: scene_002

- **Instruction**: Place the orange sphere onto the yellow cube.
- **GT Object**: orange sphere → **Pred Object**: yellow cube
- **GT Target**: yellow cube → **Pred Target**: blue block

### 실패 케이스 2: scene_004

- **Instruction**: Place the blue cube onto the yellow cylinder.
- **GT Object**: blue cube → **Pred Object**: yellow cylinder
- **GT Target**: yellow cylinder → **Pred Target**: purple block

### 실패 케이스 3: scene_005

- **Instruction**: Place the white sphere onto the green cylinder.
- **GT Object**: white sphere → **Pred Object**: orange cube
- **GT Target**: green cylinder → **Pred Target**: green cylinder

### 실패 케이스 4: scene_006

- **Instruction**: Place the blue sphere onto the yellow block.
- **GT Object**: blue sphere → **Pred Object**: red cylinder
- **GT Target**: yellow block → **Pred Target**: yellow block

### 실패 케이스 5: scene_007

- **Instruction**: Place the green cube onto the orange cylinder.
- **GT Object**: green cube → **Pred Object**: orange cylinder
- **GT Target**: orange cylinder → **Pred Target**: green cube

### 실패 케이스 6: scene_009

- **Instruction**: Place the yellow sphere onto the blue cylinder.
- **GT Object**: yellow sphere → **Pred Object**: yellow sphere
- **GT Target**: blue cylinder → **Pred Target**: green block

### 실패 케이스 7: scene_010

- **Instruction**: Place the purple cube onto the orange block.
- **GT Object**: purple cube → **Pred Object**: white cylinder
- **GT Target**: orange block → **Pred Target**: orange block

### 실패 케이스 8: scene_012

- **Instruction**: Place the gray cube onto the yellow block.
- **GT Object**: gray cube → **Pred Object**: orange sphere
- **GT Target**: yellow block → **Pred Target**: yellow block

### 실패 케이스 9: scene_013

- **Instruction**: Place the white cube onto the red block.
- **GT Object**: white cube → **Pred Object**: red block
- **GT Target**: red block → **Pred Target**: white cube

