# Vision–Language Grounding MVP for VLA-Robot Systems Experiment Report

**생성 시간**: 2026-01-25 00:32:55

---

## 📊 평가 메트릭 요약

| 메트릭 | 값 |
|--------|-----|
| Object Selection Accuracy | 26.67% (4/15) |
| Target Grounding Accuracy | 26.67% (4/15) |
| Instruction Success Rate | 6.67% (1/15) |
| 총 샘플 수 | 15 |

## 📋 상세 결과

| Scene ID | Instruction | GT Object | Pred Object | GT Target | Pred Target | Success |
|----------|-------------|-----------|-------------|-----------|-------------|---------|
| scene_001 | Place the red cube onto the bl... | red cube | red cube | blue cylinder | blue cylinder | ✅ |
| scene_002 | Place the orange sphere onto t... | orange sphere | yellow cube | yellow cube | orange sphere | ❌ |
| scene_003 | Place the pink cube onto the g... | pink cube | pink cube | green block | gray cylinder | ❌ |
| scene_004 | Place the blue cube onto the y... | blue cube | yellow cylinder | yellow cylinder | red sphere | ❌ |
| scene_005 | Place the white sphere onto th... | white sphere | orange cube | green cylinder | white sphere | ❌ |
| scene_006 | Place the blue sphere onto the... | blue sphere | red cylinder | yellow block | yellow block | ❌ |
| scene_007 | Place the green cube onto the ... | green cube | orange cylinder | orange cylinder | green cube | ❌ |
| scene_008 | Place the gray sphere onto the... | gray sphere | gray sphere | red block | blue cube | ❌ |
| scene_009 | Place the yellow sphere onto t... | yellow sphere | blue cylinder | blue cylinder | yellow sphere | ❌ |
| scene_010 | Place the purple cube onto the... | purple cube | white cylinder | orange block | orange block | ❌ |
| scene_011 | Place the pink cube onto the b... | pink cube | pink cube | blue block | green sphere | ❌ |
| scene_012 | Place the gray cube onto the y... | gray cube | orange sphere | yellow block | gray cube | ❌ |
| scene_013 | Place the white cube onto the ... | white cube | green cylinder | red block | red block | ❌ |
| scene_014 | Place the yellow cube onto the... | yellow cube | purple block | purple block | yellow cube | ❌ |
| scene_015 | Place the pink sphere onto the... | pink sphere | gray cylinder | orange block | pink sphere | ❌ |

---

## 🔍 오류 분석

총 14개의 실패 케이스가 있습니다.

### 실패 케이스 1: scene_002

- **Instruction**: Place the orange sphere onto the yellow cube.
- **GT Object**: orange sphere → **Pred Object**: yellow cube
- **GT Target**: yellow cube → **Pred Target**: orange sphere

### 실패 케이스 2: scene_003

- **Instruction**: Place the pink cube onto the green block.
- **GT Object**: pink cube → **Pred Object**: pink cube
- **GT Target**: green block → **Pred Target**: gray cylinder

### 실패 케이스 3: scene_004

- **Instruction**: Place the blue cube onto the yellow cylinder.
- **GT Object**: blue cube → **Pred Object**: yellow cylinder
- **GT Target**: yellow cylinder → **Pred Target**: red sphere

### 실패 케이스 4: scene_005

- **Instruction**: Place the white sphere onto the green cylinder.
- **GT Object**: white sphere → **Pred Object**: orange cube
- **GT Target**: green cylinder → **Pred Target**: white sphere

### 실패 케이스 5: scene_006

- **Instruction**: Place the blue sphere onto the yellow block.
- **GT Object**: blue sphere → **Pred Object**: red cylinder
- **GT Target**: yellow block → **Pred Target**: yellow block

### 실패 케이스 6: scene_007

- **Instruction**: Place the green cube onto the orange cylinder.
- **GT Object**: green cube → **Pred Object**: orange cylinder
- **GT Target**: orange cylinder → **Pred Target**: green cube

### 실패 케이스 7: scene_008

- **Instruction**: Place the gray sphere onto the red block.
- **GT Object**: gray sphere → **Pred Object**: gray sphere
- **GT Target**: red block → **Pred Target**: blue cube

### 실패 케이스 8: scene_009

- **Instruction**: Place the yellow sphere onto the blue cylinder.
- **GT Object**: yellow sphere → **Pred Object**: blue cylinder
- **GT Target**: blue cylinder → **Pred Target**: yellow sphere

### 실패 케이스 9: scene_010

- **Instruction**: Place the purple cube onto the orange block.
- **GT Object**: purple cube → **Pred Object**: white cylinder
- **GT Target**: orange block → **Pred Target**: orange block

### 실패 케이스 10: scene_011

- **Instruction**: Place the pink cube onto the blue block.
- **GT Object**: pink cube → **Pred Object**: pink cube
- **GT Target**: blue block → **Pred Target**: green sphere

