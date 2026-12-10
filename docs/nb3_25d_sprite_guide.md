# Nano Banana 3 — 2.5D 캐릭터 스프라이트 제작 & 통합 가이드

**대상 프로젝트:** PROJECT: THE WRONG MAN (`Style #2: Hand-Painted 3D Graphic Novel Noir`)  
**목적:** 별도 세션에서 `gemini-nano-banana-3`로 배경 화풍과 100% 일치하는 **투명 RGBA 2.5D 탐정 캐릭터 스프라이트(걷기·대기·착석·다방향)**를 생성하고, 현재 Three.js 샌드박스(`web/src/detectiveCharacter.ts`)에 드롭인 교체하는 완전 자립 가이드.

---

## 1. 왜 이 방식이 현재 엔진과 바로 맞물리는가?

현재 Three.js 엔진([roomBackdrop.ts](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/web/src/roomBackdrop.ts), [detectiveCharacter.ts](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/web/src/detectiveCharacter.ts))은 다음 3가지가 이미 준비되어 있습니다:
1. **T09 NavMesh & 3D 원근**: 캐릭터가 월드 3D 좌표 `(x, y, z)`에 배치되므로, 스프라이트 평면(`THREE.Mesh` / Y-축 빌보드, 높이 `1.72 m`)을 바닥 `y = 0`에 세우기만 해도 원근 스케일링이 자동 적용됩니다.
2. **T10 픽셀 단위 깊이 가림 (`gl_FragDepth`)**: 스프라이트 머티리얼에 `alphaTest: 0.5, depthWrite: true, depthTest: true`만 설정하면 책상·의자 팔걸이 뒤에서 2D 스프라이트도 픽셀 단위로 정확히 가려집니다.
3. **T16 실시간 노멀 재조명 (보너스)**: 생성된 스프라이트에 PVP Surface Normals를 한 번 추출해 `normalMap`으로 얹으면, 책상 녹색 램프와 3D 손전등이 2.5D 스프라이트 캐릭터의 옷 주름·얼굴에도 실시간 반응합니다.

---

## 2. 화풍 고정 규칙 & API 호출 계약

### 2.1 필수 API 설정 (`google-genai >= 3.8.0`)
- **모델**: `gemini-nano-banana-3` (`http_options={"api_version": "v1beta"}`)
- **투명 배경**: `response_format={"type": "image", "mime_type": "image/png", "image_size": "1K", "background": "transparent"}`
- **배경 화풍 참조**: 반드시 마스터 씬 [source_image.png](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/data/scenes/detective_office/source_image.png)을 `input` 이미지로 함께 전달(또는 1단계에서 확정한 **캐릭터 마스터 시트**를 매 호출마다 참조 입력으로 고정)하여 붓 터치·색감·조명 톤을 유지합니다.
- **비용 절약 전략 (좌우 반전 활용)**:
  - 8방향 전부 생성하지 않고 **5방향만 생성** (`S` 정면, `SE` 정면우측, `E` 우측, `NE` 후면우측, `N` 후면).
  - `SW`, `W`, `NW`는 Three.js UV X축 반전(`repeat.x = -1`)으로 처리 → **API 비용 37.5% 절감**.
  - 모든 호출은 `pipeline/nb3_client.py`의 `call_nano_banana()`를 경유해 SHA-256 캐싱 + 예산 로깅 적용.

### 2.2 예상 API 예산 (`1K`, `thinking_level="minimal"~"medium"`)
| 단계 | 내용 | 호출 수 | 예상 비용 (USD) |
|---|---|---:|---:|
| Step 1 | 캐릭터 마스터 5방향 턴어라운드 시트 (Identity Lock) | 1~2회 | \$0.08–\$0.16 |
| Step 2 | Idle 5방향 (단일 포즈 고화질 추출) | 1~5회 | \$0.06–\$0.25 |
| Step 3 | Walk 4프레임 스트립 × 주요 3~5방향 (`S, SE, E, NE, N`) | 3~5회 | \$0.20–\$0.40 |
| Step 4 | Sit 착석 포즈 2종 (소파용 정면사선, 회전의자용 책상사선) | 2회 | \$0.10–\$0.16 |
| Step 5 (선택) | 스프라이트 시트 Surface Normal 추출 (T16 실시간 재조명용) | 2회 | \$0.10 |
| **합계** | **실용 풀세트 (약 1,200~1,600원 수준)** | **9~16회** | **\$0.55–\$1.07** |

> [!TIP]
> 별도 세션에서 진행할 때 메인 프로젝트의 `MAX_BUDGET_USD = 6.50` 한도와 섞이지 않도록, 스프라이트 제작 전용 출력 폴더 `data/characters/detective_25d/`와 별도 예산 상한(예: `\$1.50`)을 설정하는 것을 권장합니다.

---

## 3. 단계별 프롬프트 템플릿 (그대로 복사해 사용)

### 공통 스타일 접두사 (`STYLE_LOCK`)
```text
Hand-painted 3D graphic novel noir style inspired by Arcane and Dishonored, matching the brushwork, muted warm-ochre/slate palette, painterly planes, and soft chiaroscuro lighting of the reference detective office image. NO thick black comic outlines, NO anime/chibi proportions, NO photorealistic CGI noise. Realistic adult proportions (1.72m tall), wearing a weathered dark charcoal fedora, rumpled khaki-brown trench coat with collar upturned, dark tie, charcoal trousers, and worn leather oxfords. Slight high-angle 3/4 camera pitch (~10 degrees downward) matching the room perspective.
```

### Step 1: 캐릭터 마스터 5방향 턴어라운드 시트 (`1K`, `16:9`, `background="transparent"`)
- **입력 이미지**: `[source_image.png]`
```text
[STYLE_LOCK]
Create a clean 5-view full-body character turnaround sprite sheet on a completely transparent background for the 1970s noir detective who belongs in the reference office.
Arrange exactly 5 evenly spaced full-body standing figures in a single horizontal row on the same horizontal floor baseline, identical height (head-to-toe occupying ~80% of canvas height, zero cropping of hat or shoes), neutral soft studio-noir lighting:
1. Front view facing camera (0 deg)
2. Front-right 3/4 view (45 deg)
3. Right side profile (90 deg)
4. Back-right 3/4 view (135 deg)
5. Back view facing away (180 deg)
Strict anatomical, coat fold, fedora, and color consistency across all 5 views. No text, no labels, no cast floor shadow, no grid lines.
```

### Step 2: 4프레임 걷기 사이클 스트립 (`1K`, `16:9`, `background="transparent"`)
- **입력 이미지**: `[turnaround_master.png]` (Step 1 승인본 고정!)
- 방향 `{DIR_DESC}`를 `front-right 3/4 view (45 deg)`, `right side profile (90 deg)`, `back-right 3/4 view (135 deg)`, `front view`, `back view`로 바꿔 호출:
```text
[STYLE_LOCK]
Using the exact same detective character, outfit, proportions, and colors from the reference turnaround sheet, generate a 4-frame seamless walk cycle sprite strip facing {DIR_DESC} on a completely transparent background.
Arrange 4 evenly spaced full-body frames in one horizontal row along a single identical ground baseline (same character height in every frame):
Frame 1: Contact (right foot forward, left arm forward)
Frame 2: Passing (right leg planted, left leg passing, slight coat sway)
Frame 3: Contact opposite (left foot forward, right arm forward)
Frame 4: Passing opposite (left leg planted, right leg passing, slight coat sway)
No text, no floor shadows, no borders, crisp alpha silhouette.
```

### Step 3: 착석 포즈 2종 (`1K`, `1:1`, `background="transparent"`)
- **입력 이미지**: `[turnaround_master.png]`
- **소파 착석용 (`sit_sofa_se.png`)**:
```text
[STYLE_LOCK]
Using the exact same detective from the reference sheet, render a single full-body seated pose facing front-right 3/4 (45 degrees), sitting relaxed on an invisible seat cushion at 0.44m height, knees bent ~90 degrees with shoes resting flat on the invisible floor, hands resting near lap/coat pockets, trench coat hem draped naturally over thighs. Completely transparent background, no chair or sofa drawn, no cast shadow, full body uncropped.
```
- **회전 의자 착석용 (`sit_chair_sw.png`)**:
```text
[STYLE_LOCK]
Using the exact same detective from the reference sheet, render a single full-body seated pose facing front-left/back-left 3/4 toward a desk, sitting upright on an invisible office chair at 0.51m height, knees bent ~90 degrees, arms slightly forward as if inspecting papers on a desk, trench coat draped cleanly. Completely transparent background, no chair drawn, no cast shadow, full body uncropped.
```

---

## 4. 후처리 파이프라인 규격 (Python)

별도 세션에서 생성된 PNG 시트는 아래 자동 후처리 스크립트(`pipeline/sprite_postprocess.py`)로 정규화합니다:
1. **알파 클린업**: `alpha < 20` 노이즈 픽셀 제거, 1px 디프린징(경계 배경색 번짐 제거).
2. **프레임 슬라이싱**: 수평 알파 투영 히스토그램(connected components)으로 4~5개 프레임을 자동 분리.
3. **바닥 피벗 & 스케일 정규화 (가장 중요!)**:
   - 모든 프레임을 동일 캔버스(예: `384×512` 또는 `512×512`)에 배치.
   - **발바닥 최하단 픽셀(`y_bottom`)을 캔버스 하단에서 정확히 `16px` 위(`pivot_y = 0.96875`)로 정렬** → 프레임이 바뀌어도 발이 위아래로 튀지 않음!
   - 머리 꼭대기~발바닥 높이를 모든 방향·프레임에서 동일 픽셀 높이(예: `460px` = 월드 `1.72 m`)로 통일.
4. **아틀라스 메타데이터 출력 (`web/public/characters/detective_25d/atlas.json`)**:
```json
{
  "character_id": "detective_25d",
  "world_height_m": 1.72,
  "frame_size": [384, 512],
  "pivot_uv": [0.5, 0.96875],
  "directions": ["S", "SE", "E", "NE", "N"],
  "mirror_map": { "SW": "SE", "W": "E", "NW": "NE" },
  "animations": {
    "idle": { "fps": 2, "frames": { "S": ["idle_S.png"], "SE": ["idle_SE.png"] } },
    "walk": { "fps": 7, "frames": { "SE": ["walk_SE_0.png", "walk_SE_1.png", "walk_SE_2.png", "walk_SE_3.png"] } },
    "sit_sofa": { "fps": 1, "seat_offset_y_m": -0.04, "frames": { "default": ["sit_sofa_se.png"] } },
    "sit_chair": { "fps": 1, "seat_offset_y_m": -0.02, "frames": { "default": ["sit_chair_sw.png"] } }
  }
}
```

---

## 5. Three.js 교체 규격 (`web/src/detectiveCharacter.ts`)

현재 [detectiveCharacter.ts](file:///Users/rafaela/01_PROJECT_NOW/the%20wrong%20man/web/src/detectiveCharacter.ts)의 public API(`group`, `setWorldPosition`, `setPath`, `sitOnSeat`, `standUp`, `update(dt)`, `getState()`)를 그대로 유지한 채, 렌더링 모드 토글(`Character Style: 3D Procedural Block | 2.5D NB3 Sprite`)을 추가하면 기술 비교까지 가능합니다:
- **빌보드 회전**: 매 프레임 `spriteMesh.lookAt(camera.position.x, spriteMesh.position.y, camera.position.z)` (Y축만 회전시켜 눕지 않게 유지).
- **8방향 인덱스 선택**: 카메라→캐릭터 벡터와 캐릭터 진행 방향 `facingYaw`의 상대 각도 `relAngle`을 `45°` 섹터로 양자화해 `S/SE/E/NE/N` 선택, 음수 각도는 `texture.repeat.x = -1; texture.offset.x = 1`로 수평 반전.
- **T10 깊이 가림 호환**: `THREE.MeshStandardMaterial` 또는 커스텀 `ShaderMaterial`에 `transparent: false, alphaTest: 0.45, depthWrite: true, depthTest: true, side: THREE.DoubleSide` 적용 → 책상·의자·램프 뒤 가림이 100% 그대로 동작.

---

## 6. 새 세션 시작용 복붙 프롬프트

별도 세션을 열어 아래 문구만 그대로 붙여 넣으시면 바로 스프라이트 생성부터 Three.js 적용까지 이어서 진행할 수 있습니다:

```text
/Users/rafaela/01_PROJECT_NOW/the wrong man/docs/nb3_25d_sprite_guide.md 문서를 먼저 읽고, 그 가이드대로 나노바나나3(gemini-nano-banana-3)로 탐정 캐릭터 2.5D 투명 RGBA 스프라이트(턴어라운드 5방향 + 걷기 사이클 + 착석 포즈 2종)를 생성해줘.
1. 먼저 Step 1 마스터 턴어라운드 시트 1장만 생성해서 내게 보여주고 승인을 받아줘(Identity Lock).
2. 승인 후 Step 2~3 걷기·착석 스프라이트를 생성하고, 발바닥 피벗 정렬 후처리 스크립트로 정규화해 web/public/characters/detective_25d/에 내보내줘.
3. 마지막으로 web/src/detectiveCharacter.ts에 "3D Block / 2.5D Sprite" 전환 토글로 통합하고 브라우저에서 T09 이동·T10 깊이 가림·T11 착석을 검증해줘.
(API 호출은 반드시 pipeline/nb3_client.py를 사용하고, 이번 스프라이트 작업 예산은 $1.50 이내로 관리해줘.)
```
