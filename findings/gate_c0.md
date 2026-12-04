# Gate C0 — Category 0 동기 실험 (E0-1, E0-2) 중간 판정

상태: **discovery pilot 기준 판정 + held-out 확인 완료** (4개 모델, 아래 Held-out 절). 숫자는 모두 `results/category0/*.json`에서 재생성 가능.
환경: H200 x8 (henn), bf16 backbone, greedy, 자체 static per-loop KV 엔진 + CUDA graph decode (eager와 8/8 동일 검증).

## 한 줄 결론

1. **깊이는 모델·과제에 따라 정확도를 실제로 바꾼다 (E0-1)** — 단, "D/2에서 손해"가 보이는 것은 Ouro 계열뿐이고
   (MATH500: 1.4B +17.8pp, 2.6B +20.8pp),
   Huginn은 d8→d16 사이에 절벽(cliff)이 있고 d16≈d32, Dory는 d1~d4 전 구간에서 깊이 둔감하다.
2. **decode는 recurrent block이 지배하고(Ouro ≈ 1.0, Huginn ≈ 0.97, Dory ≈ 0.83), B=1에서 GPU는 놀고 있다 (E0-2)** —
   loop 1회가 HBM weight-read roofline의 6–47% 수준, 커널 수천 개/step (중앙값 1.3–1.9 µs). 같은 GPU에서 W개의
   recurrent block 평가를 한 번에 묶으면 B=1에서 거의 W배(W=4: 3.0–3.7x, Huginn W=8: 5.5–6.4x)로 처리되지만
   B×ctx가 커지면 빠르게 포화(Ouro-1.4B B16 c2048 W4: 1.32x).

## E0-1 깊이 민감도 (discovery 543문항/모델, strict: 잘린 출력은 오답)

| 모델 | 벤치마크 | D 정확도 | D/2 정확도 | D/2 손실 [95% paired CI] | 비고 |
|---|---|---|---|---|---|
| Ouro-1.4B-T (D=4) | MATH500 | 83.2 | 65.3 | **+17.8 [+9.9, +26.7]** | d2 truncation 33% vs 16% |
| | MMLU-Pro | 44.8 | 28.1 | **+16.7 [+6.2, +27.1]** | chemistry/engineering에서 d2 다수 8192 잘림 |
| | GSM-P | 96.0 | 90.0 | +6.0 [+1.0, +12.0] | 천장 근접 |
| | GSM-Sym | 86.5 | 84.4 | +2.1 [−5.2, +9.4] | 깊이 둔감 control |
| | SmallMath | 37.3 | 32.7 | +4.7 [+0.7, +8.7] | L4–L6 floor/cap 제한 |
| Huginn (D=32) | GSM-P | 37 | 36 (d16) | +1 [−9, +11] | d8 2%, d4 0% → **d8–d16 절벽** |
| | GSM-Sym | 30.2 | 28.1 | +2.1 [−7.3, +10.4] | d8 1% |
| | MATH500 | 17.8 | 23.8 | **−5.9 [−10.9, −2.0]** | d16 > d32 (반례), d32 잘림 27% vs 20% |
| | SmallMath / MMLU-Pro | 11.3 / 11.5 | 8.7 / 14.6 | — | floor (descriptive only) |
| Dory (D=4) | GSM-P | 91 | 91 | +0 [−5, +5] | d1 87 (−4) |
| | GSM-Sym | 85.4 | 86.5 | −1.0 [−5.2, +3.1] | d1 80.2 |
| | MATH500 | 85.1 | 88.1 | −3.0 [−6.9, +1.0] | 깊이 둔감 |
| | MMLU-Pro / SmallMath | 45.8 / 40.7 | 47.9 / 40.7 | ≈0 | 8192에서 45% / 59% 잘림 |
| Ouro-2.6B-T (D=4) | MATH500 | 87.1 | 66.3 | **+20.8 [+12.9, +28.7]** | L4/L5에서 +27/+30, d2 truncation 31% vs 12% |
| | SmallMath | 44.7 | 36.7 | **+8.0 [+3.3, +12.7]** | L2 +16, L4 +20 (1.4B는 L4 floor) |
| | MMLU-Pro | 55.2 | 49.0 | +6.2 [−3.1, +15.6] | 경계 |
| | GSM-P / GSM-Sym | 97.0 / 93.8 | 97.0 / 90.6 | +0 / +3.1 | 천장 / control |
| Ouro-1.4B d1 (부분) | GSM-P / MATH500 | 96 / 83 (d4) | 35 / 17 (d1) | +61 / +66 | d1은 붕괴 — 대부분 8192 잘림 |

반례·주의:
- **Ouro의 D/2 손실 대부분은 "길이 실패"와 얽혀 있다.** MATH500 L5에서 d2는 63%가 8192 토큰에 잘림(d4 30%).
  즉 얕은 깊이는 더 길게, 덜 수렴적으로 생각하다가 상한에 걸린다. 16384로 재생성했더니 MATH500 손실이 +6.9pp로 줄었다
  (아래 Cap sensitivity).
- **Huginn MATH500에서 d16 > d32 (discovery, CI가 0을 배제).** d32에서 반복 루프("000…", "+ 1 + 1 …")로 잘리는 문항이
  더 많았다. **held-out에서는 재현되지 않았다** (d16 34.7 vs d32 36.8, 손실 +2.1 [−4.7, +8.9]). discovery 표본(n=101)의
  우연으로 판정하며, "깊을수록 나빠지는 구간"은 근거가 없다.
- **Dory는 D=4 대비 d1도 GSM에서 4–5pp만 손해** → folding 대상으로서의 정확도 여유가 작다(대신 control로 유용).

### Held-out 확인 (frozen plan `configs/heldout_plan.json`, discovery와 겹치지 않는 문항, strict %)

| 모델 | 깊이 | GSM-P | GSM-Sym (ALL / p2) | MATH500 | MMLU-Pro | SmallMath |
|---|---|---|---|---|---|---|
| Ouro-1.4B (n=168/312/399/304/150) | d4 | 96.4 | 83.0 / 69.2 | 83.0 | 48.4 | 70.7 |
| | d2 | 89.9 | 70.2 / 56.7 | 71.2 | 39.5 | 47.3 |
| | 손실 [CI] | +6.5 [+3.0, +10.7] | +12.8 [+8.3, +17.3] | **+11.8 [+7.8, +15.8]** | +8.9 [+3.9, +13.8] | +23.3 [+15.3, +31.3] |
| Ouro-2.6B (n=–/312/399/304/225) | d4 | – | 87.5 / 84.6 | 85.7 | 60.5 | 49.8 |
| | d2 | – | 81.4 / 69.2 | 75.9 | 51.6 | 41.3 |
| | 손실 [CI] | – | +6.1 [+1.9, +10.6] (p2 +15.4) | **+9.8 [+6.5, +13.3]** | +8.9 [+4.3, +13.2] | +8.4 [+3.1, +13.8] |
| Huginn (n=168/312/190/–/75) | d32 | 41.1 | 15.1 / 4.8 | 36.8 | – | 44.0 |
| | d16 | 38.7 | 10.9 / 1.9 | 34.7 | – | 36.0 |
| | d8 | 4.2 | 0.6 / 0.0 | 6.3 | – | 9.3 |
| Dory (n=168/312) | d4 | 90.5 | 77.9 / 81.7 | – | – | – |
| | d2 | 91.7 | 78.8 / 77.9 | – | – | – |
| | d1 | 90.5 | 76.0 / **71.2** (+10.6 [+1.9, +19.2]) | – | – | – |

- **Ouro-1.4B: 모든 데이터셋에서 D/2 손실이 재현된다.** discovery에서 천장·control이었던 GSM-P(+6.0)와 GSM-Sym(+2.1)도
  held-out에서는 +6.5 / +12.8이다. discovery GSM-Sym은 96문항이라 CI가 넓었다. 손실은 난이도가 높을수록 커진다
  (MATH500 L5 +19.6, SmallMath L3 +32.0). 다만 이 수치는 8192 상한 기준이며, 손실 쌍의 80%는 d2가 잘린 경우다(아래 분해).
- **Ouro-2.6B도 4개 데이터셋 모두에서 D/2 손실이 재현된다** (+6.1 ~ +9.8pp). held-out 계획에서 GSM-P는 천장이라 제외했다.
  discovery MATH500 손실 +20.8은 held-out에서 +9.8로 작아졌다. 크기는 1.4B(+11.8)와 비슷하다. 손실은 MATH500 L4–L5,
  GSM-Sym p2, MMLU-Pro physics에 집중된다.
- **Huginn: d8 절벽은 재현되고, d16 > d32는 재현되지 않는다.** d16→d32는 모든 데이터셋에서 +2 ~ +8pp이고,
  유의한 것은 GSM-Sym +4.2 [+0.6, +7.7]뿐이다.
- **Dory: 전반적 둔감성은 재현되고, GSM-Sym p2(가장 어려운 변형)의 d1 손실도 재현된다** (discovery +12.5 → held-out +10.6).
  discovery에서 d4가 가장 높았던 GSM-Sym main은 held-out에서 d4가 가장 낮다(78.8 vs d2 86.5). 이 차이는 잡음으로 판정한다.

### 재현성: bf16 batched greedy는 batch 구성에 따라 궤적이 갈린다 (cap-sensitivity 분석 중 발견)

- 같은 코드·같은 revision·같은 문항이라도 batch 크기/static cache 길이(T)가 다르면 greedy 출력이 초반에 갈라진다.
  Ouro-1.4B 12문항, 4개 실행 설정(pilot B31/T9216, capsens B16/T17408, 소규모 재현 T9216, T17408)에서 첫 600자가 같은
  쌍의 비율: **d2 2–5/12, d4 3–12/12**. 같은 설정 재실행은 d2·d4 모두 12/12 동일(결정적) — 원인은 batch 형상에 따른
  bf16 GEMM/attention 축약 순서 차이로, top-1 margin이 작은 토큰에서 argmax가 뒤집힌다. 얕은 깊이(d2)가 더 자주 뒤집힌다
  (C1-A: d2의 readout margin이 작음).
- 함의: (1) E0-1의 문항별 결과에는 "실행 잡음"이 있으며 문항 bootstrap CI는 이를 포함하지 않는다 → held-out 재현이 필요한
  이유. (2) **Category 2 folding 평가의 "native와 token 일치율"에는 native-vs-native(배치 변경) 잡음 바닥이 존재**하므로,
  같은 batch 구성에서 비교하거나 바닥을 같이 보고해야 한다.

### Cap sensitivity (Ouro-1.4B, 8192에서 d2 또는 d4가 잘린 MATH500/MMLU-Pro 82문항 → 16384 재생성)

- d4 (82/82 완료): 8192에서 잘렸던 42문항 중 4문항이 16384에서 종료했고, 그중 3개가 정답이다. 38문항은 여전히 잘렸고,
  그중 53%는 꼬리 압축률 <0.1(반복 루프)이다. 토큰 수준 비교: 문항의 51%는 8192 토큰까지 pilot과 완전히 같고,
  나머지는 batch 형상 잡음으로 갈라졌다(p10 1544 토큰). strict 정답은 37 → 40.
- d2 (82/82): 재현성 문제로 82/82가 초반(중앙값 368자)에서 pilot과 다른 궤적이다. 그래서 "같은 궤적에서 상한만 바꾼"
  비교가 아니라, 16384 상한 아래의 다른 잡음 실현으로 해석한다. strict 정답 6 → 26. 여전히 43/82가 잘리고, 그 60%가 반복 루프다.
  회복된 문항의 생성 길이 분위수(25/50/75%)는 1651/4892/9009 토큰이다. 일부는 원래 8192 안에 끝날 수 있었던 문항이므로,
  잡음 실현에 따른 변동도 함께 들어 있다.
- 82문항에서 d4−d2 strict 차이: 8192에서 31문항 → 16384에서 14문항.
  이 82문항 외의 문항은 두 깊이 모두 8192 안에 끝났으므로 대체 계산이 가능하다(`analysis/e01_capsens.py` → `results/category0/e01_capsens.json`):

  | Ouro-1.4B discovery | 8192: d4 / d2 / 손실 [95% CI] | 16384: d4 / d2 / 손실 [95% CI] | 잘림률 d2 (8192→16384) |
  |---|---|---|---|
  | MATH500 (n=101) | 83.2 / 65.3 / **+17.8** [+9.9, +26.7] | 86.1 / 79.2 / **+6.9** [−1.0, +14.9] | 32.7% → 13.9% |
  | MMLU-Pro (n=96) | 44.8 / 28.1 / **+16.7** [+6.3, +27.1] | 44.8 / 34.4 / **+10.4** [+1.0, +20.8] | 40.6% → 30.2% |

- 결론 (이전 판단 수정): **Ouro D/2 손실의 상당 부분(MATH500에서 약 60%)은 토큰 상한과 상호작용한다.** 얕은 깊이는
  (i) 더 길게 추론하고, (ii) 일부는 반복 루프에 빠져 끝나지 않는다. 상한을 늘리면 (i)은 회복되지만 (ii)는 남는다.
  depth 축소의 비용이 "정확도"와 "생성 길이" 사이에서 교환된다는 뜻이다.

### 손실 쌍 분해 (d_ref만 정답인 문항에서 얕은 깊이의 결과; `analysis/e01_loss_decomp.py` → `results/category0/e01_loss_decomp.json`)

| | d 얕음이 잘림 (반복 루프) | 잘림 (비루프) | 끝까지 생성했으나 오답 | 역방향(얕은 깊이만 정답) |
|---|---|---|---|---|
| Ouro-1.4B held-out d2 vs d4 | 85 | 77 | 40 | 42 |
| Ouro-2.6B held-out d2 vs d4 | 34 | 77 | 37 | 44 |
| Ouro-1.4B discovery d2 vs d4 | 27 | 26 | 13 | 17 |
| Ouro-2.6B discovery d2 vs d4 | 14 | 26 | 13 | 11 |
| Huginn held-out d8 vs d32 | 26 | 2 | **174** | 11 |
| Huginn held-out d16 vs d32 | 5 | 2 | 76 | 56 |

- Ouro: 손실 쌍의 75–80%가 잘림이다. Huginn: 86%가 정상 종료된 오답이다. **두 모델의 깊이 축소 손실은 기제가 다르다**
  (Ouro는 길이·루프, Huginn은 수렴 미완에 따른 오답).
- 총 작업량(토큰 × loop): Ouro-1.4B held-out d2는 토큰을 1.24배 써서 loop-step이 d4의 0.62배다(50%가 아니라 38% 절감).
  상한 때문에 잘렸으므로 이 값도 하한이다. Ouro-2.6B held-out 1.12배(0.56), discovery 1.10배(0.55), Huginn d8 1.46배(0.36), d16 1.01배(0.51),
  Dory d1 1.02배(0.25).

## E0-2 하드웨어 headroom (H200, bf16, fixed-length decode 128 step x 3 rep)

| 모델 | recurrent share (graph, depth-fit) | loop 1회 (B1 c2048) | HBM roofline 대비 | grouped W ratio (B1 c2048) | (B16 c2048) |
|---|---|---|---|---|---|
| Ouro-1.4B | 0.99–1.00 | 6.0 ms | 6–11% | W2 1.71, W4 3.00 | W4 1.32 |
| Ouro-2.6B | ≈1.00 | 12.1 ms | 6–11% | W2 1.71, W4 3.01 | W2 1.19, W4 OOM(harness) |
| Huginn | 0.95–0.97 | 1.7 ms | 20–47% | W8 5.47 | W8 1.83 |
| Dory | 0.82–0.83 | 8.0 ms | n/a (layout) | W4 3.73 | W4 3.54 |

- Nsight Systems: step당 커널 3k–13k, 커널 중앙값 1.1–1.9 µs, 85–95%가 <10 µs. graph 모드 idle 5–12%, eager 24–77%.
  → 이 decode는 **연산량이 아니라 커널 수/지연에 묶여 있다**(Huginn만 gemm 시간비중 ~80%).
- Ouro-2.6B의 serial/grouped 시간은 Ouro-1.4B의 정확히 ~2.0배(같은 폭, 층 수 2배) → ratio가 동일. 즉 묶음 이득은
  깊이(층 수)가 아니라 **층당 shape(폭·B·ctx)**가 결정한다.
- request-batching control은 grouped와 비슷 → "같은 GPU의 여유 = 배치 축 여유". depth 축 묶음이 특별히 더 싸지는 않지만,
  **단일 요청(B=1) 지연을 줄이는 유일한 축**이라는 점이 핵심.
- grouped 출력 bf16 상대오차 0.01–0.026 (batch-shape 노이즈, fp32 control로 확인).
- 한계: Nsight Compute 미설치(ncu 없음)이고, nsys GPU-metrics 샘플링도 컨테이너 권한 부족(ERR_NVGPUCTRPERM)으로 불가 →
  SM/Tensor/DRAM 카운터는 **측정 불가**. 대신 커널 타임라인(idle 비율·커널 길이 분포)과 HBM roofline 대비로 판단. 엔진은 HF 모듈
  기반 PyTorch(비융합 커널)이라 절대 시간은 production 서빙 스택과 다르다. 비율은 "oracle-ready-state 상한"이지
  end-to-end 속도 향상이 아니다.

## 설계 함의 (C0 단계)

- **Stride/Window**: B=1~4, ctx ≤ 2k 영역에서 W=2–4 묶음은 거의 공짜(1.7–3.7x). B16·ctx2048에서는 W=2 이상 이득이
  급감하므로 *window 크기는 배치·컨텍스트에 따라 적응적*이어야 한다. Huginn(D=32)은 W=8까지 여유가 있다.
- **Predictor/Corrector 정확도 요구치**: Ouro는 8192 상한에서 D/2로 12pp(held-out MATH500)를 잃는다. 근사 상태로 깊이를
  건너뛰는 오차를 그대로 두면 품질 손실이 크므로 corrector가 필수다. 손실은 주로 "더 긴 생성, 반복 루프"로 나타나므로,
  근사 오차가 길이를 늘리는지를 1차 지표로 감시한다. Dory는 오차 허용 폭이 넓다.
- **평가 설계**: 정확도 차이의 상당 부분이 truncation을 통해 나타난다. 그래서 folding 평가에서는 정확도와 함께
  출력 길이, 잘림률, 총 loop-step을 반드시 같이 보고하고, 상한을 두 가지로 측정한다.

## C1 패널 (선언)

- 모델: 4종 모두 (Ouro-1.4B, Ouro-2.6B, Huginn, Dory). Dory는 "깊이 둔감" control, Huginn은 "긴 D·절벽" 사례.
- 워크로드: discovery 5개 벤치마크 전체(깊이 민감 + 둔감 + floor 포함), 문항당 128 decode 위치 (prompt end / 초·중·후반 / 정답 span).
- 통계: 문항 단위 cluster bootstrap, held-out은 E0-1 확인에만 사용.

## Held-out 확인 계획 (discovery만 보고 고정, `configs/heldout_plan.json`)

| 모델 | 깊이 | 세트 | 문항 | 목적 |
|---|---|---|---|---|
| Ouro-1.4B | 2, 4 | MATH500, MMLU-Pro, GSM-P, GSM-Sym, SmallMath L2–L3 | 1333 | D/2 손실 확인 + GSM-Sym control |
| Huginn | 8, 16, 32 | GSM-P, GSM-Sym, MATH500 L1–L3, SmallMath L1 | 745 | 절벽(d8≪d32), d16≈d32, d16>d32 반례 |
| Dory | 1, 2, 4 | GSM-P, GSM-Sym | 480 | 깊이 둔감 control |
| Ouro-2.6B | 2, 4 | MATH500, SmallMath L2–L4, MMLU-Pro, GSM-Sym | 1240 | D/2 손실 확인 (GSM-P 천장 제외) |

cap: Ouro/Dory 8192, Huginn 3584(native ctx 4096) 고정. cap sensitivity: Ouro-1.4B MATH500+MMLU-Pro에서 d2/d4 중 하나라도
잘린 82문항을 16384로 재생성.
