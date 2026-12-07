# C1-F Phase A — 오차 메커니즘 (F1 · F4 · F7 · F8) 결과

- 작성: 2026-12-07
- 범위: fit role만 사용합니다. 4개 모델 × 200문제 × 8 positions입니다.
- 수치 조건:
  - 주요 dynamics는 모두 fp32(TF32 off)로 측정했습니다.
  - bf16은 재현성 확인과 수치 floor 측정에만 사용했습니다.
- 집계 결과: `results/category1f/phaseA_<model>.json`, `results/category1f/F1/f1_native_<model>.json`
- 그림: `figures/c1f_phaseA.png`

> 이 문서는 **오프라인 메커니즘 분석**입니다. 여기서 쓰는 다음 특징은 oracle입니다. 배포 결정 규칙에 들어갈 수 없습니다.
> - 참 update 방향
> - reference margin gradient
> - 정확한 Jacobian 방향
> - 참 최종 오차
>
> Phase B(F2/F3/F5/F6)는 시작하지 않았습니다. 아래 "다음 실험"은 계획이며 완료된 것이 아닙니다.

## 0. 판정 요약

| 질문 | 판정 | 근거 (§) |
|---|---|---|
| Q1. 예측 오차의 병목은 magnitude보다 **direction**인가 | **지지** (4개 모델) | O1 |
| Q2. backbone은 방향에 따라 오차를 다르게 증폭하는가 | **지지**. 다만 부호와 크기가 **모델별로 다름** | O2, O3 |
| Q3. hidden 오차가 작으면 출력 오차도 작은가 | **조건부 기각**. 실제 예측 오차는 같은 최종 norm의 random보다 출력 KL이 2.3–6.3배 큼 | O4 |
| Q4. 출력 위험은 hidden magnitude + margin + depth로 대부분 설명되는가 | **지지** (CV R² 0.54–0.61). 단순 방향 특징의 추가 설명력은 작음(+0.006–0.042) | O5 |
| Q5. 고이득(high-gain) 방향은 문제와 context를 넘어 공유되는가 (오프라인 profiling 가능성) | **조건부 지지**. Huginn은 강하게, Ouro는 중간, Dory는 약하게 공유됨 | O2 |
| Q6. Dory massive 좌표가 오차 전파와 출력을 지배하는가 | **기각**. massive 방향은 backbone gain이 random의 0.13배이고 readout에서도 거의 보이지 않음 | O6 |
| Q7. bf16으로 dynamics를 측정해도 되는가 | **기각** (작은 섭동, Dory, Huginn 후반 depth). 출력 KL 재현은 섭동 ≥10%에서만 가능 | O7 |

## 1. 실제 완료 그리드

| 작업 | ouro14t | ouro26t | huginn | dory | 비고 |
|---|---|---|---|---|---|
| mechanism tier F1/F4/F7 (fp32) | 200/200 · 682,584 rows | 200/200 · 682,584 | 200/200 · 2,153,237 | 200/200 · 1,598,332 | 8 pos/문제. Huginn은 1595 pos (생성이 짧은 문제 일부) |
| jacobian tier F4/F7 + Krylov(8) | 30/30 · 24,802 | 30/30 · 24,802 | 30/30 · 46,723 | 30/30 · 63,386 | 4 pos/문제, mags 0.01/0.1/0.3 |
| precision audit | 40/40 · 160 | 40/40 · 160 | 40/40 · 160 | 40/40 · 160 | 4 pos/문제 |
| bf16 / fp32 확인 (matched rows) | 17,200 | 17,200 | 28,240 | 50,800 | 20문제 × 4 pos |
| F1 native (CPU, 기존 bf16 states) | 200 · 25,499 pos | 200 · 25,600 | 200 · 23,663 | 200 · 25,600 | 128 pos/문제 |
| corrupt / missing / unexpected | 0/0/0 | 0/0/0 | 0/0/0 | 0/0/0 | `UidStore.validate` |

**실행 기록**
- 큐 `configs/c1f/jobs_A.jobs`의 27개 작업이 모두 rc=0으로 끝났습니다(`not done: []`).
- 시간은 16:47–17:22로 35분이 걸렸고, 사용량은 3.96 GPU-h입니다.
- raw 저장량은 ouro 4.3 GB씩, dory 14 GB, huginn 22 GB입니다. 모두 `$LF_RAW` 아래에 있고 Git에는 넣지 않습니다.

**공통 사항**
- 군집 단위: C1F group입니다. GSM-Sym은 family 하나가 group 하나이고, fit role에는 group이 165개 있습니다.
- CI: 2000회 cluster bootstrap으로 구한 95% CI입니다.
- 단위: 모든 평균은 문제별 평균의 평균입니다.
- 정의: 아래에서 **gain**은 한 step의 ‖F_i(h+e) − F_i(h)‖/‖e‖입니다. **amp_D**는 최종 depth D까지 전파한 ‖e_D‖/‖e_in‖입니다.

## 2. 관찰 (Observation → 반례 → 해석 → Technique implication)

### O1. 예측이 실패하는 원인은 방향입니다. 방향을 알면 history의 크기 추정만으로 오차가 크게 줄어듭니다 (F1)

**Observation.** horizon 1, 중간 anchor(D4 모델은 2, Huginn은 8)의 hidden 상대오차입니다.
- 출처: native F1(128 pos, bf16 states). fp32 mechanism F1(8 pos)과 값이 ±0.01 안에서 일치합니다.
- 예측 방향과 참 변위의 cos가 낮습니다. linear/geom 공통으로 Ouro-1.4B 0.20, Ouro-2.6B 0.41, Huginn 0.13, Dory 0.07입니다.
- 방향만 정답으로 바꾸면(true dir + geom 크기) 오차가 크게 줄어듭니다.
  - Huginn: 0.014 (const 0.258)
  - Ouro-1.4B: 0.118 (const 0.316)
  - Ouro-2.6B: 0.090 (const 0.268)
- 크기만 정답으로 바꾸면(pred dir + true 크기) 오차가 constant보다 큽니다. Huginn 0.341, Ouro-1.4B 0.407입니다.
- 예측 방향 위의 최적 scalar(proj_signed, oracle)도 constant 대비 2–15%만 개선합니다.
- 크기 추정의 성질은 predictor마다 다릅니다(lmr = log 크기비).
  - linear/mean2/second는 크기를 체계적으로 과대평가합니다(lmr +0.2 ~ +1.5, Dory mean2/second는 +4.9 ~ +5.6).
  - geom은 Ouro와 Huginn에서 거의 정확합니다(lmr −0.12 ~ 0.00).
  - geom이 constant를 이기는 비율: Ouro-1.4B 22%, Ouro-2.6B 43%, Dory 58%, Huginn 1%. 나머지 predictor는 0–1%입니다.

**반례.**
- Dory에서는 방향을 알아도 개선이 작습니다(0.012 vs const 0.013). Dory의 실제 update가 이미 매우 작기 때문입니다(depth 2–3에서 ‖h‖의 0.9%와 0.5%). constant 자체가 거의 정답입니다.
- Huginn horizon 8에서는 geom의 크기도 과대평가로 깨집니다(lmr +1.03). 그래서 true dir + geom 크기의 오차가 0.79로, const 0.42보다 나쁩니다.
- 즉 "크기는 쉽다"는 결론은 짧은 horizon에서만 성립합니다.

**해석.**
- 오차의 대부분은 방향 성분이 틀린 데서 옵니다. 현재의 history 기반 predictor는 다음 update 방향을 거의 맞히지 못합니다.
- 예측 방향을 유지한 채 크기만 조정하는 corrector는 상한이 constant 근처입니다.

**Technique implication.**
- Predictor 개선의 대상은 방향입니다. 짧은 horizon의 크기는 geom 감쇠율로 충분합니다.
- 방향을 예측하지 못하면 "constant + 작은 보정"이 안전한 기본값입니다.
- 이 기본값은 Phase B에서 heldout으로 확인해야 합니다.

### O2. backbone gain의 방향 의존성은 모델마다 부호가 다르고, 고이득 방향은 일부 공유됩니다 (F4, Krylov)

**Observation.** 중간 anchor에서 크기 10%의 섭동을 넣었을 때, matched random 대비 gain 비입니다(그림 A).

| | random gain (a≥1) | 다음 update 방향 (a≥1) | update span 직교 | kry_hi (측정 gain/random) | kry_hi 문제 간 \|cos\| 중앙값 (random 기준선) |
|---|---|---|---|---|---|
| Ouro-1.4B | 0.87–0.93 | **0.46–0.56×** | 1.00× | ≈9–10× (σ_hi 13–14) | 0.12–0.25 (0.018) |
| Ouro-2.6B | **1.52–1.58** (확장) | **0.23–0.28×** | 1.00× | ≈7× (σ_hi 23–26) | 0.15–0.24 (0.018) |
| Dory (non-massive 척도) | 0.060–0.063 | **1.6–1.7×** | 1.00× | ≈26–27× (σ_hi 1.6) | 0.06–0.09 (0.016) |
| Huginn | 0.59–0.65 | **1.14–1.21×** | 1.00× | ≈6–7× (σ_hi 4.8–6.0) | **0.35–0.62** (0.011) |

- 오차가 최종 depth까지 남는 정도(random 방향의 amp_D 중앙값)도 모델마다 수십 배 차이가 납니다.
  - Ouro-1.4B: a1→D 0.50, a3→D 0.83
  - Ouro-2.6B: a1→D 0.83, a3→D 1.5
  - Huginn: a8→D 0.0007, a16→D 0.007, a24→D 0.07, a31→D 0.65
  - Dory: a1→D 0.0008, a2→D 0.006, a3→D 0.055
- 이전 update 방향은 a≥2에서 다음 update 방향과 같은 경향입니다. 예외는 a1입니다: Ouro-1.4B 0.98×, Dory 0.10×(첫 update가 massive 방향), Huginn 0.93×.
- kry_lo 방향은 문제 간 \|cos\|가 random 기준선과 같습니다.
- kry_hi는 update 방향과 거의 직교합니다(cos ≈ 0.00).
- 진단: adjoint 일관성 오차는 Ouro 1.5e-5–5e-4(a0이 최대), Huginn 6–7e-6, Dory 3–6e-4입니다.

**반례.**
- "update 방향이 위험하다"는 Dory/Huginn에서만 맞습니다. Ouro에서는 update 방향이 random의 1/2–1/4로 **감쇠**됩니다.
- Huginn a0에서는 update 방향이 1.6배이고, Dory a0에서는 0.16배입니다. 첫 step은 다른 regime입니다.
- kry_hi는 one-step gain이 크지만, Huginn 중간 anchor에서는 최종 출력 KL이 거의 0입니다(a8: 3e-6). 이후 depth에서 감쇠되기 때문입니다. 즉 one-step 고이득 ≠ 출력 위험입니다.

**해석.**
- 단일한 "위험 방향 규칙"은 없습니다.
- 다만 모델 × depth별로 **안정적인 특성**이 있습니다.
  - per-step gain 수준: 문제 간 CI 폭이 ±2% 이내입니다.
  - update 방향의 상대 gain 부호
  - amp_D 감쇠율
  - 고이득 subspace (Huginn에서 특히 공유됨)
- 이 특성은 문제마다 다시 측정할 필요가 없는 **오프라인 profile**의 후보입니다.

**Technique implication.**
- Huginn에서는 중간 depth 오차가 출력까지 거의 남지 않습니다. 초·중반 depth의 근사(stride/skip)는 출력 영향이 작을 가능성이 큽니다.
- Ouro는 오차가 D까지 거의 그대로 남습니다(2.6B는 확장). 마지막 1–2 step의 근사가 위험합니다.
- 이 판단의 근거는 one-step gain이 아니라 amp_D입니다.
- 공유 kry_hi subspace의 실용성(profile 후 heldout에서도 같은 subspace인지)은 Phase B 검증 대상입니다.

### O3. 실제 예측 오차는 다음 update와 반대 방향을 향하고, backbone 감쇠도 그 방향의 성질을 따릅니다 (F4 actual)

**Observation.**
- 실제 constant/linear/geom 오차와 다음 update의 cos는 D4 a2–a3, Huginn a8–a31에서 대부분 음수입니다(최대 −0.46). 예외는 첫 step 근처(Huginn a1 +0.37, Dory a1 +0.21)입니다.
- 같은 위치에서 실제 오차의 one-step gain을 random과 비교했습니다(D4는 a3 const k1, Huginn은 a24).
  - Ouro-1.4B: 0.36 vs 0.87
  - Ouro-2.6B: 0.31 vs 1.58
  - Dory: 0.090 vs 0.060
  - Huginn: 0.78 vs 0.65
- 즉 Ouro에서는 실제 오차가 random보다 2.4–5배 덜 증폭되고, Dory와 Huginn에서는 1.2–1.5배 더 증폭됩니다. O2의 update 방향 부호와 같습니다.
- Dory 실제 오차의 massive 에너지 비율은 반으로 갈립니다.
  - a1을 맞히는 문제(첫 step 포함): 0.97
  - a2–a3: 0.17–0.22
  - h의 massive 비율(~0.95)보다 훨씬 낮습니다.

**반례.** Ouro 첫 step의 오차는 gain 1.0–1.1입니다(a1 const k1, rel_in ≈ 1.0). constant 예측이 embedding 다음 상태를 전혀 맞히지 못하는 regime입니다.

**해석.**
- 실제 오차는 "다음 update를 빠뜨린 것"이 주성분입니다. 그래서 backbone이 그 오차를 어떻게 다루는지는 update 방향의 gain을 따릅니다.
- Ouro의 backbone은 빠진 update를 다음 step에서 일부 **스스로 메우는** 경향이 있습니다. Dory와 Huginn은 그렇지 않습니다.

**Technique implication.**
- 같은 predictor라도 Ouro에서는 backbone 자기보정 덕분에 hidden 오차가 줄어듭니다. Dory/Huginn에서는 줄지 않습니다.
- corrector의 필요성과 위치는 모델별로 다르게 잡아야 합니다.

### O4. hidden에서 감쇠되는 것과 출력에 안전한 것은 다릅니다. 실제 오차는 같은 norm의 random보다 출력에 2.3–6.3배 해롭습니다 (F1, F7)

**Observation.**
- 측정 방법: horizon-1 실제 예측 오차를 D까지 전파했습니다. 같은 최종 norm의 random 방향과 출력 KL을 비교했습니다(그림 B, log 비 평균, 95% group CI).

  | 모델 | constant | geom |
  |---|---|---|
  | Ouro-1.4B | 2.35× [2.07, 2.63] | 2.33× |
  | Ouro-2.6B | 3.10× [2.73, 3.51] | 2.52× |
  | Dory | 6.33× [5.19, 7.63] | 6.26× |
  | Huginn | 2.41× [1.62, 3.55] | 2.43× |

- F7(readout만 섭동, 크기 10%)에서 방향별 출력 KL을 random과 비교했습니다.

  | 방향 | Ouro-1.4B | Ouro-2.6B | Dory | Huginn |
  |---|---|---|---|---|
  | 마지막 update 방향 | 1.15× | 1.31× | **8.6×** | 2.2× |
  | random을 중간 anchor에서 D까지 전파한 방향(prop_rand) | 3.2× | 3.7× | **5.9×** | 1.4× |
  | 실제 const 오차를 전파한 방향 | 2.3× | 3.2× | **7.8×** | 1.8× |

- **해석의 주요 결과:** backbone 전파는 random 방향도 readout에 더 민감한 방향으로 회전시킵니다.
- margin이 지배적입니다(F7 random 10%).
  - margin < 1: KL 0.003–0.010, top-1 flip 7–16%
  - margin ≥ 3: KL 1–2e-4, flip 0%
- oracle margin gradient 방향은 random보다 KL이 e^6.4–e^10배입니다. "−" 방향으로는 10%에서 56–75%가 flip됩니다.

**반례.**
- Huginn 중간 anchor(a8) 오차의 최종 KL은 평균 1e-6으로, fp32 floor 수준입니다. Huginn의 2.4×는 floor 위에 있는 행들에서만 계산한 조건부 값입니다. CI가 넓습니다.
- Ouro에서는 hidden 감쇠(O3)와 출력 위험(O4)이 반대 방향으로 작용합니다.
  - Ouro-1.4B의 anchor 2 const 오차(depth 3에 주입)는 hidden gain이 0.36으로 감쇠됩니다.
  - 그러나 출력 KL은 같은 norm random의 2.3배입니다.

**해석.**
- hidden 오차 크기만으로는 출력 위험을 과소평가합니다. 실제 오차와 backbone이 회전시킨 오차는 readout이 민감한 subspace에 random보다 많이 실립니다.
- 다만 margin gradient와의 cos²는 여전히 0.0004–0.005로 작습니다. 단일 gradient 방향 하나로 설명되는 효과는 아닙니다.

**Technique implication.**
- 수용 기준(acceptance)과 corrector 평가는 hidden 상대오차가 아니라 readout 기준으로 해야 합니다. 예: 출력 KL, 또는 readout margin 가중치.
- low-margin 위치가 위험의 대부분을 차지합니다. 실제 decode에서 관측 가능한 현재 margin을 위험 신호로 쓰는 방안은 Phase B/C에서 검증해야 합니다.
- reference margin과 margin gradient는 oracle입니다.

### O5. 출력 위험은 hidden magnitude + margin + depth로 대부분 설명됩니다. 방향 특징의 추가 설명력은 작지만, 고정 크기에서의 순위 역전은 흔합니다 (F8)

**Observation.**
- 대상: primary 척도의 F4 행 + 실제 오차 행 중 KL > 1e-6인 행입니다. 모델당 65k–163k 행, 200문제입니다.
- 목표: log 최종 KL. 방법: group 5-fold CV R²입니다.

| | 입력 크기+depth+margin | 최종 크기+depth+margin | +방향 특징 | 방향 추가분 (95% CI) |
|---|---|---|---|---|
| Ouro-1.4B | 0.524 | 0.572 | 0.580 | +0.007 [0.004, 0.011] |
| Ouro-2.6B | 0.431 | 0.598 | 0.604 | +0.006 [0.004, 0.009] |
| Dory | 0.315 | 0.542 | 0.583 | +0.042 [0.032, 0.051] |
| Huginn | 0.571 | 0.612 | 0.652 | +0.040 [0.032, 0.047] |

- 방향 특징은 최종 오차와 margin gradient의 cos², update span 에너지, (Dory는) massive 비율입니다.
- 계수: log 최종 오차 1.29–1.66(KL ∝ 오차^1.3–1.7, 이차보다 약간 느림), log margin −0.74 ~ −1.50입니다.
- 같은 문제·위치·anchor·입력 크기에서 방향만 다른 쌍의 rank reversal을 셌습니다. 최종 hidden 오차가 10% 이상 다른 쌍 중, 오차가 큰 쪽의 KL이 더 작은 비율입니다.

  | | 순위 역전 비율 | 강한 역전 (오차 ≥2배 큰데 KL ≤1/2) |
  |---|---|---|
  | Ouro-1.4B | 22.9% | 2.1% |
  | Ouro-2.6B | 16.4% | 1.5% |
  | Dory | 17.3% | 0.6% |
  | Huginn | 29.5% | 0.10% |

  Huginn의 역전은 depth가 깊어질수록 늘어납니다(a4 9%, a31 29%).
- 서술적 사분면(amp_D × 단위 오차당 KL, fit 중앙값 임계값; 확립된 class가 아님)의 분포입니다.
  - random 방향은 Ouro에서 84–97%가 high-amp입니다.
  - 실제 오차는 Ouro에서 56–71%가 low-amp입니다.
  - Huginn의 실제 오차는 69%가 high-sensitivity입니다.

**반례.** "방향이 중요하다"(O4: 같은 norm에서 2–6배)와 "방향 특징의 R² 기여가 작다"는 모순이 아닙니다.
- 행 사이의 KL 분산은 크기와 margin이 대부분 설명합니다(KL 범위가 수십 자릿수에 걸쳐 있음).
- 방향 효과는 그 위에 얹힌 약 0.5–1.8 log 단위의 이동입니다(F8 실제/matched random 중앙값, O4).
- 또 지금의 방향 특징(cos² margin gradient)은 그 이동을 잘 포착하지 못합니다.

**해석.**
- 출력 위험 모델의 1차 항은 "최종 오차 크기 × margin"입니다.
- 방향은 2차 보정입니다. 다만 고정 크기 안에서 순위를 자주 바꿀 만큼은 큽니다.
- 쓸 만한 방향 특징은 아직 찾지 못했습니다(negative evidence).

**Technique implication.**
- 위험 추정은 `KL ≈ c(model, depth) · ‖e_D‖^~1.5 / margin^~1` 꼴의 profile이 기본입니다.
- 방향 항은 모델별 상수 배수(O4의 2–6배)로 넣는 것이 현실적입니다.
- 방향 특징을 학습하는 일은 Phase B 연구 과제로 남깁니다.

### O6. Dory massive 좌표는 오차 전파와 출력을 지배하지 않습니다. RMSNorm과 readout이 그 방향을 상쇄합니다 (F4, F7, matched magnitude)

**Observation.**
- 같은 크기의 섭동을 넣었을 때 one-step gain입니다.
  - massive 2좌표 안의 random 방향(mass_rand): 0.008
  - h의 massive 성분 방향(mass_h): 0.010
  - full random: 0.060
  - massive 2좌표를 제외한 random(rand_offmassive): 0.061
  - massive 방향의 gain은 random의 0.13–0.17배입니다.
- readout(F7, 10%)에서 random 대비 KL입니다.
  - mass_h: e^−5.8배로, 사실상 보이지 않습니다. massive 크기를 키우거나 줄여도 final norm이 상쇄합니다.
  - mass_rand(두 massive 좌표 사이 비율을 바꿈): 0.67배로 random에 가깝습니다.
- kry_hi의 massive 에너지 비율은 2e-5입니다. 고이득 방향은 massive와 무관합니다.
- 척도 비교: non-massive 척도와 full 척도에서 gain이 같습니다(선형 영역). 척도는 크기 축의 정의만 바꿉니다. nm 10%는 full 약 2.2%에 해당합니다.
- 실제 predictor 오차는 masking하지 않은 원래 벡터로 분석했습니다. massive 에너지 비율은 a2–a3에서 0.17–0.22이고, 첫 step을 포함하면 0.97입니다.

**반례.** 첫 step(a0→1)의 오차는 massive 성분이 지배합니다(0.97). 그래도 그 오차의 amp_D는 1e-4 수준이고 출력 KL은 2e-5입니다. 지배적이어도 무해합니다.

**해석.**
- massive activation은 norm은 지배하지만 전파와 출력 위험에는 기여하지 않습니다.
- 그래서 Dory의 섭동 크기는 non-massive 척도로 정의하는 것이 맞습니다. full 척도의 10%는 실제로는 non-massive 섭동 45%에 해당합니다.

**Technique implication.**
- Dory의 오차 예산, 수용 기준, 근사 정밀도는 non-massive 성분 기준으로 잡아야 합니다.
- massive 2좌표는 근사가 거칠어도 됩니다. 단, 둘 사이의 비율은 random 수준으로 민감합니다.
- massive 좌표를 backbone 입력에서 제거하는 실험은 하지 않았습니다(지시대로).

### O7. 수치 floor: bf16의 한 step 오차는 Ouro/Huginn 약 1%, Dory 0.4%입니다. Dory 후반과 Huginn 마지막 depth에서는 이것이 실제 update와 같은 크기입니다 (precision audit)

**Observation (모델 · depth · context별, 그림 D).**

| | local bf16 step 오차 (fp32 입력, fp32 KV를 cast) | context drift 포함 (bf16 자체 KV) | 누적 bf16–fp32 상태 차이 (depth 1→D) | 누적 오차의 context 의존 (D, <512 / ≥2048) | readout KL64 (local / 누적) |
|---|---|---|---|---|---|
| Ouro-1.4B | 1.10–1.18% | 1.45–1.91% | 1.47% → 2.50% | 2.7% / 3.4% | 9e-5 / 1.8e-4 |
| Ouro-2.6B | 1.10–1.33% | 1.35–2.44% | 1.37% → 3.30% | 2.7% / **5.2%** | 9e-5 / 2.8e-4 |
| Huginn | 0.97–1.01% | 1.02–1.12% | 1.05% → 1.80% (포화) | 1.8% / 1.7% | 9e-5 / 1.2e-4 |
| Dory | 0.42–0.44% | 0.49–0.53% | 0.50% → 0.60% | 0.51% / 0.62% | 1.5e-4 / 4.3e-4 |

- dtype cast만으로 생기는 오차(‖bf16(h)−h‖/‖h‖)는 0.13–0.17%입니다.
- bf16 zero control은 batch shape R = 1/64/256에서 같습니다. Huginn은 소수점 4자리까지 같고, Ouro는 ±3% 안입니다. 즉 batch shape는 floor를 바꾸지 않습니다.
- Dory의 실제 fp32 update는 depth 2에서 0.93%, depth 3에서 0.52%입니다(bf16 local 0.43%). Huginn의 update는 depth 30–31에서 0.91%와 0.82%로 bf16 local(0.98%)보다 작습니다. 이 지점에서는 bf16 한 step 오차가 실제 update와 같은 크기가 됩니다.
- bf16 확인(같은 섭동을 bf16과 fp32에서 비교, cast 후 실제 섭동 크기와 방향을 기록함)의 결과입니다.
  - 1%: cast 후 섭동 방향 cos 0.985–0.987, 크기 오차 16–17%입니다. bf16 gain이 fp32의 1.6–2.6배로 과대평가됩니다.
  - 10%: Ouro/Huginn의 gain 비가 0.98–1.07입니다. readout만 섭동한 F7의 KL 비는 e^−0.12 ~ e^0.02이고, backbone을 거친 F4의 KL 비는 Ouro e^0.08 ~ e^0.48입니다(Huginn 중간 anchor는 floor 근처라 비교 불가).
  - Dory gain 비는 10% full에서 1.5배, nm 10%에서 4.5배, full 30%에서도 1.13배입니다.
- fp32 floor는 다음과 같습니다.
  - fp32 zero control의 상대 오차: p99 ≤ 5e-6
  - KL fp32−fp64: p99 1–4e-6, 최대 1.4e-4
  - 음수 KL: fp32에서 26k–149k행, fp64에서 465–5,205행입니다. fp64 값은 모두 ≥ −1.7e-15입니다.
  - 음수 KL은 fp32 반올림이 원인입니다. 0으로 바꾸지 않았고, KL < 1e-6은 해석하지 않았습니다.

**반례.**
- Ouro-2.6B의 누적 drift는 context ≥ 2048에서 5.2%로, 짧은 context의 두 배입니다.
- smoke에서 정한 단일 기준값("Ouro/Huginn 10%, Dory 30%")은 모델 평균으로는 맞습니다. 하지만 depth와 context에 따라 실제 floor가 2배까지 움직입니다.

**해석.**
- bf16 floor는 "누적"보다 "한 step local"이 더 기본적인 양입니다. Huginn은 누적이 포화하고, Ouro는 depth와 context를 따라 누적됩니다.
- Dory 후반 depth와 Huginn 마지막 몇 depth에서는 bf16 inference 자체가 실제 update와 비슷한 크기의 잡음을 매 step 넣고 있습니다.

**Technique implication.**
- 근사 오차의 목표치를 bf16 local floor(Ouro/Huginn ~1%, Dory ~0.4%) 아래로 잡는 것은 의미가 약합니다.
- Huginn 마지막 depth와 Dory depth ≥ 2에서는 근사 오차를 floor 수준으로 허용해도 bf16 native와 구분되지 않을 수 있습니다. 이 판단은 출력 수준에서 Phase C로 확인해야 합니다.
- dynamics 측정은 계속 fp32로 해야 합니다.

### O8. 데이터셋별 결과, GSM-Sym family, 중복 민감도

- 데이터셋별 일관성: 주요 효과의 데이터셋별 평균은 5개 데이터셋에서 같은 부호이고, 크기 차이는 ±20% 안입니다.
  - 효과: update 방향의 gain, random gain, 출력 KL, F1 오차
  - 예: Ouro-1.4B a2 update 방향 log gain은 −0.80(smallmath) ~ −0.98(gsmp)입니다.
- GSM-P와 GSM-Sym은 JSON의 `by_ds`에 따로 보고했습니다.
- **GSM-Sym fit의 40문제는 독립 family 5개뿐입니다.** GSM-Sym CI는 family 단위이며 5개 군집에 기반하므로 해석 폭이 넓습니다. GSM-P는 40문제 = 40 group입니다.
- Cat0에서 발견한 데이터셋 간 중복은 split 단계에서 같은 group으로 묶었습니다. fit role에 걸린 중복 group은 7개이고, 실제로 제거되는 문제는 1개입니다.
- 중복 제거 민감도(`dedup`): 결과가 바뀌지 않습니다.
  - 예: Ouro-1.4B const rel_err 0.3060 → 0.3056
  - 예: random log gain −0.1353 → −0.1360

## 3. 모델별 정리

| | Ouro-1.4B | Ouro-2.6B | Dory | Huginn |
|---|---|---|---|---|
| **유의미한 관찰** | update 방향 감쇠(0.5×). 오차가 D까지 대부분 남음(amp_D 0.5–0.8). 실제 오차가 출력에 2.3× 해로움 | random 섭동이 **확장**됨(1.5/step). update 방향은 0.25×. 장문맥에서 bf16 누적 drift 5% | per-step 강한 수축(0.06). update 방향 1.7×. readout에서 update 방향 8.6×, 실제 오차 6.3× | per-step 0.65 수축. a8 오차는 D에서 1/1000. 고이득 방향의 문제 간 공유가 강함(\|cos\| 0.35–0.62) |
| **반례** | 첫 step 오차는 gain 1.0(constant 실패 regime) | hidden 감쇠(0.31×)인데 출력 3.1× 해로움 | 방향을 알아도 개선이 작음(constant 오차가 이미 1.3%) | Huginn 출력 효과는 floor 근처라 CI가 넓음. horizon 8에서 geom 크기 붕괴 |
| **Magnitude 역할** | geom 크기 정확(lmr −0.12). 출력 KL ∝ 최종 오차^1.5 | geom 크기 정확(0.00) | geom 크기 과소(lmr −2.9). 모든 크기 정의는 non-massive 기준 | 짧은 horizon에서 크기 거의 정확. 긴 horizon에서 과대 |
| **Direction 역할** | 방향을 고치면 오차 0.38×. 같은 norm에서 방향이 KL을 2.3× 바꿈. R² 추가 +0.007 | 0.34×, 3.1×, +0.006 | 0.92×, 6.3×, +0.042(가장 큼) | **0.05×**, 2.4×, +0.040 |
| **Offline profiling 후보** | depth별 gain/amp_D 표. update 방향 감쇠계수. 마지막 step 민감 | 같음. 장문맥 bf16 floor 보정 | non-massive 기준 오차 예산. massive 2좌표의 저정밀 허용. depth별 수축률 | 공유 kry_hi subspace. 초중반 depth 근사 허용(amp_D 표). 마지막 depth floor |

## 4. Offline profiling으로 포착할 가능성이 높은 특징 (우선순위)

모두 문제 독립적인 모델 × depth 수준의 profile 후보입니다. 아래 1–5는 Phase B에서 heldout 일반화를 검증하기 전까지 "가능성"입니다.

1. **depth별 오차 감쇠/증폭 표 (per-step gain, amp_D).**
   - 문제 간 CI가 평균의 ±2% 안이고 5개 데이터셋에서 같은 값입니다.
   - 어디를 근사해도 되는지에 대한 1차 정보입니다.
   - 예: Huginn 초중반 depth, Dory 전 depth, Ouro는 마지막 step 보호.
2. **출력 위험의 크기 × margin 스케일링.**
   - 모델별 `log KL ≈ a + 1.3–1.7·log‖e_D‖ − 0.7–1.5·log margin + depth 항`입니다.
   - 실제 decode에서 margin은 현재 depth의 readout으로 관측할 수 있습니다. 단, 그 readout을 계산하는 비용이 있습니다.
3. **실제 오차의 방향 배수.** 같은 norm의 random 대비 출력 KL 2–6배를 모델별 상수로 반영합니다.
4. **update 방향 gain의 부호와 크기(모델별).** Ouro 자기보정, Dory/Huginn 비보정. corrector를 어디에 둘지 정하는 근거입니다.
5. **공유 고이득 subspace.**
   - Huginn은 강하게 공유되고, Ouro는 중간, Dory는 약합니다.
   - 실제 오차가 이 subspace에 얼마나 실리는지는 **측정하지 않았습니다**(다음 실험).
6. **Dory massive 좌표 처리 규칙.** 크기 척도는 non-massive를 쓰고, massive 비율만 보존합니다.

포착이 어렵거나 불가능한 것은 다음과 같습니다.
- 토큰별 참 update 방향(예측 cos ≤ 0.41).
- 단일 margin gradient 방향으로 위험을 설명하는 것(cos² ≤ 0.005).
- 이번 단순 방향 특징으로 순위 역전을 예측하는 것.

## 5. 해석의 한계

- **fit role만 사용했습니다.** 모든 수치는 discovery fit의 기술 통계이고 heldout 일반화는 검증하지 않았습니다. 사분면 임계값도 fit 중앙값입니다.
- **native F1은 bf16 states입니다.** 128 pos native F1은 bf16으로 저장된 trajectory에서 계산했습니다. 8 pos fp32 F1과 ±0.01 안에서 일치하는 것만 확인했습니다.
- **jacobian tier는 30문제 × 4 pos입니다.** Krylov 8회 반복의 σ는 상한 추정입니다. adjoint 일관성은 Dory가 3–6e-4로 가장 나쁩니다.
- **Huginn 출력 효과는 floor 근처입니다.** 초중반 anchor는 KL이 fp32 floor(1e-6) 근처라, 비율(O4)은 floor 위 행에 대한 조건부 값입니다.
- **GSM-Sym은 독립 family 5개입니다.** CI가 넓습니다.
- **Cat0 중복은 limitation으로 남깁니다.** split에서 같은 group으로 묶었고 민감도 분석도 했지만(O8), 한계로 기록합니다.
- **F8 방향 특징은 3–4개뿐입니다.** "방향 특징의 R² 기여가 작다"는 이 특징 집합에 한정된 결론입니다.
- **출력 지표는 teacher-forced 한 위치의 KL/top-1입니다.** free-running 누적 효과는 다루지 않았습니다(별도 승인 필요).

## 6. 다음 실험 우선순위 (계획 — 미실행)

1. **Phase B F2/F3: 1번 profile 표의 heldout 일반화.** fit 표로 test role의 amp_D와 KL 스케일링을 예측하고 오차를 측정합니다.
2. **실제 오차의 고이득 subspace 투영 측정.** F4 jac 벡터는 이미 저장되어 있습니다. Huginn과 Ouro를 먼저 하고, CPU 분석이 가능한지 확인합니다.
3. **관측 가능한 margin(현재 depth readout) 기반 위험 신호의 정확도.** reference margin과 비교합니다(Phase C F9의 선행 단계).
4. **Ouro 장문맥 bf16 floor.** ctx ≥ 2048 표본이 13–17문제뿐이라 표본을 늘립니다.

## 7. 연구자 검토가 필요한 결정

1. **Phase B 시작 여부와 범위.** 위 1–2를 우선할지 결정이 필요합니다.
2. **Dory 크기 척도.** non-massive를 Phase B 이후의 primary 척도로 고정할지 결정이 필요합니다(이번 결과는 이를 지지).
3. **Huginn의 출력 측정 위치.** 초중반 anchor 효과가 floor 아래이므로, Phase B 출력 평가를 후반 anchor(≥16)로 한정할지 결정이 필요합니다.
4. **F8 방향 특징 확장.** 학습형 방향 특징을 연구할지, "크기 × margin × 모델별 방향 배수"로 단순화할지 결정이 필요합니다.
5. **push 여부.** F0와 Phase A 커밋은 branch에만 있고 push하지 않았습니다.

## 8. 실패와 수정 내역

- Phase A 큐: 27/27 rc=0, 재시도 0회입니다.
- 분석 스크립트 수정 내역은 다음과 같습니다.
  - validation dict의 `len(int)` TypeError를 수정했습니다.
  - F8 명세의 rank reversal 정량화가 처음에 빠져 있었습니다. 추가한 뒤 4개 모델을 다시 집계했습니다. 다른 수치는 bootstrap 난수 순서 차이로 소수점 넷째 자리에서만 달라졌습니다.
- precision audit 첫 구현에서 fp32 보조 입력을 bf16 모델에 넣을 때 dtype mismatch가 있었습니다. cast(`c16`)를 추가했고, 본 실행 전 pilot에서 수정했습니다.
- 분석 중 kubectl 전송이 끊겨 결과 JSON 하나가 잘렸습니다. 재전송한 뒤 JSON parse로 검증했습니다(로컬 복사본 문제이며 저장소 파일과는 무관).
