# LF V6 — Ouro corrector: 2-round로 4-loop 효과를 보존할 수 있는가

상태: dev 결과(2026-12-22). O4(건너뛸 loop 선택) 완료(§4.6).

## 1. 질문

V5의 Ouro 2-round executor `c`와 V2의 3-round corrector(ret/h2)를 출발점으로 다음을 확인한다.
1. 방향 인지 corrector로 2-round에서 4-loop 품질을 회복할 수 있는가?
2. 없다면 실제로 측정한 비용-품질 frontier에서 Ouro의 최선은 무엇인가?

`c`는 다음 순서로 실행된다.
- R1: h1 = F0(h0).
- R2: h2 = F1(h1). y3와 y4에는 모두 F3(h1)을 쓴다.

## 2. 근거

`lf_v6_ouro_direction_recovery.md`의 결론은 다음과 같다. Ouro의 남은 loop는 궤적 방향 오차를 강하게 지우고(0.11–0.18), 다른 방향은 지우지 못한다(0.6–1.4). 2-round에서 남는 질문은 "최종 업데이트 자체를 관측 가능한 정보로 맞출 수 있는가"이다.

## 3. 통제

- 모든 arm은 같은 문서와 같은 own-history에서 짝지었다.
- **변위 sweep(O2s):**
  - or_α: 실제 R2 입력을 정확한 h2 쪽으로 α만큼 이동한다(α=1이 c, α=0이 seq).
  - on / ot / oc: 같은 크기를 무작위, 접선, 교정 방향으로 이동한다.
- **post-R2 span:** 최종 오차를 7개 관측 방향 span에 사영한다.
  - 7개 방향: R1/R2 변위, 잔차, secant, 이전 토큰 변위.
  - 사영 방식은 토큰별 oracle 계수와 전역 계수 두 가지이다.
- **skipped-step 예측 가능성(o3_step):** 건너뛴 4번째 step s4 = h4 − h3이 이전 step s3로 예측되는가.
- **학습 predictor:** `lf_v6_training_gate.md`.
- **timing:** exclusive H200, B1–32, ctx 512/2048/4096.

## 4. 결과

### 4.1 2-round 입력 변위의 민감도 (O2s, 1.4B nat, dev, KL)

| arm | KL |
|---|---|
| or0 (=seq 입력) | 1.24e-2 |
| or0.1 | 1.47e-2 |
| or0.25 | 2.53e-2 |
| or0.5 | 4.71e-2 |
| or0.75 | 6.97e-2 |
| or1 (=c) | 0.156 |
| 같은 크기 0.25, 무작위(on) / 접선(ot) / 교정(oc) | 7.37e-2 / 7.30e-2 / 0.452 |

- 2.6B: or1 7.54e-2 → or0.5 2.70e-2. sol도 순서가 같다.
- **해석:** R2 입력 오차를 절반으로 줄이면 KL이 1/3로 줄어든다. 그러나 같은 크기라도 방향이 맞지 않으면(on/ot) 이득은 거의 4배 작고, 잘못된 방향(oc)은 c보다 나쁘다. 따라서 corrector는 크기가 아니라 방향을 맞혀야 한다.

### 4.2 관측 가능한 방향으로 최종 오차를 설명할 수 있는가 (o2_post)

- 최종 오차 x4 − y4와 7개 관측 방향의 |cos|는 0.07–0.18이다.
- 토큰별 oracle 계수로 span에 사영해도 오차가 4–7%만 줄어든다. 전역 계수로는 1.00–1.01(이득 없음)이다.

### 4.3 건너뛴 step이 예측 가능한가 (o3_step)

| 측정 | 값 |
|---|---|
| cos(s4, s3) | −0.07 ~ 0.06 |
| ‖s4‖/‖s3‖ | 0.27–0.36 |
| s3 기반 토큰별 oracle 1-계수 예측의 잔차 | 0.98 |
| 전역 계수 잔차 | 1.0 |
| 반지름 방향만 쓴 잔차 | 0.995 |

- Ouro의 연속 step은 거의 직교한다. 외삽, secant, Anderson 계열 보정은 원리적으로 이득이 없다.

### 4.4 학습 predictor (Training Gate) — 실패

- paired KL ratio vs c: 1.4B nat 1.17–1.18, 2.6B nat 1.47–1.51, sol 0.95–1.05.
- 선형 대조군(depth 0)이 MLP와 같다.
- 배포 시 분포 이동이 없다(자기 history에서의 오차 = offline 오차). 그래서 실패 원인은 정보 부족이며, 모델 용량이나 분포 이동이 아니다.
- 상세는 `lf_v6_training_gate.md`에 있다.

### 4.5 측정 frontier (dev KL × exclusive timing, ctx 2048)

| 방법 | round(live) | 1.4B nat KL | B1 ms | B8 ms | B32 ms | 2.6B nat KL | 2.6B B1 ms | 2.6B B32 ms |
|---|---|---|---|---|---|---|---|---|
| native 4-loop | 4 | 0 | 25.80 | 46.82 | 119.88 | 0 | 55.43 | 239.46 |
| fullt (seq, full KV) | 4 | **7.6e-4** | 15.92 | 21.18 | 32.45 | **7.4e-4** | 31.61 | 64.48 |
| seq (P3 map) | 4 | 1.12e-2 | 15.90 | 21.21 | 32.42 | 1.06e-2 | 31.59 | 64.40 |
| s13_12 + ret (V2, P3 map) | 3 (live 5) | 2.69e-2 | 19.85 | 26.45 | 40.38 | 2.11e-2 | 39.40 | 80.43 |
| path013 (loop 2 생략) | 3 | 2.58e-2 | 11.94 | 15.92 | 24.35 | 1.80e-2 | 23.69 | 48.60 |
| d4c (V5 2-round `c`) | 2 (live 4) | 0.147 | 9.07 | 12.26 | 20.09 | 7.83e-2 | 17.90 | 39.92 |
| path03 (loop 1,2 생략) | 2 | 0.150 | 8.01 | 10.67 | 16.25 | 8.04e-2 | 15.87 | 32.28 |

- sol: 1.4B fullt 4.5e-4, path013 8.7e-3, d4c 3.5e-2, path03 3.9e-2. 2.6B fullt 4.1e-4, path013 4.9e-3, d4c 2.2e-2, path03 2.4e-2.
- **V2 s13_12(ret)은 측정 frontier에서 지배된다.**
  - 3-round이지만 overlap window 때문에 live slot이 5개이다.
  - 그래서 seq/fullt보다 25% 느리고, 품질은 fullt보다 35배 나쁘다.
  - V2의 "F=3" 이득은 F(=loop 평가 수)로 센 것이며, 이 engine의 측정 latency로 옮겨지지 않는다.
- **V5 2-round `c`(d4c)도 지배된다.**
  - path03보다 13–24% 느리다.
  - KL은 1.4B nat에서 2% 낮다(0.147 대 0.150). sol에서 9%, 2.6B에서 3–8% 낮다.
  - 같은 ms의 frontier로 보간하면 KL ratio는 1.36–2.25이다.
- **fullt와 seq의 측정 latency는 같다(차이 ≤0.3%).** 이 engine에서 P3 map은 KV 메모리만 25% 줄이고 시간은 줄이지 않는다. 품질 비용은 15배이다(7.6e-4 → 1.12e-2).

### 4.6 건너뛸 loop의 선택 (O4)

dev 48, KL(native ‖ arm). 3-loop와 2-loop는 각각 live loop 수가 같으므로 latency가 같다.

| path | 14t nat | 14t sol | 26t nat | 26t sol |
|---|---|---|---|---|
| path013 | 2.58e-2 | 8.71e-3 | 1.80e-2 | 4.88e-3 |
| path023 | 2.57e-2 | 1.02e-2 | 1.94e-2 | 7.41e-3 |
| path012 | 3.47e-2 | 1.07e-2 | 2.56e-2 | 4.85e-3 |
| path123 | 0.999 | 0.237 | 0.273 | 8.67e-2 |
| path03 | 0.150 | 3.88e-2 | 8.04e-2 | 2.37e-2 |
| path02 | 0.218 | 4.02e-2 | 0.120 | 2.33e-2 |
| path01 | 0.302 | 6.36e-2 | 0.177 | 2.57e-2 |
| path13 | 1.37 | 0.337 | 0.380 | 0.121 |

- **loop 0을 빼면 실패한다.** path123은 path013보다 10–40배, path13은 path03보다 2.5–9배 나쁘다. loop 0은 embedding을 recurrent 공간으로 옮기는 단계이고 대체할 수 없다.
- **마지막 loop(3)를 빼면 손해이다.** 2-loop에서 path03 < path02 < path01. 3-loop에서 path012는 nat에서 path013보다 35–42% 나쁘다(sol은 비슷).
- **가운데 loop의 선택은 거의 상관없다.** path013과 path023은 nat에서 같고(±8%), sol에서 path013이 15–50% 낫다.
- 따라서 3-loop는 path013, 2-loop는 path03을 유지한다. 이미 S0 frontier의 선택과 같다.

## 5. 해석

1. **2-round에서 4-loop 효과를 잃는 이유는 정보 장벽이다.** 근거는 다음과 같다.
   - (a) 최종 오차는 관측 가능한 방향과 직교한다.
   - (b) 건너뛴 step은 이전 step과 직교하고 크기만 0.3배이다.
   - (c) 학습 predictor도 offline과 배포에서 똑같이 실패한다.
   - (d) 방향을 맞히지 못하면 같은 크기의 보정도 이득이 거의 없다.
   - F를 한 번 더 평가하지 않고는 빠진 정보를 얻을 수 없다.
2. **V2 corrector의 성공은 실제이지만 국소적이다.**
   - ret은 3-round 안에서 오차를 회복 가능한 방향(궤적 접선)에 둔다. 그 결과 jac 대비 KL이 33% 줄어든다(4.03e-2 → 2.69e-2).
   - 그러나 window overlap이 만든 추가 live slot 때문에 이 3-round는 4-loop 순차 실행보다 느리다.
3. **Ouro의 실제 측정 frontier는 단순한 depth path이다.** 순서는 path03 → path013 → fullt → native이다. corrector가 들어갈 자리는 path013(3 loop)과 fullt(4 loop) 사이 하나뿐이다. 이 구간에서 정확한 4번째 loop를 대신할 정보는 앞의 분석이 보여주듯 존재하지 않는다.

## 6. Method 함의

- **Ouro V6 method:**
  - 품질 우선: "fullt" 4-loop 순차 실행과 full KV.
    - 측정 latency 1.6–3.7×. B1에서 1.6×, B32에서 3.7×(1.4B)이다.
    - KL은 7.6e-4이다.
    - full KV는 V2/V5의 P3 map 대비 KV 메모리를 1/3 더 쓴다. 그 대가로 KL이 15배 낮아진다.
  - 속도 우선: path013(3 loop). latency 2.2–4.9×, KL 2.6e-2.
- 2-round corrector와 V2 window corrector는 Method에서 뺀다. 둘 다 측정 frontier 밖이다.
- KV 메모리가 제약일 때(긴 ctx, 큰 B) P3 map의 KV 오차를 줄이는 문제는 `lf_v6_ouro_kv.md`에서 다룬다.

## 7. 미해결

- O4로 path 선택은 path013/path03으로 확정했다.

## 8. Test (동결 후, test 96문서 × nat/sol, paired CI)

| 비교 | 14t nat | 14t sol | 26t nat | 26t sol |
|---|---|---|---|---|
| path023 / path013 | 1.045 [1.016, 1.076] | 1.180 [1.113, 1.258] | 1.126 [1.078, 1.180] | 1.376 [1.270, 1.490] |
| s13_12 ret / s13_12 jac | **0.691** [0.677, 0.704] | **0.669** [0.640, 0.704] | **0.577** [0.557, 0.597] | **0.506** [0.471, 0.542] |
| s13_12 ret / path013 | 1.006 [0.964, 1.048] | 1.119 [1.005, 1.250] | 1.060 [0.994, 1.131] | 1.223 [1.123, 1.325] |
| fullt / seq(P3) | 0.067 [0.062, 0.071] | 0.084 [0.072, 0.099] | 0.075 [0.067, 0.084] | 0.092 [0.084, 0.102] |

- **path013이 path023보다 일관되게 낫다(test).** dev에서 nat은 비슷했지만 test에서는 4개 칸 모두 유의하다. 2번째 loop를 남기는 쪽이 낫다.
- **V2 방향 corrector(ret)의 효과는 재현된다.** 같은 schedule의 Jacobi 대비 31–49% KL 감소. 2.6B에서 더 크다.
- 그러나 ret를 쓴 3-round window(s13_12)는 path013과 KL이 같거나(14t nat) 나쁘고(나머지 6–22%), 측정 latency는 1.6–1.7배이다. 방향 corrector는 실제로 작동하지만, window 구조의 비용을 상쇄하지 못한다.
- full KV 4-loop(fullt)는 P3 map seq보다 KL이 11–15배 낮고 latency는 같다.- 2.6B B32 ctx4096은 모든 4-loop 방법이 OOM이다(141 GB H200). 여기서는 path03과 nat2만 측정됐다.
