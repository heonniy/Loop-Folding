# C1-A — Native recurrent trajectory geometry (E1-1 … E1-5) 판정

데이터: discovery 543문항/모델, 문항당 최대 128 decode 위치(prompt-end, 초/중/후반, 정답 span), 자기 greedy 생성(d_ref)을
exact full-depth prefix KV로 teacher-forcing하여 h_0…h_D 전부 수집(bf16 저장, fp32 계산). Ouro-1.4B 69,403 / Dory 69,504 /
Huginn 63,958 / Ouro-2.6B 69,504 토큰. 그림: `figures/c1a_geometry.png`, 수치: `results/category1/geometry/*.json`.

**측정상 주의 (Dory)**: Dory 상태 에너지의 ~96%가 두 좌표(1239, 1939: massive activation)에 몰려 있어 raw ‖Δ‖/‖h‖와 PCA가
왜곡된다(raw에서는 k=1 PCA가 update 분산의 81%를 "설명" — 인공물). 이하 Dory 수치는 해당 좌표를 0으로 마스킹한 결과.
Ouro/Huginn에는 지배적 좌표가 없다(Ouro-2.6B 1.1–1.4% 좌표 2개, Ouro-1.4B probe 기준 1.1–1.7% 좌표 3개 — 마스킹 전후 차이 <2%).

## 모델별 요약

| | Ouro-1.4B (D=4) | Ouro-2.6B (D=4) | Dory (D=4, masked) | Huginn (D=32) |
|---|---|---|---|---|
| 상대 update 중앙값 ‖Δ_i‖/‖h_i‖ | 45 (embed→h1), 0.51, 0.30, **0.17** | 56, 0.50, 0.25, **0.12** | 1.23, 0.11, 0.032, **0.021** | 1.82 → 0.55(i4) → 0.12(i12) → 0.035(i20) → **0.016**(i31) |
| 수렴 형태 | 단조 감소 94%, **D에서 미수렴** | 단조 96%, 1.4B보다 빠름 | 빠른 수렴(단조 92%) | 긴 과도구간 후 기하감소, plateau ≈1.5% |
| lag-1 cos(Δ_i, Δ_{i+1}) 중앙값 | −0.10, **+0.22, +0.41** (후반 정렬) | −0.15, **+0.46, +0.46** | −0.03, +0.11, −0.02 (≈직교) | −0.37(초반) → +0.25(중반) → −0.16(후반) **진동** |
| 경로 straightness (h_1→h_D) | 0.72 | 0.81 | 0.72 | **0.21** (크게 휘어짐) |
| per-token update effective rank | 1.67 | 1.41 | 1.42 | **4.9** |
| pooled update subspace k=512 (fit→eval) | 64% (random 25%) | 65% (random 25%) | 54% (random 20%) | 58% (random 9.7%) |
| readout top-1 = D 참조 | 0.88 @1, 0.95 @2, 0.98 @3 | 0.91 @1, 0.97 @2, 0.99 @3 | 0.94 @1, 0.98 @2 | 0.56 @1, 0.84 @4, 0.93 @8, 0.98 @16 |
| readout KL(ref‖i) 중앙값 | 6e-3 @1, 6e-4 @2 | 3e-3 @1, 3e-4 @2 | 2e-3 @1, 2e-4 @2 | 0.94 @1, 0.06 @4, 3e-3 @8 |

## 견고한 패턴

1. **hidden은 계속 움직이지만 readout은 일찍 굳는다.** Ouro-1.4B는 마지막 update도 ‖h‖의 17%인데, boundary 2에서 이미
   top-1 95%, KL 6e-4. Huginn도 i=8 이후 hidden은 3–6%씩 움직이지만 KL은 1e-3 미만. → 출력 기준 수렴과 hidden 수렴이
   분리되어 있으며, folding의 오차 허용은 hidden 거리보다 output 거리로 정의해야 할 가능성이 높다 (C1-D에서 검증).
2. **모델마다 동역학이 질적으로 다르다** — 공통 "early/middle/late" 체제를 강요할 수 없다.
   - Ouro: 큰 첫 step 이후 update 방향이 점점 정렬(1.4B +0.41, 2.6B +0.46) → 마지막 몇 loop는 "같은 방향으로 계속 가는" 모양.
     같은 체크포인트 계열에서 2.6B가 더 곧고(straightness 0.81 vs 0.72) 더 빨리 수렴(마지막 update 12% vs 17%).
   - Dory: 첫 recurrent step 이후 update가 급감하고 서로 거의 직교(turn ≈ 90°) → 작은 무작위 보정에 가까움.
   - Huginn: 휘어진 경로(straightness 0.21), lag-1 cos 부호가 깊이에 따라 −→+→− 로 바뀌는 진동, lag≥2 거의 0.
3. **update는 무작위 부분공간보다 훨씬 집중되어 있지만 저차원은 아니다.** k=512로도 held-out 문항 update 분산의 54–64%만
   설명. 상태 PCA(state subspace)는 update를 update PCA보다 덜 설명한다(특히 Huginn 33% vs 58%).
4. **토큰·과제 층별 차이는 작다.** region/dataset/정오답 층 사이 중간 update·readout 일치도 차이는 대부분 수 %.
   예외: 숫자 토큰은 update가 더 크지만(Dory 2.1x, Ouro 1.4x) readout 일치도는 오히려 높다; Huginn prompt-end 토큰은
   중간 깊이 readout 일치도가 0.79로 낮다(첫 생성 토큰이 가장 늦게 결정).

## 반례 조사

- **late growth (마지막 update > 중간 update)**: Huginn 0.6%, Ouro-1.4B 2.7%, Ouro-2.6B 1.6%, Dory 7.0% 토큰.
  - Huginn: 84%가 10개 문항에 집중 — 모두 반복 루프("000…", "+ 1 + 1 …")로 3584 토큰 상한에 잘린 생성. 해당 토큰의
    readout 변화(KL_prev)는 ≈0 → **출력이 고정된 상태에서 hidden만 limit-cycle처럼 맴도는** 경우. degenerate 생성 탐지
    없이 hidden 거리만 보는 수렴 판정은 이런 토큰에서 "미수렴"으로 오판한다.
  - Ouro/Dory: 문항 전반에 퍼져 있고(509/455/539 of 543 문항), 숫자·정답 토큰과 prompt-end에서 2–5배 많다. 이 토큰들의
    참조 margin은 오히려 높다(Ouro-1.4B 11.4 vs 7.3, 2.6B 12.5 vs 7.5) → 늦은 update 증가가 "불확실성"이 아니라 확신 있는 토큰에서의 재조정.
- **Huginn MATH500 d16 > d32**(E0-1)와 연결: d32 생성은 반복 루프가 더 많다. 깊이 증가가 출력 품질을 해치는 경로가 존재.

## 함의 (C1-B 이후 검증할 가설)

- **Predictor**: Ouro는 후반 update 정렬 → 선형/모멘텀 외삽이 constant보다 나을 수 있다(검증 필요). Dory는 직교 update →
  constant가 최선일 것. Huginn은 lag-1 진동 → 1차 외삽은 초반·후반에서 오히려 해롭고, 2-step 평균류가 유리할 수 있다.
  (Huginn pilot에서 이미 constant가 linear/geom/second를 모두 이김 — 최종 판정은 C1-B.)
- **Window/Stride**: Ouro/Dory는 D=4라 W ≤ 4; readout은 boundary 2에서 대부분 확정 → "readout 안정"을 stride 신호로 쓰는
  설계 여지. Huginn은 i ≲ 8 구간이 출력에 결정적이고 그 이후는 작은 보정 → 앞부분은 순차, 뒷부분을 넓은 window로 묶는
  비균일 window가 자연스럽다.
- **Corrector**: hidden 거리 기반 수렴 판정은 반복 루프·late growth 토큰에서 오판 → output 기반 신호 병행 필요.
- **부분공간 predictor**: pooled 부분공간은 update의 절반 정도만 담음 → 저차원 projection predictor의 상한이 낮다.
