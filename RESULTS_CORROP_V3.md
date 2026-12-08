# RESULTS — CORROP-v3: stable geometric correction & depth scheduling (H200×8, 2026-12-08)

계획 `docs/CORROP_V3_STABLE_CORRECTION_H200.md`. 상세: `findings/corrop_v3_mechanism.md` (V1), `findings/corrop_v3_correction.md` (V2),
`findings/corrop_v3_schedule.md` (V3/V4), `findings/corrop_v3_final.md` (V5); 상태·예산·연대기: `RUN_STATUS_CORROP_V3.md`.
최종 수치는 **fresh test** (194문제, finalist 동결 16:09:34 이후 1회 실행), teacher-forced, FP32, exact prefix KV —
별도 표시한 approximate-cache replay와 BF16 제외. **방법론 확정이 아니다** (free-running AR·최종 lock은 별도 검토).

## 핵심 결론 (5)

1. **v2 geometric operator가 Huginn에서 실패한 원인은 두 가지다.** (a) 보정의 regime 혼합: 큰 첫 라운드 보정 (‖d‖/‖x‖ > 1)은
   짝수·비선형 (even/odd ≈ 1, 선형화 오차 10–100, γ_u ≈ −0.5 중 30–40%가 출력 RMSNorm 구면 곡률)이지만, 수렴을 결정하는
   후반 작은 보정은 선형·홀수 (d를 0.1배하면 even/odd 0.08). ‖d‖에 1차인 v2 step 항은 작은 보정을 과보정한다.
   (b) Huginn late depth는 선형이지만 관측 가능한 방향 (d, step u, 잔차, state, 이전 step)으로 설명되는 T가 **≤ 23%**이고,
   32-lane A-form 전파가 lane당 오차를 누적한다 (전파를 2 lane으로 자르면 v2 K8 KL 0.090 → 0.006). v2의 벡터 cos .93은
   잔차 기준이라 이 상한을 가리지 않았다.
2. **Ouro: 선형·홀수 operator가 v2를 안정적으로 대체한다.** test에서 window K2 KL 4.5–6.6배, K3 3–5배 감소 (모두 CI가 0 배제;
   Ouro14t K2 `lin_u` 0.031 vs v2 0.204). schedule 3 rounds (native 4)에서 `s13_12`+`ret_a_lin_urxp` KL 2.3e-3 / 1.5e-3
   (14t / 26t) = 같은 rounds 최선 path의 0.49 / 0.54배, v2의 0.70 / 0.74배. **approximate cache replay에서도 이득 유지**
   (최선 path 대비 0.54 / 0.64배). 단, anchor별 전문가 적합은 Ouro26t에서 드물게 폭주 (공유 `lin_u`·크기구간 `ret_b4`가 안정).
3. **Huginn: operator는 Jacobi와 같고, 이득은 schedule에서 나온다 — 단 exact-prefix에서만 크다.** v3 operator는 v2 발산
   (K8 0.077)을 없애지만 Jacobi 대비 K8 ΔKL ≈ 0. Jacobi W:K:S schedule은 **정확히 깊이 부분집합 path와 동일** (정리 + 실측):
   `E1` (52 evals) = 8-깊이 path, test에서 `suf8` (8 evals) − `E1` ΔKL +9e-5 [−1.8e-4, +4.1e-4]. exact prefix에서 마지막 n 깊이
   (suffix)가 앞 n 깊이보다 20–30배 정확하지만, **각 토큰이 자기 근사 KV를 commit하는 replay에서는 suffix가 9–16배 악화**
   되어 12–16 rounds에서 2배 우위만 남고, 생성 64–128 토큰 구간·20 rounds 이상에서는 native-prefix가 같거나 낫다.
4. **관측 가능한 adaptive policy의 이득은 작고 AR에서 깨진다.** 잔차 기반 조기 종료는 세 모델 모두 static에 지배됨.
   self-margin cascade (depth-0 출력의 자기 top-1/top-2 margin ≥ θ면 종료)는 Ouro test에서 2.2–2.4 rounds에 KL ≈ B의
   1.1–1.2배였으나, exit 토큰의 깊은 loop KV를 depth-0 KV로 채우는 approximate cache에서는 **KL 50–60배 붕괴**.
   oracle headroom (Ouro ~2.0 rounds, Huginn ~6–7 rounds vs static 3 / 12–14)은 대부분 미회수.
5. **실측 지연 (H200 BF16, core만)**: path는 정확히 D/|path| (Ouro 3-path 1.33×, Huginn suf8 4.0×, Dory p23 2.0×).
   W:K:S lane batch는 공짜가 아니다 — Ouro 최선 품질 `s13_12` (7 evals)는 B=1 1.12–1.19×, B=16에서 native보다 느림 (0.70–0.95×);
   `s112`+operator는 1.08–1.28×에 KL 16% 감소. Huginn `E1` 3.0–3.4× (B=1) → 1.0–1.1× (B=16, ctx 2048), 같은 품질 `suf8` 4.0×.
   BF16 품질 순위는 FP32와 같고 Dory BF16 floor ≈ 5e-4.

## 모델별 요약 표 (fresh test)

| model | 최선 static (rounds) | KL / mismatch | 같은 rounds 최선 path | approx-cache KL (best / path) | core 지연 B1 ctx2048 | v3 operator 이득 |
|---|---|---|---|---|---|---|
| Ouro14t (D=4) | `s13_12` ret_a_lin (3) | 2.3e-3 / 1.8% | `p013` 4.7e-3 | 4.3e-3 / 8.0e-3 | 1.12× (path 1.33×) | 있음 (×0.49) |
| Ouro26t (D=4) | `s13_12` ret_a_lin (3) | 1.5e-3 / 1.0% | `p013` 2.8e-3 | 2.4e-3 / 3.7e-3 | 1.13× (path 1.33×) | 있음 (×0.54) |
| Huginn (D=32) | `suf16` (16) / `suf12` (12) | 8.2e-4 / 1.58e-3 | (path 자체) | 4.5e-3 / 1.4e-2 (nat16 8.5e-3) | 2.0× / 2.67× | 없음 |
| Dory (D=4) | `p23` (2) | 3.2e-4 / 0.2% | (path 자체) | 1.2e-3 | 2.0× | 없음 |

모델별 K 표 (K1/K2/K3, K2/K4/K8), schedule 전체, paired CI: `findings/corrop_v3_final.md` §1–2.

## 계획 §8의 질문에 대한 답

- **두 기법 (operator, schedule)이 같은 모델에서 이득인가?** Ouro만 해당: 3-round schedule (`s13_12`, depth 0 정확 + 3-lane window)에
  v3 operator를 얹을 때 path 대비 KL 절반. Huginn은 schedule만, Dory는 path만.
- **Huginn이 pruned schedule 대비 실제로 나아지는가?** 아니다. operator·Jacobi window 모두 같은 rounds의 path와 같고, path는
  1/6 evals·4× 지연. path 자체의 exact-prefix 우위도 approximate cache에서 대부분 사라진다.
- **Ouro의 작은-depth 이득이 실제 비용 후에도 남는가?** 부분적으로: B=1에서 `s13_12` 1.12–1.19× (KL 2.3e-3) vs path 1.33× (KL 4.7e-3) —
  품질-지연 trade-off이지 지배가 아니다. B ≥ 4·긴 context에서는 window 비용 때문에 `s13_12`의 지연 이득이 사라진다; `s112`+operator
  (1.08–1.28×, KL 4.0e-3)가 더 견고한 중간점.
- **Dory는 zero fallback으로 충분한가?** 그렇다. 2-깊이 path `p23` (2.0×, KL 3e-4, mismatch 0.2%); operator 이득 크기 ~1e-6.

## 함의

- **Predictor**: 첫 loop (Ouro depth 0)는 근사하지 말 것 — 모든 좋은 Ouro schedule이 depth 0을 정확히 계산한다 (0을 빼면 KL > 1).
  Huginn은 constant (init) 예측에서 late depth로 바로 들어가는 suffix가 exact KV에서는 강력하지만, 그 KV가 없으면 이점이 줄어든다.
- **Corrector**: 보정 operator는 **선형·홀수 + 크기 regime 인지**가 기본 형태 (큰-d 첫 라운드만 짝수 step/곡률 항). 쌍별 상대오차
  (모든 보정 동일 가중)로 적합해야 작은 보정 과보정을 피한다. 전파 길이 절단이 긴 window의 안정화 수단. 관측 기저 상한이 낮은 모델
  (Huginn late)에는 저차원 operator로 얻을 것이 없다.
- **Stride / window**: Jacobi window의 병렬 lane은 정확도를 사지 않는다 (path와 동치) — lane은 operator가 있을 때만 의미.
  W:K:S 비용은 evals로 실측 지연에 나타나므로, rounds만으로 speedup을 주장하면 안 된다. **AR 전 필수 검증 = approximate committed
  KV**: exact-prefix 품질은 Ouro 1.3–1.75배, Huginn suffix 9–16배, Dory 12배 낙관적이었다.

## 한계와 다음 단계

- 모든 품질은 teacher-forced; replay는 ≤128 토큰·24–48문제. free-running AR·과제 정확도는 측정하지 않음 (별도 승인 필요).
- BF16 품질 (window runner)과 지연 (grouped engine)은 같은 코드 경로가 아님 (grouped vs sequential 상태차 ≤ 2.6%).
- 실행하지 않은 후보: v3 operator의 LODO 재적합, 학습형 risk policy (logistic/tree), conformal 보정, cascade exit 토큰의 KV
  지연 재계산 정책.
- **가장 강한 다음 단계**: (1) Ouro `s112`/`s13_12`+`ret_b4`·`lin_u` vs native depth 3/4의 소규모 AR pilot (20→100문제, 정확도·TPOT);
  (2) Huginn은 native-prefix reduced depth (`nat20`/`nat24`)와 suffix의 긴 생성 drift 비교 (256–1024 토큰), KV refresh 주기 정책;
  (3) cascade는 exit 토큰의 깊은 KV를 다음 토큰과 함께 지연 계산하는 형태로만 재검토.

## 부록: 음성 결과 (상세는 findings)

| 후보 | 결과 | 원인 |
|---|---|---|
| v2 geom (Huginn) | test K8 KL 0.077 (Jacobi 8.4e-3) | 크기 혼합 과보정 + 32-lane 전파 누적 |
| 학습 없는 scalar 전파 `s0.5` (Huginn) | 발산 | α=0.5의 32-lane 누적 |
| 구면 retraction (Huginn) | 악화 | 큰-d chord에서 접평면 성분 축소 |
| pooled 에너지 적합 | 쌍별 오차 Jacobi보다 나쁨 (1.01–1.21) | 큰 보정이 목적함수 지배 |
| hybrid (gated step 항) | 이득 없음 | 선형 부분이 이미 흡수 |
| DAgger (Ouro14t) | 이득 없음 | on/off-policy 이동이 병목 아님 |
| probe Newton (+base op) | ≈ Jacobi / 발산 | probe FD 방향 부정확 |
| anchor 전문가 (Ouro26t test) | 드문 폭주 (K3 mean 0.078) | 전문가별 데이터 부족 → 과적합 |
| Dory 선형 operator | 불안정 / 무의미 | 전파 신호 없음 (‖T‖/‖d‖ 0.01–0.1) |
| 잔차 기반 조기 종료 | static에 지배 | Ouro 잔차가 수렴 직전까지 큼; Huginn 보간 수준 |
| Huginn/Dory cascade | static보다 비쌈 | restart 비용 (path 재사용 불가) |
| Ouro cascade (approx cache) | KL ×50–60 | exit 토큰의 깊은 loop KV 부재 → depth-0 KV 복사가 오염 |
| Huginn suffix path (approx cache) | ×9–16, 긴 거리에서 nat-r 이하 | late-depth prefix KV가 근사 → drift |
| Ouro Jacobi warm start | 붕괴 (1.39 vs cold 0.016) | 잔여 lane이 depth-0 확정을 무효화 |
