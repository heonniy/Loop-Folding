# policy-v1 — Recovery 분석과 reachable oracle (P3, H3 · H4 · H5 일부)

출처는 `results/policy_v1/P3/{model}_p3.json`이고 `analysis/policy_v1_p3.py`가 만든다.

- Probe 데이터는 fit role (P3a/P3a2 probes, P3i injection)에서 나왔다.
- Huginn: 288k probe states, 31k cross-window branches.
- Ouro / Dory: 31–35k states.

각 probe는 실제로 방문한 (on-policy) 상태에서 분기한다. 그 상태에서 "지금 S를 commit하고 driver schedule로 끝까지 진행"을 실제로 실행하고, 최종 KL을 label로 쓴다. 이것이 drv label이다.

Oracle 정보와 target token은 label에만 썼다. Online feature에는 넣지 않았다.

## 1. Boundary error만으로는 손상을 설명하지 못한다 (H3)

Spearman 상관이다 (pooled).

| model | boundary err ~ final KL | depth ~ final KL | observable ld feature ~ boundary err |
|---|---:|---:|---:|
| Huginn | 0.10 | 0.63 | 0.54 |
| Ouro14t | 0.73 | 0.42 | 0.69 |
| Ouro26t | 0.71 | 0.42 | 0.68 |
| Dory | 0.72 | 0.43 | 0.67 |

- **Huginn:** pooled 상관은 0.10이다. 같은 committed depth 안에서는 0.3–0.45로 올라간다 (within-depth Spearman, JSON의 `within_depth_spearman_vs_final_kl`).
- **반례:** small_err_high_damage 2031 / 319k (Huginn)이다. 반대 방향 (큰 오차인데 손상이 작은 경우)은 0이다. Ouro와 Dory는 반례가 0이다.
- **결론:** Huginn에서는 "잔차 크기 하나로 멈춘다"는 규칙이 원리적으로 부족하다. Depth가 손상의 1차 설명변수다. D=4인 Ouro와 Dory에서는 boundary error가 이미 좋은 설명변수다.

## 2. Recovery gain은 남은 depth에 따라 지수적으로 커진다 (H4)

Controlled injection (P3i)의 결과다.

- 방법: 실제 상태의 committed boundary에 같은 norm (eps 0.03)의 섭동을 넣고, 남은 F를 실제로 실행했다.
- **Huginn:** KL/err² 비가 depth 1–12에서 1.4e-4–2.1e-4이다. 이후 24에서 4.8e-3, 28에서 4.3e-2, 31에서 0.20으로 커진다 (약 1400×). 앞쪽 오차는 회복되고 끝쪽 오차는 회복되지 않는다.
- **Ouro14t / 26t:** depth 1→3에서 0.078→0.26 / 0.12→0.50이다.
- **Dory:** 0.026→0.85이다.
- eps에 대한 비단조 위반도 관찰됐다: Huginn 273/18k, Ouro14t 9/12k, Dory 81/6.9k. 그래서 "오차와 손상이 단조"라고 가정하면 안 된다.

## 3. Risk 모델 — depth+norm 이상의 예측력이 있다 (H4)

- 모델: log10(final KL) 회귀. Feature는 observable뿐이다 (update/residual norm, prefix/max/boundary, depth, 남은 depth, round, W/K/S).
- 평가: 5-fold doc-group CV.

| model / method | label | CV Spearman | CV MSE full | depth only | norm only | norm+depth |
|---|---|---:|---:|---:|---:|---:|
| Huginn jac | native completion | 0.72 | 0.82 | 1.28 | 1.94 | 1.26 |
| Huginn jac | driver continuation | 0.73 | 1.40 | 3.09 | 3.11 | 3.07 |
| Ouro14t ret_a | native | 0.71 | 1.02 | 3.86 | 3.91 | 3.54 |
| Ouro14t ret_a | driver | 0.65 | 2.55 | 4.43 | 4.82 | 4.14 |
| Dory rw | native | 0.62 | 0.73 | 1.42 | 1.42 | 1.30 |
| Dory rw | driver | 0.58 | 1.53 | 1.89 | 2.15 | 1.80 |

- 전체 feature 모델의 MSE는 depth+norm 모델보다 모든 모델에서 낮다.
- 특히 drv label (실제 continuation 회복을 반영)에서는 MSE가 절반 이하로 떨어진다 (Huginn 3.07→1.40).
- 즉 recovery-aware profiling은 예측력을 더한다. 이 결과가 T5 (native label)와 T6/T7 (drv label) policy의 근거다.
- 동결: fit role 데이터로 01:50 (Huginn / Ouro14t)과 03:05 (Ouro26t / Dory)에 계수를 동결했다 (`configs/policy_v1_fitted/*_frozen*.json`).

## 4. Oracle headroom (H5)

### O-reachable, one-step (Huginn, w8K4 driver)

방문한 상태에서 "한 번 더 round" vs "지금 commit"을 실제로 분기했다. 아래는 target KL을 만족하는 가장 싼 경로를 고른 경우의 절감이다. 매몰 비용 포함, 147 positions.

| target KL | 1e-5 | 1e-4 | 1e-3 |
|---|---:|---:|---:|
| jac | 2.0% | 5.4% | 16.6% |
| bro | 1.1% | 7.1% | 16.7% |

E1 driver는 feasible 비율이 낮다 (target 1e-3에서 64/147). 그래서 oracle 비교가 성립하지 않는다 (saving 음수).

### O-menu (exact-prefix, 같은 메뉴 hindsight, `P4 omenu_rounds`)

| 모델 / panel | KL≤1e-3 | KL≤1e-4 |
|---|---|---|
| Huginn nat (jac) | 11.5 rounds vs best static 16 / mixture hull 15.1 | 16.0 vs 24 / 23.4 |
| Ouro14t nat (ret) | 3.58 vs 4 / 3.94 | — |
| Dory nat (rw) | 1.68 vs 2 / 1.96 | — |

- Mixture hull은 두 static을 token 단위로 섞은 비용-품질 하한이다.
- Online policy가 메울 수 있는 gap은 hull − O-menu다. 회수율은 `findings/policy_v1_tolerance.md`에 있다.
- O-menu는 독립적인 exact-prefix 궤적을 합친 hindsight 값이다. Causal이 아니다.

## 5. 한계

- O-reachable은 one-step 분기만 했다. Multi-step reachable oracle (후속 action까지 최적화)은 시간 때문에 실행하지 않았다.
- Huginn의 future 4/16/64-token 영향은 own-cache replay (P1 / P5)로만 본다. Probe 단위의 장기 영향 측정은 하지 않았다.
- Huginn P3a는 원래 per-candidate continuation이라 너무 느렸다 (>17 min/doc). 그래서 `run_static_batch`로 lock-step 배치화했다 (unit test로 동일성 확인). 이후 범위를 12 docs × 2 positions로 줄였다 (P3a2).
