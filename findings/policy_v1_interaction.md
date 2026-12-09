# policy-v1 — Corrector × W/K/S 상호작용 (P2, H2)

모든 수치는 dev role의 exact-prefix 측정이다 (`results/policy_v1/P4/{model}_p4_dev.json`, `cells` · `corrector_K_vs_jac_K1`). 각 셀은 같은 prefix와 같은 cache map에서 1-step KL(native‖approx)이다. Corrector 계수는 CORROP-v3/v4/v5의 동결본을 그대로 썼고, 새로 맞추지 않았다.

- Huginn: 16 docs × 4 positions/panel.
- Ouro / Dory: 24–32 docs/panel.

Own-cache 결과는 `findings/policy_v1_ppl.md`에 있다.

## 1. Huginn (D=32): corrector는 rounds를 줄이지 못한다

nat_nat panel의 KL이다. 같은 W/K/S와 같은 rounds에서 corrector만 바꿨다.

| static | rounds | bro_msec_0_m4 | jac | w5it1 adapter |
|---|---:|---:|---:|---:|
| E1 (16:1/8:2/4:2/4:3) | 8 | 1.9e-2 | 1.9e-2 | 1.9e-2 |
| w8K3 | 12 | 3.0e-3 | 3.4e-3 | 3.1e-3 |
| w8K4 | 16 | 5.5e-4 | 7.1e-4 | 6.9e-4 |
| w4K2 | 16 | 5.4e-4 | 4.9e-4 | 4.9e-4 |
| w8K6 | 24 | 2.2e-5 | 7.8e-5 | 7.7e-5 |
| w8K3S4 | 24 | 5.4e-5 | 9.7e-5 | 4.3e-5 |

- Corrector 효과가 보이는 곳은 거의 수렴한 영역뿐이다 (w8K6에서 bro가 3.5× 낮다). 품질이 실제로 문제가 되는 8–12 rounds에서는 세 operator 모두 같다.
- **corrector @K vs Jacobi @K+1:** Huginn의 모든 W8 조합 (K=1…5, 두 panel)에서 corrector@K는 KL 기준으로 Jacobi@K+1을 이기지 못했다. dNLL 기준 승리는 일부 있지만 부호가 일정하지 않다.
- **결론:** Huginn에서 같은 품질에서 round를 아끼는 효과는 없다. Stride S 이득도 없다: S=4 tail (w8K3S4)은 operator와 관계없이 같은 경향을 보였다.
- **비용:** 실제 BF16 H200 B1 ctx512에서 w8K4가 jac 31.2 ms, bro 40.4 ms (+29%), adapter 39.1 ms다 (`results/policy_v1/P5/bench_huginn_512_2048.json`).
- **Broyden 판정:** 같은 rounds에서 품질은 같고 비용은 더 크다. 그래서 Huginn finalist로는 Broyden을 jac와 함께 대조군으로만 남겼다.

## 2. Ouro (D=4): corrector는 큰 window를 살리지만 최적 static은 못 바꾼다

Ouro14t nat_nat panel의 KL이다. Ouro26t도 같은 패턴이다.

| static | rounds | bro | jac | v3 ret_a | v3 rw |
|---|---:|---:|---:|---:|---:|
| w4K2 (full window) | 2 | 1.7 | 1.7 | 0.14 | 0.43 |
| s13_11 | 2 | 9.6e-2 | 9.6e-2 | 9.6e-2 | 9.5e-2 |
| w4K3 | 3 | 1.3 | 1.5 | 3.0e-2 | 2.6e-2 |
| s13_12 (protect first) | 3 | 2.5e-2 | 2.4e-2 | 1.8e-2 | 1.7e-2 |
| s13_13 | 4 | ≈0 | ≈0 | ≈0 | ≈0 |

- **corrector @K vs Jacobi @K+1 (W4):** ret_a@K2이 jac@K3을 KL 0.14 vs 1.5로 이긴다. 세 panel 모두 그렇다. rw도 이긴다. Broyden은 jac와 같거나 더 나쁘다.
- 즉 corrector가 "safe window"를 크게 넓힌다는 H2의 강한 형태가 Ouro에서는 성립한다.
- 하지만 이 이득은 protect-first schedule (s13_12)이 이미 얻는 것보다 작다. 3-round 예산에서 최선은 여전히 s13_12다 (ret 1.8e-2 vs w4K3+ret 3.0e-2).
- 그 결과 같은 3 rounds에서 corrector가 jac 대비 KL을 25–30% 낮추는 정도가 실익이다. Rounds 자체를 줄이지는 못한다.
- **Driver end KL (P3, 실제 continuation 끝):**

  | | jac | ret | rw |
  |---|---:|---:|---:|
  | Ouro14t s13_12 | 8.4e-3 | 5.4e-3 | 4.7e-3 |
  | Ouro26t s13_12 | 5.3e-3 | 3.7e-3 | 3.5e-3 |

## 3. Dory (D=4): jac = rw, scalar 0.5는 폐기

- s13_12 KL: jac 1.2e-4, rw 1.2e-4, s0.5 4.4e-3. w4K2: jac 5.9e-4, rw 5.7e-4, s0.5 3.4.
- Scalar 0.5는 large-window에서 발산한다 (P3 driver end KL 3.3–4.7). 그래서 P4b부터 제외했다. 계획의 "명백한 실패 후보에 자원 낭비 금지" 원칙에 따른 것이다.
- Dory는 w4K2, s31_11 (2 rounds)만으로 KL ~6e-4에 도달한다. Corrector 선택은 무의미하다.

## 4. H2 판정

- **Huginn:** 지지되지 않는다. Corrector는 거의 수렴한 영역에서만 KL을 낮춘다. 같은 품질에서 round/S 이득이 없고, 실제 비용은 더 든다.
- **Ouro:** 부분 지지. Corrector@K가 Jacobi@K+1을 크게 이기고 safe window를 넓힌다. 다만 최적 static (protect-first s13_12)의 rounds는 바꾸지 못한다. 이득은 같은 rounds에서의 품질 25–30%이고, 실제 비용 증가는 ≤3%다 (B1 ctx2048 ret 23.2 vs jac 22.7 ms).
- **Dory:** 해당 없음. Jacobi로 충분하다.
- **Operator 순위 반전:** W4 full window에서는 ret > rw이고 (Ouro14t 0.14 vs 0.43), protect-first s13_12에서는 rw ≥ ret이다. W/S에 따라 순위가 바뀐다는 경쟁 가설도 맞다.

Depth skipping과의 비교는 corrector 성공 조건이 아니다. 별도 비교는 `findings/policy_v1_system.md` §4에 있다.
