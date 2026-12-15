# CSR V1 — Own-cache rollout reference PPL (CSR4)

> 프로토콜: csr-v1 fresh test 문서(nat = HotpotQA 문맥, sol = GSM8K 정답 풀이), prompt 최대 256 token 을 native 로 prefill 한 뒤 128 token 을 teacher-forced 로 채점. 각 row 는 **자기 committed state 로 자기 per-loop KV 를 쓰고 읽는다**(own cache, full per-loop banks, BF16). 상대 PPL = exp(평균 paired ΔNLL vs native), 95 % CI 는 문서 단위 bootstrap. 같은 static schedule(W/K/S) 에서 corrector 만 바꾼다 → rounds/token 이 같다. 전체 표: `results/csr_v1/tables.md` T5, 그림 Fig7.
> 이것은 AR 생성이 아니다(teacher forcing). AR 실험은 승인 없이 수행하지 않았다.

## 1. 결과 (상대 PPL [95 % CI], 31–32 문서 ≈ 3.3–3.5k token; 전체는 T5)

### Huginn (D=32)
| schedule (rounds/token) | Jacobi | prior (V5 adapter, λ=0.25) | structural | combined | common |
|---|---|---|---|---|---|
| w8K3 (12) | 1.003 [0.996, 1.009] | 1.003 | 3.36 [2.96, 3.80] | 1.1e3 | 4.1e3 |
| w8K2 (8) | 1.062 [1.039, 1.083] | 1.059 | 2.36 | 9.6e3 | 264 |
| w4K2 (16) | 1.002 [0.999, 1.007] | 1.002 | 3.96 | 36.7 | 16.0 |

탐색적 감쇠(wave6, w8K3, 16 문서, 같은 문서 Jacobi 1.006): structural~l0.25 1.007, ~l0.5 1.039, scalar 1.023, random 1.022.
- 같은 rounds 에서 W=8·K=3 (12) 은 native 와 구별되지 않고, K=2 (8) 는 +6 %. W=4·K=2 (16 rounds) 는 1.002. → Huginn 은 **rounds/token 12 에서 PPL 손실 없음**(32 대비 2.7 배 절감, teacher-forced 기준).
- 감쇠 없는 csr arm 은 모든 schedule 에서 붕괴한다(§2).

### Ouro (D=4)
| schedule (rounds/token) | 모델 | Jacobi | prior (ret_a) | common | structural | combined |
|---|---|---|---|---|---|---|
| s13_12 (3) | 1.4B | 1.000 | 1.002 | 1.000 | 1.002 | 1.000 |
| s13_12 (3) | 2.6B | 0.999 | 0.999 | 0.998 | 1.000 | 0.999 |
| s13_11 (2) | 1.4B | 1.076 [1.051, 1.102] | 1.088 | 1.083 | 1.077 | 1.084 |
| s13_11 (2) | 2.6B | 1.027 | 1.029 | 1.026 | 1.025 | 1.025 |
| w4K2 (2) | 1.4B | 9.70 [6.0, 15.2] | **1.13** [1.10, 1.17] | 2.69 | 7.63 | 2.58 |
| w4K2 (2) | 2.6B | 2.96 [2.25, 3.99] | **1.19** [1.15, 1.23] | 2.35 | 3.25 | 2.08 |

탐색적 retraction arm(wave5, 16 문서): w4K2 combined~ret 2.31 / 2.10, s13_12 모두 1.000–1.002.
- **s13_12 (3 rounds)**: corrector 무관, native 와 구별 불가.
- **같은 2 rounds 에서 schedule 선택이 corrector 보다 훨씬 중요**: s13_11 (Jacobi 1.08 / 1.03) ≪ w4K2 (Jacobi 9.7 / 3.0, prior 1.13 / 1.19). s13_11 에서는 어떤 corrector 도 개선하지 못한다.

### Dory (D=4)
| schedule | Jacobi | 모든 arm 범위 |
|---|---|---|
| w4K2 (2) | 0.997 | 0.995–0.997 |
| s13_11 (2) | 0.997 | 0.997–0.998 |
| w4K1 (1) | 1.068 [1.037, 1.105] | 1.067–1.068 |
- corrector 무관. 1 round/token 에서 +7 %, 2 rounds 에서 native.

## 2. 해석
- **같은 rounds/token 에서 corrector 의 PPL 효과는 schedule 에 따라 0 에서 8.6 배까지** 달라진다(Ouro-1.4B w4K2: 9.7 → 1.13). 권장 schedule 에서는 0, 공격적 schedule 에서만 크다.
- Huginn 의 붕괴: 감쇠 없는 A-form 은 lane j 의 교정 d_j 를 다음 lane 의 교정에 전달한다(d_{j+1} = r_{j+1} + A d_j). 32 loop·여러 window·연속 token 의 own-cache 에서 이 전파가 증폭되면 상태가 native 분포를 벗어나고, 그 상태로 기록된 KV 가 다음 token 들을 다시 오염시킨다(KV 보고서 §5.5: 뒤 loop bank K 오차 0.04 → 0.5). window 측정(native anchor, 단일 token)은 이를 보지 못한다(a=24 window: KL 1e-6–4e-4).
- rollout 에서 좋은 operator 와 local/window 에서 좋은 operator 가 다르다. 차이를 만드는 것은 **근사 KV 가 쌓인 own-cache 상태 분포**(KV 보고서)와 **lane 간 교정 전파의 누적**이다.
