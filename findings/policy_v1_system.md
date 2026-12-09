# policy-v1 — 실제 비용 (P5 timing, H7)과 depth skipping 비교

출처는 다음 세 가지다.

- `results/policy_v1/P5/bench_*.json`: 1차. Corrector와 static 조합, 그리고 cost table.
- `results/policy_v1/P5/bench2_*.json`: 동결된 finalist.
- `results/policy_v1/P5/timing_summary.json`: 위 둘의 요약 (`analysis/policy_v1_timing.py`).

측정 조건은 모두 같다.

- 1 H200, 다른 job 없이 격리해서 측정했다. GPU 7을 큐에서 뺐고, compute app이 없는 것을 확인한 뒤 시작했다.
- BF16, decode 1 token당 전체 시간을 쟀다. 포함 범위는 embedding/prelude + body + coda/norm + LM head다.
- n=32, reps=2, warmup 6. 값은 median ms다.

모드는 둘이다.

- static item: CUDA graph와 eager를 둘 다 쟀다.
- policy item: eager만 쟀다. Round마다 host sync가 1회 있고, action은 batch 전체가 공유한다 (batch max 기준).

Policy의 실현 rounds는 benchmark 입력에서 나온 값이다. Replay의 rounds와 다를 수 있다.

## 1. Static: rounds 감소는 작은 batch에서만 latency로 이어진다

**Huginn (D=32), native graph 대비 ms**

| | B1 ctx512 | B4 ctx512 | B16 ctx512 | B1 ctx2048 | B16 ctx2048 | B1 ctx4032 | B4 ctx4032 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 49.1 | 54.3 | 70.3 | 57.3 | 110.5 | 67.3 | 79.7 |
| E1 (8 rounds) | 15.9 | 21.5 | 42.5 | 20.7 | 101.1 | 26.2 | 56.9 |
| w8K3 (12) | 24.0 | 33.1 | 71.4 | 32.3 | 178.7 | — | — |
| w8K4 jac (16) | 31.3 | 43.5 | 94.2 | 42.5 | 236.9 | 56.3 | 128.6 |
| w8K4 bro | 40.4 | 62.2 | 119.8 | 51.5 | 262.5 | 65.4 | 148.3 |
| w8K4 adapter (w5it1) | 39.1 | 52.5 | 108.0 | 50.5 | 250.9 | 64.1 | 138.7 |

B16 ctx4032은 측정 엔진의 full per-loop KV가 OOM이라 생략했다.

- W8 lane을 쓰는 static은 B1에서 native보다 1.5–3× 빠르다.
- B16 ctx2048에서는 w8K3도 native보다 1.6× 느리다. 이 조건에서 native보다 빠른 것은 E1 (8 rounds)뿐이다.
- 결론: lane batching은 decode batch가 작을 때만 공짜다.

**Ouro14t / Ouro26t (D=4, s13_12 = 3 rounds)**

| | Ouro14t B1 ctx512 | B16 ctx2048 | B16 ctx4096 | Ouro26t B1 ctx512 | B16 ctx2048 |
|---|---:|---:|---:|---:|---:|
| native | 18.5 | 60.3 | 100.1 | 36.8 | 120.6 |
| s13_12 ret | 16.2 | 86.7 | 156.1 | 31.6 | 172.2 |
| s13_11 ret (2 rounds) | 10.4 | 50.9 | 90.5 | 20.4 | 101.2 |
| red3 (depth skip 3/4) | 13.9 | 45.3 | 75.1 | 27.8 | 90.4 |

Ouro의 s13_12는 B1에서 12–14% 빠르다. B4 ctx2048 이상에서는 native보다 느려진다.

**Dory (D=4)**

| | B1 ctx512 | B16 ctx4096 |
|---|---:|---:|
| native | 29.5 | 56.1 |
| s13_12 | 24.2 | 47.3 |
| w4K2 | 18.3 | 36.8 |
| s31_11 | 17.7 | 34.1 |

Dory는 모든 B/C에서 static이 native보다 빠르다. Lane 폭이 작고 KV map이 가볍기 때문이다.

## 2. Adaptive policy: 지금 구현으로는 rounds 절감이 latency로 이어지지 않는다 (H7)

**Huginn finalist, B1 ctx512**

| item | 실현 rounds | ms |
|---|---:|---:|
| w8K3 static | 12 | 24.0 (graph) |
| T6_3e-4 | 10 | 38.7 (eager) |
| T6_1e-4 | 11 | 42.3 (eager) |
| T1p_W8_0.1 | 13 | 48.5 (eager) |

B16 ctx2048에서는 T6_3e-4가 175 ms, w8K3가 179 ms로 비슷하다. Native는 110 ms다.

- Policy는 eager 경로에서 round마다 decision을 위해 host sync를 한다. 그 비용은 0.06 ms/round로 작다.
- 진짜 비용은 eager dispatch 자체다. Huginn native만 봐도 eager 96.6 ms vs graph 49.1 ms다.
- 그 결과 ~10–17% rounds 절감은 graph static이 가진 ~2× dispatch 이점을 넘지 못한다.

**Ouro / Dory:** policy eager가 61–131 ms다. Native graph (18–60 ms)와 static보다 2–4× 느리다. Benchmark 입력에서 batch max action이 4 rounds까지 올라가 절감도 없었다 (Dory T1m_0.01은 4 rounds).

**측정하지 않은 대안 (추정만):**

- 대안: round 단위 CUDA graph (W별 graph 재사용) + round마다 host decision.
- Cost table을 근거로 한 추정: Huginn에서 W8 call은 graph 1.82 ms/round (B1 ctx512), sync는 0.06 ms다.
- 이 경우 10.5 rounds policy는 약 21–22 ms가 된다. w8K3 graph 24.0 ms보다 ~10% 빠른 셈이다.
- 다만 측정값이 아닌 추정이므로 H7 판정에 쓰지 않았다.

**Broyden 실제 비용 (사용자 요청 사항):**

- Batched Broyden (msec, A0=0)의 kernel parity를 확인했다: kernel 8e-8, body 1.2e-8.
- Graph static 기준으로 w8K4가 jac 대비 +29% (B1 ctx512), +11% (B16 ctx2048), +16% (B1 ctx4032)다.
- Eager update만 보면 W8에서 1.9 ms/round다 (call 1.8 ms와 같은 수준).
- 품질은 jac와 같다 (`policy_v1_interaction.md`). 따라서 Huginn에서 Broyden은 비용만 늘린다.

## 3. H7 판정

- **지지:** rounds 감소는 lane batching이 효율적인 B1–B4와 짧은 context에서만 latency 감소로 이어진다.
- **Adaptive 구현:** dynamic dispatch (eager + host sync) 때문에 순위가 뒤집힌다. 현재 구현에서 policy는 같은 품질의 graph static보다 느리다.
- **B16:** corrector와 lane 방식 자체가 native보다 느린 regime이 넓다 (Huginn ctx≥512, Ouro ctx≥2048).
- B1 결과를 batch serving으로 외삽하면 안 된다.

## 4. Depth skipping과의 비교 (corrector 성공 조건이 아님, 별도 보고)

Exact-prefix KL이다 (P4 dev, `path` method).

| model / panel | red3 (loops 0,1,2) | p013 (loops 0,1,3) | corrector s13_12 (3 rounds, best method) |
|---|---:|---:|---:|
| Ouro14t nat | 4.9e-2 | 2.3e-2 | 1.7e-2 (rw) |
| Ouro14t gsm_sol | 1.3e-2 | 5.6e-3 | ~3e-3 |
| Ouro26t nat | 2.6e-2 | 1.5e-2 | 8.6e-3 (rw) |
| Dory nat | 4.7e-4 | 2.0e-4 | 1.2e-4 (jac/rw) |
| Dory gsm_gen | 3.5e-4 | 2.3e-5 | 3.3e-5 |

- 같은 3 rounds에서 corrector schedule의 KL은 depth skip보다 1.3–3× 낮다.
- Latency는 반대다. Depth skip이 lane이 없어서 더 싸다 (Ouro14t B16 ctx2048: red3 45 ms vs s13_12 87 ms vs native 60 ms).
- Dory에서는 p013 skip이 이미 KL 2e-5–2e-4다. Loop 하나를 빼도 거의 손상이 없다. 이것은 Dory loop가 수학적으로 중복이 크다는 뜻이고, solver의 성과가 아니다.
- Huginn의 depth skip은 suffix-16만 timing했고 (B1 ctx512 25.7 ms), 품질은 이번 run에서 측정하지 않았다.

## 5. 제한적 free-running AR pilot (gsm ar role)

출처는 `results/policy_v1/P5/{huginn,ouro14t}_ar_pilot*.json` (`analysis/policy_v1_ar_report.py`)이다.

- Arm은 cal own-cache sanity를 통과한 후보로, cal 결과만 보고 test 결과 전에 골랐다.
- Policy의 action은 per-token, batch 1이다.
- 표본이 작아 동등성 검정이 아니다.

**Huginn (16 문제, max_new 256, jac, last KV)**

| arm | 정확도 | Δ vs native [95% CI] | invalid | 잘림 | rounds/token | native와 동일 출력 | 같은 답 | 첫 분기 token (median) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| native (32 rounds) | 0.125 | — | 0.81 | 0.25 | 32 | — | — | — |
| w8K3 | 0.125 | +0.00 | 0.75 | 0.38 | 12.0 | 0.19 | 0.88 | 26 |
| w8K4 | 0.188 | +0.06 [0.00, 0.19] | 0.75 | 0.25 | 16.0 | 0.44 | 0.88 | 64 |
| T6_3e-4 | 0.188 | +0.06 [−0.19, 0.31] | 0.50 | 0.31 | 11.0 | 0.06 | 0.50 | 20 |
| T6_1e-4 | 0.250 | +0.12 [0.00, 0.31] | 0.56 | 0.19 | 12.2 | 0.12 | 0.69 | 27 |

- Native 자체가 max_new 256에서 형식상 invalid 비율이 높다 (0.81). 그래서 정확도는 정보가 거의 없다.
- 의미 있는 신호는 일치율이다.
  - T6_3e-4는 rounds가 가장 적다 (11.0/token). 대신 native와 같은 답 비율이 0.50으로 static (0.88)보다 낮다.
  - 이것은 test replay에서 본 tail 악화와 일치한다.
  - T6_1e-4는 0.69다.

**Ouro14t (16 문제, max_new 2048, ret_a, f2l KV)**

| arm | 정확도 | Δ vs native | rounds/token | 같은 답 | 첫 분기 token |
|---|---:|---|---:|---:|---:|
| native (4 rounds) | 0.812 | — | 4 | — | — |
| s13_12 | 0.750 | −0.06 [−0.19, 0.00] | 3.00 | 0.94 | 38 |
| T1m_0.3 | 0.750 | −0.06 [−0.19, 0.00] | 3.20 | 0.94 | 38 |
| T4m_0.3 | 0.812 | +0.00 | 3.52 | 0.94 | 41 |

- 16 문제 최종 값이다. invalid/잘림: native 0.06, s13_12 0.12, T1m_0.3 0.12, T4m_0.3 0.06.
- max_new 256 1차 pilot에서는 모든 arm이 thinking 도중 잘렸다 (truncated 1.00). 그래서 정확도를 측정할 수 없었고, 2048로 다시 돌렸다.
- T4m_0.3은 정확도를 native 수준으로 유지했고, 첫 분기도 조금 늦다 (41 vs 38 token). Rounds는 static보다 +17% 더 쓴다.
- 차이는 모두 CI 안에 있다.
