# LF V5 frontier — 품질 × 지연시간 × 처리량 × 메모리

품질 출처: fresh test(`analysis/lf_v5/test.json`, 96문서 × nat/sol, N=256). 동결 기록은 `configs/lf_v5/freeze.json`이다.
지연시간 출처: H200 BF16, 독점 GPU, synthetic history, whole-token decode(`results/lf_v5/bench/*.json`, `scripts/lf_v5_bench.py`).
측정 조건: n=100 × 3 반복, warm-up 20.

context 범위:
- Huginn: 512 / 2048 / 3328. rotary table이 4096까지라 3328을 long context로 썼다.
- Ouro: 512 / 2048 / 4096.

## 1. Huginn (D32, last map) — ctx 2048

| method | 성격 | KL nat | KL sol | B1 ms | B8 ms | B32 ms | B32 tok/s | 메모리 B32 |
|---|---|---|---|---|---|---|---|---|
| native HF 32 loop | 기준 구현 | 0 | 0 | 58.99 | 88.18 | OOM | — | — |
| fullt (full map 32) | 정확, KV 32 bank | 3.9e-4 (dev) | 3.3e-4 (dev) | 47.83 | 65.25 | OOM | — | — |
| seq (last map 32) | | 3.29e-3 | 7.2e-4 | 47.82 | 65.15 | 104.36 | 307 | 15.0G |
| r16 | serial depth reduction | 3.99e-3 | 1.56e-3 | 24.91 | 33.86 | 55.87 | 573 | 15.0G |
| r12 | | 6.46e-3 | 4.29e-3 | 19.14 | 26.20 | 43.33 | 738 | 15.0G |
| l2qx12 | lane + last-KV | 5.76e-3 | 3.67e-3 | 20.82 | 27.51 | 45.27 | 707 | 15.0G |
| r11 | | 8.41e-3 | 6.11e-3 | 17.68 | 24.25 | 40.13 | 797 | 15.0G |
| r10 | | 1.13e-2 | 8.81e-3 | 16.24 | 22.29 | 37.14 | 862 | 15.0G |
| l2qx10 | lane + last-KV | 9.41e-3 | 6.93e-3 | 17.74 | 23.46 | 38.58 | 829 | 15.0G |
| r9 | | 1.65e-2 | 1.36e-2 | 14.84 | 20.36 | 33.17 | 965 | 15.0G |
| r8 | | 2.55e-2 | 2.14e-2 | 13.41 | 18.38 | 30.85 | 1037 | 15.0G |
| r8 + lxe | last-KV만 | 2.27e-2 | 1.92e-2 | 13.82 | 18.90 | 31.38 | 1020 | 15.0G |
| **l2q8** | 2 lane | 2.14e-2 | 1.72e-2 | 14.28 | 18.99 | 31.37 | 1020 | 15.0G |
| **l2qx8** | 2 lane + last-KV | 1.93e-2 | 1.56e-2 | 14.68 | 19.45 | 32.21 | 993 | 15.0G |
| l3q8 | 3 lane | 2.07e-2 | 1.71e-2 | 14.32 | 18.99 | 32.66 | 980 | 15.0G |

ctx 3328 B32 결과:
- r8 39.85 ms, l2qx8 41.23 ms, r9 43.86 ms.
- seq 135.97 ms.
- native와 fullt는 B16부터 OOM이다.

메모리: last map을 쓰는 모든 방법이 같다. lane은 추가 KV를 만들지 않는다. scratch만 lane 수만큼 쓰고, peak 차이는 0.1G 이하다.

## 2. Ouro14t (D4) — ctx 2048, 공정 구현(phys 경로)

| method | KL nat (test) | KL sol (test) | B1 ms | B8 ms | B32 ms | 메모리 B32 |
|---|---|---|---|---|---|---|
| fullt (full map 4 loop) | 7.8e-4 | 4.3e-4 | 15.86 | 21.32 | 32.46 | 66.0G |
| seq (P3 4 loop) | 1.22e-2 | 5.1e-3 | 15.85 | 21.33 | 32.40 | 49.9G |
| Full KV 3-round + V2 ret/h2 | 1.77e-2 | 4.6e-3 | 14.95 | 21.49 | 39.17 | 66.0G |
| P3 3-round + ret | 2.79e-2 | 8.6e-3 | 14.23 | 19.24 | 32.11 | 49.9G |
| path013 (3 loop) | 2.77e-2 | 8.2e-3 | 11.93 | 16.03 | 24.37 | 49.9G |
| 2-round (h2 / jac) | 0.159 / 0.155 | 3.46e-2 | 9.05 | 12.26 | 20.10 | 49.9G |
| path03 (2 loop) | 0.158 | 3.61e-2 | 미측정 | 미측정 | 미측정 | 49.9G |

path03의 지연시간은 측정하지 않았다. 2 loop 경로이므로 2-round executor(9.05 ms) 수준으로 예상되지만, 이는 실측이 아니다.

## 3. frontier 해석

**Huginn:**
- 같은 round 기준으로 lane 방법이 serial을 일관되게 이긴다(test ×0.73–0.84).
- 같은 latency 기준으로는 aggressive stride(R8)의 B2–B32에서 4–22% 우위다.
- B1에서는 lane 결합 오버헤드 때문에 6–11% 열세다.
- R≥12에서는 이득이 사라진다. 자기회복이 이미 오차 대부분을 지우기 때문이다.
- 결론: Huginn frontier는 **"serial depth reduction + (B≥2, R≈8–10에서) 2-lane pf 결합 + last-KV 보정"**이 가장 좋은 구간을 만든다. 변화폭은 작다.

**Ouro:**
- latency 절감은 round 수 감소에서만 온다. 4 loop 15.9 ms → 3-round 14.2–15.0 ms → 3 loop 11.9 ms → 2-round 9.05 ms.
- 품질 frontier는 fullt(4 loop full map)가 압도적이다.
- 3-round corrector는 Full KV에서는 거의 latency를 줄이지 못한다. P3에서는 path013에 지배당한다.
- 2-round는 depth reduction 수준이다.
- **Ouro D4 frontier에서 corrector가 새로 차지하는 점은 없다.**

## 4. 남은 문제

- B1 lane 결합 오버헤드: closed-form 2/3-lane 가중치, CUDA graph 안의 solve_ex 비용.
- B2 serial 측정의 kernel 선택 효과는 아직 분리하지 않았다.
- Dory는 이번 V5에서 Stage 0 control만 측정했다(test: r2 5.7e-3 / 9.4e-3, nat2 7.4e-3 / 1.6e-2, seq 4.5e-3 / 6.9e-3). V5에서 새로 만든 방법은 적용하지 않았다.
