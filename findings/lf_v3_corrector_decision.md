# LF V3 — Predictor/Corrector 최종 결정 (모델별)

상태: dev 근거는 **실측**입니다. fresh test 결과는 `lf_v3_integrated_frontier.md`에 있습니다.

## 판단 기준

local residual은 쓰지 않았습니다. 판단 기준은 own-cache teacher-forced rollout에서 native full 대비 KL, PPL 배율, top-1, hidden
오차입니다. 같은 F(직렬 backbone 평가 수)와 실제 latency를 함께 봅니다.

## 결정

| 모델 | 배포 corrector | 근거 | 기각 |
|---|---|---|---|
| Huginn | **cold Jacobi(= serial) + 첫 window `pfs`(이전 token 최종 state warm start + secant)**. 보조 finalist로 test 검증 | dev: 같은 F=8에서 KL −14%(nat), −25%(sol), hidden 오차 −10%. 비용은 live lane 8 → 22, B1 c3072 +16%, B32 c3072 +14% latency (S0b) | ext*, lin, cs, Anderson, 전체 window warm start (모두 악화 또는 붕괴). V2 ret/h2 (공유 map에서 무효과) |
| Huginn | lx (KV 쪽 last-bank 보정, V2 profile) | p8에서 KL 2.61e-2 → 2.34e-2 (dev nat). fold에는 효과 없음 (중복 lane) | — |
| Ouro14t/26t | **없음 (cold Jacobi)**. 손실은 KV 계약 자체 | oracle T도 full 대비 KL을 개선하지 못함. η≈0.01. bank adapter는 순차에서 악화 | 모든 in-loop corrector, bank adapter, read 재배정 |
| Dory | **없음 (cold Jacobi)**. 개선 여지 자체가 작음 | 4:2 jac 7e-3 vs oracle 3.8e-3. deployable 후보는 모두 ±5% 또는 악화 | V2 ret prior (30배 악화) |

## 왜 근본적으로 실패했는가 (요약)

1. 공유 map에서 cold lane은 정확히 같은 함수의 같은 입력이라 **새 정보가 없습니다**. fold는 serial과 같습니다.
2. 필요 보정 가운데 deployable span(이번/이전 round 응답, lane 입력 차이)에 들어가는 비율은 Huginn 6~9%, Ouro 1%, Dory 5~11%입니다.
   round별로 계수를 다르게 써도 최대 16%입니다. 선형 corrector가 낼 수 있는 이득에 대한 상한입니다.
3. 궤적 밖 입력(외삽, 큰 mixing step)은 증폭됩니다. 그래서 정보 lane이 이득을 내는 조건은 "실제 궤적 위의 점(이전 token 수렴점) +
   정보가 많은 첫 window + trust-region"뿐이었습니다.
4. Ouro는 loop 근사가 아니라 bank 공유가 손실의 원천입니다. bank 하나를 더 저장하면(P=3) 손실이 약 1/4이 됩니다 (dev).
   이것은 corrector가 아니라 KV 계약의 문제입니다. 이 P=3 map은 primary 계약 밖의 참조점으로 test에서도 검증했습니다.
