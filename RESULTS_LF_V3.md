# RESULTS — LF V3 (Information-aware correction system, H200)

계획: `docs/LF_V3_INFORMATION_AWARE_CORRECTION_SYSTEM_H200.md` (plan commit e3c3b36). branch는 `exp/cat1f-error-profiling-h200`이고
namespace는 `lf_v3`만 사용했습니다.

모든 수치는 **실측**입니다 (illustrative 수치 없음).
- 품질: teacher-forced own-cache rollout에서 native full-KV 모델 대비 KL, PPL 배율, top-1 일치, hidden 상대오차를 쟀습니다.
- 비용: 전용 H200, BF16, CUDA graph로 잰 token당 latency, 처리량, KV bytes, 최대 batch, backbone 평가 수입니다.
- 최종 비교: fresh test에서 동결된 finalist만 비교했습니다 (test tuning 없음).

세부 보고서(`findings/`):

| 문서 | 내용 |
|---|---|
| [lf_v3_kv_contract.md](findings/lf_v3_kv_contract.md) | 물리적 공유 map, 공유만의 손실, fold = serial 동치, Ouro 읽기 배정 |
| [lf_v3_corrector_ceiling.md](findings/lf_v3_corrector_ceiling.md) | oracle 상한(C1)과 feature-space span 상한(C2): 기존 corrector 실패의 원인 |
| [lf_v3_round_dynamics.md](findings/lf_v3_round_dynamics.md) | round별 오차 전달률과 round-specific 보정의 상한 |
| [lf_v3_informative_probes.md](findings/lf_v3_informative_probes.md) | Informative parallel lanes, secant / Anderson, bank adapter (C4) |
| [lf_v3_corrector_decision.md](findings/lf_v3_corrector_decision.md) | 모델별 corrector 결정 |
| [lf_v3_system_bottleneck.md](findings/lf_v3_system_bottleneck.md) | kernel 병목, 속도 향상의 출처 분해 |
| [lf_v3_physical_kv.md](findings/lf_v3_physical_kv.md) | 메모리, 최대 batch, 처리량 (S1) |
| [lf_v3_shared_attention.md](findings/lf_v3_shared_attention.md) | Cross-lane Shared-KV Attention, Triton kernel (S2) |
| [lf_v3_lane_pruning.md](findings/lf_v3_lane_pruning.md) | Dependency-aware lane pruning (S3) |
| [lf_v3_integrated_frontier.md](findings/lf_v3_integrated_frontier.md) | fresh test × 시스템 비용, batch-aware 선택 (S4, C6) |

표 전체는 `analysis/lf_v3/tables.md`(집계 JSON에서 자동 생성)에, 그림은 `analysis/lf_v3/figs/`에 있습니다.

## 핵심 결론

1. **공유 KV map에서 cold parallel lane은 정보를 만들지 않습니다.** 세 모델 모두 loop별 depth conditioning이 없습니다. 그래서 같은 bank를
   읽는 lane은 같은 함수이고, W-lane K-round fold는 K loop serial과 정확히 같습니다 (실측 KL 일치, 단위 test에서 bit 단위 일치).
   V2 Huginn W8K2가 suffix8과 같았던 이유도 이것입니다.
2. **기존 corrector가 실패한 근본 원인은 정보의 부재입니다.** 필요 보정 가운데 deployable 응답 span에 들어가는 비율(oracle-최적 선형 상한)은
   Huginn 6~9%, Ouro 약 1%, Dory 5~11%이고, round별 계수를 써도 16% 이하입니다. 궤적 밖 입력(외삽, 큰 mixing step)은 증폭되어 오히려
   악화됩니다.
3. **Huginn: 실제 개선 하나를 확인했습니다.** 이전 token의 수렴 state로 첫 window lane을 warm start하고 secant로 갱신하는 `pfs`입니다.
   - fresh test, 같은 F=8에서 KL −13%(nat), −19%(sol), −22%(long). 비용은 latency +16%입니다.
   - 공유 map 자체도 저예산에서 품질 이득을 냅니다: F=8 V3 p8의 KL은 V2 full-KV fold의 1/2.4~1/2.8입니다.
4. **Ouro: primary map(first+last)에서는 개선에 실패했고, 원인과 한계를 확인했습니다.** 손실(PPL ×1.01~1.02)은 loop 근사가 아니라
   bank 공유(중간 loop가 bank 3을 읽는 것)에서 나옵니다. oracle in-loop 보정도 full 대비 KL을 줄이지 못하고, 선형 bank adapter도
   bank 1/2를 복원하지 못합니다. bank 하나를 더 저장하면(P=3) test 손실이 1/3~1/4로 줄어듭니다. 이는 계약 수준의 해법입니다.
5. **시스템: 처리량은 크게 올랐고, 이득의 출처를 분리해 측정했습니다.**
   - 최대 batch 처리량: Huginn 15.1×, Ouro14t 7.5×, Ouro26t 6.4×, Dory 3.4× (native 최대 처리량 대비).
   - 출처별 분리(같은 엔진에서 공유 없는 full map을 따로 측정):
     - 같은 batch의 latency 이득은 엔진(사전 할당 bank, CUDA graph)과 Triton shared attention kernel에서 옵니다.
     - KV 공유는 latency를 바꾸지 않고 메모리, 즉 최대 batch를 바꿉니다 (Huginn 16×).
     - fold와 pruning의 이득은 loop 수 감소이고, 품질과 교환한 것입니다.
   - V2 logical fold는 큰 batch에서 native보다 느렸습니다 (0.6~0.8×).

## 모델별 최종 판정 (fresh test, nat_test KL / B8 latency)

| 모델 | 권장 V3 구성 | 품질 | 비용 | V2 대비 |
|---|---|---|---|---|
| Huginn | 품질 우선: p16 (last map, 16 loop pruned) | 2.65e-3 (×1.001) | 37.0 ms (native 98.8), KV 1/16 | V2 w4k2(F=16)와 품질 비슷, 3배 빠름 |
| Huginn | 속도 우선: p8 + pfs | 2.05e-2 (×1.012) | 23.3 ms | V2 w8k2보다 KL 1/2.8, 4.1배 빠름 |
| Ouro14t / 26t | 품질 우선: 공유 없는 V3 엔진(fullt). 공유가 필요하면 P=3 map (primary 계약 밖) | ≈0 / 1.1e-2 | 24.2 / 48.3 ms (native 66.4 / 132.7) | V2보다 빠르고 정확 |
| Ouro14t / 26t | primary 계약: s13_12 pruned | 4.17e-2 / 3.77e-2 (×1.014 / ×1.020) | 18.2 / 36.1 ms, KV 1/2 | V2 full-KV(1.7e-2 / 1.2e-2)보다 품질 열세 |
| Dory | w4k2 pruned (last map) | 5.45e-3 (×1.000) | 23.3 ms (native 54.6), KV 1/2.7 | V2 w4k2와 품질 비슷, 30% 빠름 |

## 실행하지 않은 것 (별도 승인 필요)

free-running AR 생성, main merge, 최종 method lock, 새 backbone 학습은 하지 않았습니다.
