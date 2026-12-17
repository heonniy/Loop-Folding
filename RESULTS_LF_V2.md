# RESULTS — LF V2 (refresh 없는 KV, 반복 근사의 자기회복, Corrector × Window × Round × Stride)

## 한눈에 보기 (Phase 4 독립 test, 128문서, 단독 H200 latency)

| 모델 | 권장 방법 | 속도 | PPL 변화 | KL |
|---|---|---|---|---|
| Huginn | 마지막 8 loop만 실행 + 모든 loop가 마지막 loop의 K/V 공유 + 투영 보정 | ×3.5 | +1.1% | .021 |
| Huginn | 마지막 11 loop, 같은 방식 | ×2.7 | +0.3% | .0065 |
| Ouro-1.4B / 2.6B | KL 우선: `1:1/3:2` + hidden 보정 | ×1.21 / ×1.23 (B1) | +0.1% / +0.2% | .013 / .009 |
| Ouro-1.4B / 2.6B | 속도 우선: loop 3개만 순차 | ×1.32 | +0.6% / +0.4% | .018 / .013 |
| Dory | loop 2개만 순차 | ×1.7 | −0.3% | .0074 |

**가장 중요한 결론은 folding 자체가 아니라 “어느 loop를 어떤 K/V로 실행하느냐”가 품질을 정한다는 것입니다.** K/V를 제대로 다루면 Huginn의 folding(64 lane)과 마지막 8 loop 순차 실행(8 lane)이 같은 품질(KL 비 ×.999)이 되고, 순차 실행이 batch와 문맥에 상관없이 더 빠릅니다. folding은 batch 16 + 문맥 2048에서 native보다 느려졌습니다. folding이 실제로 이긴 곳은 Ouro의 KL(같은 round의 순차 경로 대비 ×.70)뿐입니다.


계획: [docs/LF_V2_KV_RECOVERY_JOINT_SCHEDULE_H200.md](docs/LF_V2_KV_RECOVERY_JOINT_SCHEDULE_H200.md) · 실행 기록: [RUN_STATUS_LF_V2.md](RUN_STATUS_LF_V2.md) · 그림: `results/lf_v2/figs/`

모든 품질 수치는 실제 closed-loop, 자기 cache, teacher-forced 결과입니다. 국소 잔차만 줄어든 결과는 성공으로 세지 않습니다.

## Phase 1 — KV와 Joint 보정

1. **Huginn의 KV 문제는 추가 Backbone 계산 없이 상당 부분 풀렸습니다.** 저장된 K/V가 보지 못한 입력 변화를 norm과 projection에만 다시 통과시켜 더합니다. 계수 4쌍이면 되고 schedule이 바뀌어도 그대로 씁니다. 독립 test 8:2에서 KL −41%, relPPL 1.051 → 1.020, 비용 +0.9 ms(native 대비 2.8배 빠름). 전체 refresh가 주는 이득의 약 80%입니다.
2. **Ouro는 KV가 아니라 hidden이 문제이고, KV만 고치면 오히려 망가질 수 있습니다.** 근사 query와 근사 bank가 서로 맞춰져 있기 때문입니다. Native KV를 넣어도 4~14배 나빠지는 schedule이 있습니다.
3. **Ouro의 큰 개선(50~90배)은 보정이 아니라 “틀린 loop 버리기”였습니다.** 순수 건너뛰기 대조군이 같은 결과를 냅니다. 진짜 보정 효과는 `1:1/3:2`의 KL −21~26%이고, 기존 corrector와 같은 수준입니다.
   > **정정 (2026-12-17, Phase 2–3 결과 반영).** Phase 1은 가장 중요한 baseline을 빠뜨렸습니다. CORROP V4가 이미 보고한 “마지막 loop의 K/V 하나를 모든 loop가 공유” 방식은 투영 계산조차 없이 같은 `8:2`에서 KL을 ×.375로 줄여 1번의 보정(×.574)보다 **좋습니다**(dev). 1번 방법은 stale 대비 개선이라는 사실은 맞지만 최선이 아닙니다. 아래 Phase 2–3의 “공유 + 최종 상태 투영”으로 대체합니다.
4. **풀리지 않은 것**: (a) Huginn에 남은 KV 오차(native KV면 ×0.22)는 stale이 아니라 근사 시작점에서 온 것이라 refresh로도 안 고쳐집니다. (b) Ouro 2 round(relPPL 1.03~1.08)는 어떤 방법도 `1:1/3:1`을 넘지 못했습니다. (c) batch 16 + 긴 문맥에서는 병렬 이득이 사라집니다.

세부: [원인](findings/lf_v2_kv_dynamics.md) · [방법](findings/lf_v2_kv_methods.md) · [Joint](findings/lf_v2_kv_joint.md) · [test·latency](findings/lf_v2_kv_rollout.md)

**다음 설계 방향 (당시 판단)**: Huginn은 KV 보정을 고정하고 round를 어디에 쓸지(초기/후반)를 찾습니다. Ouro는 “어느 lane을 버리고 어느 lane을 고칠지”를 schedule 문제로 다룹니다.

## Phase 2 — 근사를 반복할 때의 자기회복

1. **Huginn은 물려받은 오차를 스스로 지웁니다.** 정확한 loop 8번이면 약 1/10이 되고, 커진 경우가 없습니다. 품질을 정하는 것은 마지막 window에서 새로 생기는 오차와 틀린 cache입니다. round를 앞에 쓰든 뒤에 쓰든 거의 같습니다.
2. **Ouro는 첫 loop를 정확히 두어야 합니다.** 같은 3 round에서 첫 loop가 정확하면 relPPL 1.00, 아니면 4.20입니다. 실제 fold 오차는 loop 하나가 ×.36으로 줄이지만, 같은 크기의 임의 방향 오차는 1.4B에서 ×.8에 그치고 2.6B에서는 ×1.5로 커집니다. 방향을 틀리는 보정이 위험한 이유입니다.
3. **K=1 folding은 loop를 건너뛴 순차 실행과 결과가 같습니다**(KL 비 1.00). 이득은 K≥2에서만 나옵니다. 앞으로 모든 folding 결과는 같은 round의 순차 경로와 비교해야 합니다.

세부: [반복 근사와 회복](findings/lf_v2_repeated_recovery.md) · [보정이 필요한 곳](findings/lf_v2_correction_necessity.md)

## Phase 3 — Corrector × Window × Round × Stride

1. **Huginn의 corrector 불안정은 세기나 거리 문제가 아니라 방향 문제입니다.** 둘째 round에는 예측 방향이 쓸모없어지고(cos≈0), 셋째 round부터는 실제와 반대가 되어 넷째 round 이후 token의 90% 이상이 나빠집니다. 세기, 전파 거리, round, window를 모두 조절했지만 이득 구간이 없었습니다.
2. **Huginn에서 folding의 이득은 대부분 bank 품질 차이였습니다.** 모든 loop가 마지막 loop의 K/V를 공유하면 folding(64 lane)과 마지막 8 loop 순차 실행(8 lane)이 같아집니다.
3. **Ouro의 최선은 `1:1/3:2` + 전 round 순차 보정입니다.** 이 보정은 hidden 오차를 거의 줄이지 않으면서(.145 → .141) KL만 21~34% 줄입니다. hidden 잔차로 corrector를 고르면 안 됩니다. 마지막 bank 공유는 Ouro에서 해롭습니다(×1.4~1.5).
4. token마다 round를 바꾸는 방식은 같은 평균 round에서 KL을 줄입니다(Ouro 약 −30~−50%, Huginn `8:r` 약 −35%, dev). 다만 실제 latency는 재지 않았고, Huginn에서는 더 단순한 순차 경로 + 공유 bank가 여전히 낫습니다.

세부: [window 안 전파](findings/lf_v2_propagation.md) · [joint 설계](findings/lf_v2_corrector_stride.md)

## Phase 4 — 통합 검증

1. **Huginn 권장안: 마지막 R loop + 공유 bank + 투영.** 독립 test에서 마지막 8 loop가 ×3.5, PPL +1.1%, Phase 1 최종안보다 KL −38% [−42, −35]. 긴 문맥(1024 token)에서도 같고, 위치에 따라 오차가 쌓이지 않습니다.
2. **투영의 이득은 작고 R이 작을 때만 있습니다.** 공유 대비 R=4 −15%, R=8 −10%, R=16 0%. 큰 이득은 공유(CORROP V4의 결과)에서 나옵니다.
3. **Ouro: KL이 목표면 `1:1/3:2` + 보정, 속도가 목표면 loop 3개 순차.** folding은 batch가 크면 native보다 느립니다.
4. **풀리지 않은 것**: Huginn에 남은 K/V 오차(native K/V면 KL −40%), batch에서 빠른 folding, free-running 생성 품질(미실행).

세부: [통합 검증](findings/lf_v2_integration.md) · 그림 `results/lf_v2/figs/fig12_pareto.png`

## 실험 중 생긴 오류와 정정 (요약)

- Phase 1은 CORROP V4의 “마지막 bank 공유” baseline을 빠뜨렸습니다. 이 baseline이 Phase 1 Huginn 최종안보다 좋았고, Phase 1 문서에 정정 표시를 했습니다.
- 복구 고려 계수의 첫 측정은 BF16 반올림 잡음 때문에 무효여서 FP32로 다시 쟀습니다.
- 진단 script의 coda 기록 오류로 Huginn·Dory의 일부 진단 KL이 무효였습니다. 격리 후 다시 실행했고 결론은 바뀌지 않았습니다.
- Phase 3 초안에서 “Huginn adaptive round는 이득 없음”이라고 썼지만, 전체 자료에서는 같은 평균 round에서 KL −35%였습니다. 고쳤습니다.

## 다음 단계 제안

1. **Huginn**: 공유 bank의 메모리 절약을 실제 구현에 반영해 batch 처리량을 측정합니다. 남은 K/V 오차를 줄일 방법(예: 마지막 두 loop의 bank 혼합)을 찾습니다.
2. **Ouro**: adaptive 마지막 round와 `1:1/3:2` 보정을 합치고, batch에서 lane 비용을 줄이는 구현을 시험합니다.
3. **모든 모델**: 별도 승인 후 free-running 생성으로 확인합니다.
