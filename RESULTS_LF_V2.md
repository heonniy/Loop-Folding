# RESULTS — LF V2 (refresh 없는 KV, 반복 근사의 자기회복, Corrector × Window × Round × Stride)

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
2. **Ouro는 첫 loop를 정확히 두어야 합니다.** 같은 3 round에서 첫 loop가 정확하면 relPPL 1.00, 아니면 4.20입니다. 실제 fold 오차 방향은 잘 줄지만(×.34) 임의 방향은 거의 줄지 않아(×.8), 방향을 틀리는 보정이 위험합니다.
3. **K=1 folding은 loop를 건너뛴 순차 실행과 결과가 같습니다**(KL 비 1.00). 이득은 K≥2에서만 나옵니다. 앞으로 모든 folding 결과는 같은 round의 순차 경로와 비교해야 합니다.

세부: [반복 근사와 회복](findings/lf_v2_repeated_recovery.md) · [보정이 필요한 곳](findings/lf_v2_correction_necessity.md)

## Phase 3 — Corrector × Window × Round × Stride

1. **Huginn의 corrector 불안정은 세기나 거리 문제가 아니라 방향 문제입니다.** 둘째 round부터 예측 방향이 실제와 반대가 되어 token의 90% 이상이 나빠집니다. 세기, 전파 거리, round, window를 모두 조절했지만 이득 구간이 없었습니다.
2. **Huginn에서 folding의 이득은 대부분 bank 품질 차이였습니다.** 모든 loop가 마지막 loop의 K/V를 공유하면 folding(64 lane)과 마지막 8 loop 순차 실행(8 lane)이 같아집니다.
3. **Ouro의 최선은 `1:1/3:2` + 전 round 순차 보정입니다.** 마지막 bank 공유는 Ouro에서 해롭습니다(×1.4~1.5).
4. token마다 round를 바꾸는 방식은 Huginn에서 이득이 없고 Ouro-1.4B에서 가능성이 있습니다(같은 평균 round에서 KL 약 −40%, dev, latency 미측정).

세부: [window 안 전파](findings/lf_v2_propagation.md) · [joint 설계](findings/lf_v2_corrector_stride.md)
