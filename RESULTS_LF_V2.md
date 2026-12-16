# RESULTS — LF V2 (refresh 없는 KV, 반복 근사의 자기회복, Corrector × Window × Round × Stride)

계획: [docs/LF_V2_KV_RECOVERY_JOINT_SCHEDULE_H200.md](docs/LF_V2_KV_RECOVERY_JOINT_SCHEDULE_H200.md) · 실행 기록: [RUN_STATUS_LF_V2.md](RUN_STATUS_LF_V2.md) · 그림: `results/lf_v2/figs/`

모든 품질 수치는 실제 closed-loop, 자기 cache, teacher-forced 결과입니다. 국소 잔차만 줄어든 결과는 성공으로 세지 않습니다.

## Phase 1 — KV와 Joint 보정

1. **Huginn의 KV 문제는 추가 Backbone 계산 없이 상당 부분 풀렸습니다.** 저장된 K/V가 보지 못한 입력 변화를 norm과 projection에만 다시 통과시켜 더합니다. 계수 4쌍이면 되고 schedule이 바뀌어도 그대로 씁니다. 독립 test 8:2에서 KL −41%, relPPL 1.051 → 1.020, 비용 +0.9 ms(native 대비 2.8배 빠름). 전체 refresh가 주는 이득의 약 80%입니다.
2. **Ouro는 KV가 아니라 hidden이 문제이고, KV만 고치면 오히려 망가질 수 있습니다.** 근사 query와 근사 bank가 서로 맞춰져 있기 때문입니다. Native KV를 넣어도 4~14배 나빠지는 schedule이 있습니다.
3. **Ouro의 큰 개선(50~90배)은 보정이 아니라 “틀린 loop 버리기”였습니다.** 순수 건너뛰기 대조군이 같은 결과를 냅니다. 진짜 보정 효과는 `1:1/3:2`의 KL −21~26%이고, 기존 corrector와 같은 수준입니다.
4. **풀리지 않은 것**: (a) Huginn에 남은 KV 오차(native KV면 ×0.22)는 stale이 아니라 근사 시작점에서 온 것이라 refresh로도 안 고쳐집니다. (b) Ouro 2 round(relPPL 1.03~1.08)는 어떤 방법도 `1:1/3:1`을 넘지 못했습니다. (c) batch 16 + 긴 문맥에서는 병렬 이득이 사라집니다.

세부: [원인](findings/lf_v2_kv_dynamics.md) · [방법](findings/lf_v2_kv_methods.md) · [Joint](findings/lf_v2_kv_joint.md) · [test·latency](findings/lf_v2_kv_rollout.md)

**다음 설계 방향**: Huginn은 KV 보정을 고정하고 round를 어디에 쓸지(초기/후반)를 찾습니다. Ouro는 “어느 lane을 버리고 어느 lane을 고칠지”를 schedule 문제로 다룹니다.
