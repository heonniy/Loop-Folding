# Looped-Parallel-Compute — 연구 연대기, Findings & Decision Log

**기록 기준: 2026-12-22 KST** · branch `exp/cat1f-error-profiling-h200` · 증거 스냅샷 [c6f30f7](https://github.com/heonniy/Loop-Folding/tree/c6f30f7dc96f610c0a82365479ccf1b506ef361b)

이 문서는 연구자와 나눈 연구 대화, 실험 결과, 성공·실패의 이유, 방향 전환을 연결하는 **living research notebook**이다. 단순히 버전별 결과를 재나열하는 것이 아니라, "어떤 문제 때문에 실험했는가 → 무엇을 통제했는가 → 관찰은 무엇인가 → 왜 판단이 바뀌었는가 → 다음에는 무엇을 확인해야 하는가"를 기록한다.

- 원래의 실험 계획, 수치, 실행 기록은 각 RESULTS / findings / RUN_STATUS에서 확인한다. 이 문서는 그 기록을 대체하거나 수정하지 않는다.
- 대화에서 합의한 연구 목표/선호는 **Decision**, 확인된 독립 test 결과는 **Evidence**, fit/dev 또는 oracle 실험은 **Diagnostic**, 후속 검증이 필요한 것은 **Open**으로 구분한다.
- V6는 본 스냅샷에서 **진행 중**이다. dev findings와 제한된 학습 게이트 결과가 올라와 있지만, 동결 후 독립 test와 최종 보고서는 아직 없다. 결과를 최종 Method로 확정하지 않는다.
- 초창기(10–11월)는 이전 연구 대화/hand-off의 회고이며, 이 브랜치에서 재검증한 결과로 표시하지 않는다. 12월 이후 수치의 근거는 아래 링크된 저장소 보고서이다.
- 공개 저장소에 적합한 연구 내용만 요약했다. 개인 대화 원문, 원시 데이터, 모델 가중치, 비공개 환경 정보는 싣지 않는다.

## 0. 연구의 목적과 변하지 않은 질문

**목표:** pretrained Looped Transformer의 반복 블록이 갖는 순차 의존성 때문에 발생하는 latency를 줄이되, full-depth 모델의 품질을 가능한 한 유지한다. 이상적으로 training-free이고, 필요하다면 마지막 수단으로만 작은 predictor/corrector를 학습한다. Backbone은 동결한다.

처음에는 *parallel depth predict–correct* 자체를 제안하려고 했지만, 여러 부정적 실험을 거치면서 질문이 더 근본적으로 바뀌었다.

> 각 recurrent depth 구간에는 실제로 얼마만큼의 순차 계산이 필요한가? 나머지 계산을 병렬화하거나 예측·보정하여 같은 품질에서 더 빠른 실행을 만들 수 있는가? 그리고 KV history도 그 품질을 보존할 수 있는가?

**연구자의 반복적인 요구 (Decision):**

1. 제안 방법부터 만들지 않는다. 먼저 full/reduced-depth 품질 차이, GPU의 병렬화 headroom, 모델별 trajectory와 오차 전달의 특징을 분석한다.
2. 좋은 predictor가 꼭 필요한지, 어떤 corrector가 recurrent dynamics에 적합한지, 그 사실이 stride/window/round 선택에 실제로 연결되는지 실험으로 판단한다.
3. Hidden error 일치율만 보고 기법을 고르지 않는다. 실제 token 분포, PPL, tail, 자기 cache, free-running 품질 및 runtime 비용을 함께 본다.
4. Refresh를 기본 해결책으로 삼지 않는다. 추가 전체 backbone 계산 없이 근사 KV를 commit할 방법과 hidden/KV 공동 보정을 찾는다. Huginn Last, Ouro First+Last, Dory Last는 당시 선호한 **실험 후보**였지 고정 정답은 아니었다.
5. Corrector의 국소 효과와 전체 inference method의 우월성을 구분한다. Corrector 자체가 반드시 depth skipping을 이겨야 할 필요는 없지만, **parallel folding의 추가 가치**를 주장하려면 강한 skipping/serial 대조군을 이겨야 한다.
6. 실패도 결과로 보존하고, 단순 결과 보고보다 원인·반례·다음 설계 선택을 중심으로 정리한다.

## 1. 용어와 실험을 해석하는 규칙

모델: Huginn-3.5B(D=32), Ouro-1.4B/2.6B(D=4), Dory(D=4, 강한 회복을 가진 control). 각 토큰의 recurrence를 개념적으로 `h[d+1] = F_d(h[d]; e, C)`로 놓는다. `e`는 토큰의 주입 입력, `C`는 이전 토큰들의 KV history이다. 실제 map/아키텍처에 따른 차이는 각 실험 기록을 따른다.

| 용어 | 구별할 것 |
|---|---|
| Predictor | 아직 실행하지 못한 depth의 **입력 상태** 추정. Constant, linear, geometric, cross-token, multi-start/mix, learned 등의 후보. |
| Corrector | 예측한 입력으로 병렬 평가한 응답을 이용해 상태를 수정. Jacobi는 state 직접 갱신, Picard는 drift/update 누적, Anderson/secant/geometry는 추가 응답 정보로 전파·결합. |
| W / K / S | Window의 depth 폭 / 보정 round 수 / 이번에 실제 commit하고 진행하는 stride. Round 수를 backbone eval 수 또는 절대 지연과 혼동하지 않는다. |
| Native / reduced / path | 원래 full-depth / 단순 depth 축소 / 선택된 depth 혹은 suffix를 실제 순차 실행하는 대조군. |
| Exact-prefix vs own-cache | 이전 토큰이 native KV를 제공하는 1-step 진단 vs 각 근사 방법이 생성·commit한 KV를 다음 토큰에 재사용하는 rollout. |
| Conditional exact | 현재의 근사 history 또는 입력 조건을 고정한 정확한 참조. Native full-KV trajectory와 항상 같지는 않다. |
| P3 / Last map | Ouro의 0_1_3_3처럼 여러 depth가 같은 history bank를 읽음 / Huginn이 마지막 history bank 하나를 recurrent loop 전체에서 공유. Bank 공유와 bank 자체의 근사 오차는 별개. |
| lxe | 실제 마지막 loop 평가 입력과 확정된 최종 상태의 projection 차이를 써서 KV를 보정한다. 층별 계수 포함. 추가 전체 backbone refresh 없음. |
| Recovery | 현재 오차 이후 남은 backbone을 순차 실행했을 때 오차가 줄어드는 성질. Corrector가 직접 제거한 오차와 구별. |
| KL / MM / relPPL | Native‖approx token 분포 KL, top-1 mismatch, reference text의 paired NLL 차를 지수화한 상대 PPL. 서로 대체 불가. |

### 왜 초반 근사 + 후반 순차가 가능할까? (대화에서 중요했던 개념)

초기 근사 window를 commit하면 inherited error와 새로 유입된 error가 남는다. 이후 S=1로 전환하면 새로운 **미래 입력 예측 오차**를 도입하지 않지만, 이미 확정한 hidden/KV 오차는 자동으로 사라지지 않는다. 남은 모델 자체의 dynamics가 그것을 줄여줄 수 있다.

설명용 함수 `F(h)=0.6h+4`에서 native state 10, 근사 state 5라면 순차 실행 후 오차 5→3→1.8→1.08→0.648로 감소한다. 이는 별도 Corrector가 없는 예시이며 실험 수치가 아니다. 실제 모델에서는 방향, depth, 입력 주입, history에 따라 gain이 다르고 어떤 섭동은 증폭된다.

따라서 **local safe stride**(한 번 commit 후 남은 depth를 순차)와 **global safe scheduling**(여러 window에서 근사를 반복하고 own-cache까지 사용)를 구분해야 한다. 좋은 local corrector가 더 큰 global stride나 더 낮은 latency를 보장하지 않는다.

## 2. 연구 연대기 — 질문이 어떻게 바뀌었는가

### R0. 2026-10~11: KV sharing / dynamic depth / 초기 parallel-depth PoC (대화 회고)

- Loop별 KV 중복을 줄이는 full/last/first/average bank 비교에서 Huginn은 last에 비교적 강하고 Ouro는 민감하다는 출발 관찰. Hidden 유사도만으로 KV sharing 피해를 판단할 수 없었다.
- Dynamic speculative decoding, LoopSpec/WaveFront 및 batch-aware depth scheduling에서 순차 recurrent call과 GPU 이용률에 초점을 옮겼다. 단순 KV eviction이나 speculative decoding 제안에 머물지 않고 **한 토큰의 depth 축 자체**를 병렬화하는 문제를 택했다.
- 11월 PoC 대화의 결론: oracle-ready lane을 묶으면 큰 headroom이 있지만, 실제 Jacobi/Parareal은 보정 round와 근사 KV 누적으로 이득을 잃었다. 기존 depth truncation이 강한 기준선이라는 점이 드러났다. 이 단계 수치는 별도 PoC 기록을 확인해야 하므로 여기 재인용하지 않는다.
- ParaDiGMS/Picard/ParaTAA/Anderson, Jacobi vs Gauss–Seidel, numerical fixed-point iteration과 sliding window를 공부하면서 predictor, corrector, stride의 역할을 분리했다. 직접적인 diffusion solver의 수렴 보장을 discrete Transformer에 이전하지 않는다.

**Decision:** 방법을 바로 설계하지 말고 먼저 trajectory 분석을 통해 필요한 predictor/corrector/stride를 고른다.

### R1. 2026-12-03~: Category 0/1 — Motivation, geometry, predictor

[RESULTS.md](RESULTS.md) · [gate C0](findings/gate_c0.md) · [geometry](findings/c1a_geometry.md) · [predict/perturb/output](findings/c1bcd_predict_perturb_output.md) · [synthesis](findings/c1e_synthesis.md)

**문제:** 깊은 loop가 실제로 필요한가? 순차 depth 때문에 GPU가 놀고 있는가? 미래 state를 어떻게 예측해야 하는가?

- **Cat0 E0-1 (Evidence):** Ouro D4→D2의 손실은 fixed generation cap에서 크다(MATH500 held-out 1.4B 83.0→71.2%, 2.6B 85.7→75.9%). D2 출력이 12–24% 길어지고, 손실 쌍의 75–80%가 cap에 잘렸다. 따라서 loop 절반이 총 work 절반이 아니다. Huginn D8에는 정확도 절벽이 있다(held-out GSM-P D32 41.1%→D8 4.2%). Dory는 상대적으로 둔감.
- **Cat0 E0-2 (Diagnostic):** B1 ctx2048에서 oracle-ready W4 Ouro 3.0×, Huginn W8 5.5× 등 grouped eval headroom. B16 Ouro W4 1.32×로 감소. 실제 end-to-end 가속은 아직 아니다.
- **Cat1-A/B (Evidence, discovery):** 일반적인 future-state 예측에서 constant가 linear/mean/second-order보다 안정적(linear 오차 1.5–4.3배). Ouro update 크기가 급격히 줄어 overshoot하며, Huginn은 방향도 많이 휜다. Geometric magnitude shrink는 일부 모델에서만 비슷하고, 같은-token cross-token update 효과도 초기 단계에 제한. 이 결과는 **exact history의 미래 depth extrapolation**에 대한 것이며 이후 warm-start mixing과 모순되지 않는다.
- **Cat1-C/D/E (Diagnostic):** state/Jacobi가 누적 drift보다 안정적. 누적 오차가 coherent하게 쌓인다. Ouro의 실제 trajectory 방향 오차는 F가 강하게 감쇠하나 random direction은 약하게 감쇠 또는 증폭(2.6B). Hidden norm과 output KL은 완전히 대응하지 않으며 low-margin token에 위험이 집중된다.

**Decision:** Constant와 Jacobi를 기본 대조군으로, arbitrary extrapolation·누적 Picard·hidden 거리만의 stopping은 경계. Category 0은 필요성과 GPU 병목만, KV 및 방법 연구는 이후 단계로 이관.

### R2. C1-F — Error propagation, output sensitivity, precision audit

[Phase F0](findings/c1f_phase_F0.md) · [Phase A](findings/c1f_phase_A.md) · [계획](docs/C1F_H200_EXPERIMENT_PLAN.md) · [실행](RUN_STATUS_C1F.md)

**문제:** Predictor가 틀렸을 때 무엇이 그 오차를 보정하고, 어떤 오차가 token 출력에 위험한가?

- 오차를 `input error → recurrent backbone gain → remaining depth → output head/margin`으로 분해. 같은 크기라도 방향에 따라 gain과 출력 피해가 다르다. 실제 predictor 오차는 random과 다른 방향 분포이다.
- Huginn에서는 초기 오차가 남은 recurrent 실행으로 크게 감쇠. 오차 위치 D8/D16/D24/D31의 차이는 후반 블록이 특별히 강해서라기보다 남은 실행 횟수의 차이로 이해한다. 반면 Ouro는 궤적 방향의 감쇠가 강하고 궤적 밖 예외가 있다.
- **Hidden 회복 ≠ 출력 회복:** 같은 크기에서 실제 오차와 random의 최종 KL 위험이 달라지고 hidden norm이 작은 쪽이 더 해로운 rank reversal도 존재한다. Depth, norm, margin은 강한 설명 신호이지만 오차 방향의 인과 효과와 동일하지 않다.
- BF16 작은 perturbation은 precision floor와 섞인다. Phase A local floor Ouro/Huginn 약 1%, Dory 약 0.4%; 특히 late Huginn/Dory update와 비슷하다. 작은 gain은 FP32로 측정, BF16 실운영 품질/timing은 따로 확인. Context·depth·batch 조건을 함께 기록.

**Decision:** 먼저 오차전달과 recovery를 실제 방향·크기로 profile한 뒤 corrector와 stride를 설계. Exact-prefix 분석은 mechanism이지 deployable 품질 증명이 아니다.

### R3. CORROP V2→V5 (12-08~09) — 좋은 Corrector를 찾아도 항상 좋은 folding이 되지는 않는다

[CORROP V2 결과](RESULTS_CORROP.md) · [V3](RESULTS_CORROP_V3.md) · [V4](RESULTS_CORROP_V4.md) · [V5](RESULTS_CORROP_V5.md) · [Policy handoff](docs/CORROP_V5_POLICY_HANDOFF.md)

**처음의 실험 질문:** upstream correction `d`가 downstream F의 출력에 만드는 변화 `T = F(x+d)-F(x)`를 값싼 operator로 근사해 다음 lane까지 보정할 수 있는가?

- **V2 (Evidence/Diagnostic):** fixed low-rank basis보다 현재 step 방향과 d의 결합이 실제 response를 더 설명했다. Ouro의 geometry operator는 exact-prefix window에서 Jacobi 평균 3.77→2.44 round(1.4B)까지 수렴을 앞당겼다. Huginn은 operator가 긴 전파에서 실패하고 depth-aware E1 schedule이 유리했다. Dory는 zero/Jacobi 충분.
- **V3 (Evidence):** 큰 correction과 작은 correction의 regime 혼합, even/odd 비선형성, 관측 direction span 부족, 긴 lane 누적이 원인. Ouro linear/odd + retraction `ret_a_lin_urxp`의 3-round는 같은 round의 best path 대비 KL 0.49/0.54배(exact-prefix). Huginn은 같은 budget의 serial path와 같거나 못했다. Own-cache에서 exact-prefix의 Huginn suffix 우위가 9–16배 악화되므로 cache 검증을 추가.
- **V4 (Evidence):** Huginn prelude/adapter/coda 분석: 고정 입력 e는 response 차에서 소거, 관측 가능한 저비용 `W_h d`가 일부 방향 설명. 그러나 벡터 fit이 rollout 우위를 만들지 않음. **v2 cos .93은 oracle c-pair 기준이고 관측 d-pair cos .242**라는 정정. Last KV sharing이 Huginn cache drift를 억제했고, protected tail은 같은 serial suffix와 동치. Ouro는 stale terminal bank 하나를 재계산하는 ^K로 cache drift 제거 가능하나 call 증가로 native보다 느림; fused refresh는 당시 proxy뿐. Dory 2-loop는 1024-token에서 기준 초과, 3-loop/full KV가 당시 장문 대안.
- **V5 (Evidence):** Huginn on-policy Whd adapter의 local 오차 개선(0.843 vs 1)에도 operator spectral gain 약 2로 rollout KL 162–199× 폭주. Damping/cap 및 재적합은 일부 window KL 18–19% 개선했으나 절대 이득 작고 B1 latency 12–25% 증가. 기본 Jacobi. Ouro no-refresh full bank + stale terminal은 B1 native 대비 1.11/1.12×이나 B4~B16 등에서는 손해; f2l/fl 공유와 새 KV 외삽/ridge/low-rank correction의 own-cache 우위 없음. 소규모 AR pilot은 CI가 넓고 동등성 증명 아님. Dory zero/Jacobi.
- **Negative decision:** 범용 새 operator를 모든 모델에서 이기도록 계속 fit하지 않는다. 모델별 관측 정보가 제한되고, 오차 norm/response fit이 좋아도 trajectory와 token 분포가 나빠질 수 있다.

**연구자의 방향 전환:** Ouro는 첫 KV 보호/마지막 loop 실제 실행의 신뢰를 우선 검토하고 refresh-free last KV를 연구한다. Huginn은 prelude, coda 등 다른 관측 정보에서도 복잡한 corrector가 실패하면 Jacobi를 허용한다. Corrector를 잠정 고정하고 정책으로 넘어간다.

### R4. Policy V1 (12-10) — PPL, Recovery-aware Tolerance, Stride

[결과](RESULTS_POLICY_V1.md) · [PPL](findings/policy_v1_ppl.md) · [interaction](findings/policy_v1_interaction.md) · [oracle](findings/policy_v1_recovery_oracle.md) · [tolerance](findings/policy_v1_tolerance.md) · [system](findings/policy_v1_system.md)

**질문:** Corrector를 잘 선택하면 더 넓은 W/큰 S/작은 K를 안전하게 쓸 수 있는가? 현재의 residual이나 예측된 recovery로 token별 commit을 결정할 수 있는가?

- Signed relative PPL은 근사가 일부 정답 풀이의 확률을 높인 경우 손해를 상쇄한다. KL·positive ΔNLL·p99·MM도 측정해야 함.
- Huginn에선 corrector@K가 matched W8에서 Jacobi@K+1을 이기지 못했다. Ouro ret은 큰 window에서 KL을 줄였지만 최적 static의 rounds는 줄이지 못함.
- Recovery-aware 위험 모델은 norm+depth만보다 offline 예측력이 높았지만, 그 자체로 좋은 action은 아니었다. Cache map의 품질 바닥이 tolerance 개선을 가린다.
- **실패 gate:** Huginn T6는 12→10.42 rounds(13.2% 감소), positive ΔNLL 33% 악화, eager 38.7 ms vs static graph 24.0 ms. Ouro +1% PPL 기준 절감은 calibration에서 exact static이 우연히 선택된 비교이며 더 강한 3-round static 대비 실제 rounds 이득 아님. 사전 gate(tail 악화 없음 + round/latency 또는 gap 개선) 불충족.
- **Decision:** static baseline 유지. 단순 residual tolerance보다 실제 commit 후 위험과 비용을 보는 것이 맞지만, 실행기의 host sync/CUDA graph 비용과 충분한 cal을 해결하기 전 adaptive 우위를 주장하지 않는다.

### R5. 12-15 CSR V1 — Corrector × Safe Stride, actual commit recovery, KV

[결과](RESULTS_CSR_V1.md) · [architecture](findings/csr_v1_architecture.md) · [corrector](findings/csr_v1_corrector.md) · [round/stride](findings/csr_v1_round_stride.md) · [recovery](findings/csr_v1_recovery.md) · [KV mechanism](findings/csr_v1_kv_mechanism.md) · [rollout](findings/csr_v1_rollout.md)

대화에서 두 Technique를 연결하려고 했다: T1은 병렬 응답 보정, T2는 안전하게 commit하는 stride. "초반 잘못된 state로 F를 돌린 뒤 후반 S1에서 왜 품질이 회복하는가?"의 답을 모델 자체 회복과 corrector 효과로 분리.

- **Corrector:** architecture-aware skip-path direction + 공통 basis가 one-step residual 13–37% 감소(Huginn/Ouro), 하지만 K round corrector가 K+1 Jacobi를 넘지 못함. Huginn undamped rollout 붕괴(relPPL 3.4–4.1e3). Damping하면 Jacobi 수준.
- **Stride:** 지역적 `S_max(KL≤1e-3)`는 Huginn W8 K1에서 ~8, Ouro는 ~K, Dory K1 3.3/K2 3.9. Safe stride는 corrector보다 남은 모델의 self-recovery에 의해 좌우된다.
- **Recovery:** Huginn ~0.75/loop, Ouro 방향 선택적(2.6B random 확대), Dory ~0.13/loop. Local safe와 실제 repeated approximation 구분.
- **KV:** hidden 회복이 과거에 저장된 KV를 소급 수정하지 않는다. 한 approximate token의 영향 +64까지 관찰되며 해당 bank native 교체 시 제거. Huginn 8:3+에서 KV-only ≈3× hidden-only(이 특정 schedule); Ouro s13_12에서 terminal refresh로 stale KV error 제거, 4:2에서 hidden+KV 상호작용 super-additive. 모든 설정에 하나의 비율을 일반화할 수 없다.

**Decision:** 실제 commit error와 hidden/KV 2×2 교차 대조를 우선하고 refresh-free KV 방법·repeated recovery를 연구한다. Local corrector 우위만으로 stride 이득을 주장하지 않는다.

### R6. 12-16~17 LF V2 — Refresh-free KV + 반복 근사 + joint schedule

[결과](RESULTS_LF_V2.md) · [KV dynamics](findings/lf_v2_kv_dynamics.md) · [KV methods](findings/lf_v2_kv_methods.md) · [repeat](findings/lf_v2_repeated_recovery.md) · [propagation](findings/lf_v2_propagation.md) · [joint](findings/lf_v2_corrector_stride.md) · [integration](findings/lf_v2_integration.md)

- **Huginn:** last input→final state의 norm/projection delta로 추가 refresh 없이 KV 개선. 그러나 Phase 1은 CORROP V4부터 존재한 Last-sharing 기준선을 누락했고 이를 정정했다(Last가 projection만보다 더 좋음). Last-sharing + projection 개선은 smaller R에서 유효. Phase 4(128문서) R8 KL .021, relPPL +1.1%, 3.5×; R11 .0065, +0.3%, 2.7×(당시 측정).
- **중요한 반례:** Last map에서 cold fold와 serial suffix는 같은 결과(KL ratio .999)인데 fold가 더 많은 eval을 사용. K=1 fold와 sequential path 동치. Huginn direction-corrector가 2~3 round 뒤 방향을 잃어 더 나빠짐.
- **Ouro:** 첫 loop 보호가 필수. 이후 정확한 loop에서 실제 fold 오차 gain .36이지만 같은 크기 random은 1.4B .8, 2.6B 1.5. 3-round 1:1/3:2 + hidden correction은 같은 round의 skipping보다 KL 21–34% 개선(크기와 방향 구분); 2-round는 실패. 일부 KV를 native로 바꾸면 오히려 악화되는 것은 approximate query와 bank 상태가 불일치하는 경우이다. 큰 개선으로 보였던 일부 arm은 실제로 틀린 lane을 버린 효과.
- **Correction:** "Ouro는 KV보다 hidden이 문제"라는 당시 진술은 해당 2-round joint intervention에 한정된다. 이후 V3–V6에서 bank-sharing floor와 stale terminal V도 독립 문제임이 확인된다.

**Decision:** 반드시 동일 map/실행 engine의 serial path를 포함하고 물리 공유, shared attention, lane pruning으로 비용을 분리. BF16 recovery 진단·coda 기록 오류 재측정, adaptive dev 결과 정정도 원본 문서에 남겨둠.

### R7. LF V3 — Information-aware correction & system

[결과](RESULTS_LF_V3.md) · [map contract](findings/lf_v3_kv_contract.md) · [corrector ceiling](findings/lf_v3_corrector_ceiling.md) · [probes](findings/lf_v3_informative_probes.md) · [system](findings/lf_v3_system_bottleneck.md) · [physical KV](findings/lf_v3_physical_kv.md) · [shared attention](findings/lf_v3_shared_attention.md) · [pruning](findings/lf_v3_lane_pruning.md)

- Loop마다 입력 e/공유 weights·같은 bank map·같은 state이면 같은 함수. Cold identical lanes은 새로운 정보 없음. K-round fold ≡ K-loop serial(해당 조건과 executor에서 확인).
- 기존 operator가 보는 deployable response span의 oracle 상한은 Huginn 6–9%, Ouro ~1%, Dory 5–11%; round-specific도 ≤16%. **정보가 부족한 방향을 계수만 바꿔 복원할 수 없음.**
- Huginn `pfs`(previous final warm start + secant)가 같은 F=8에서 KL −13/19/22%(nat/sol/long), latency +16%. 실제 시작점 정보의 가능성은 확인했으나 비용 대비 한계.
- Ouro First+Last primary map은 중간 bank 읽기 손실이 크고 linear bank adapter 실패. Bank 하나를 더 둔 P=3은 손실을 1/3–1/4로 줄임. 당시 공유 기본값은 잠정 선택.
- System에서는 물리 공유·사전할당·CUDA graph·Triton attention·pruning의 효과를 분리했다. Native 최대 throughput 대비 Huginn 15.1×, Ouro14t/26t 7.5/6.4×, Dory 3.4×는 **engine+memory+depth 선택이 함께 만든 최대-batch 비교**이며 parallel corrector 단독 speedup이 아니다.

**Decision:** New information이 있는 lane만 사용하며, 시스템 최적화와 알고리즘 이득을 별도 비교한다.

### R8. LF V4 — Self-recovery-driven inference (12-18~)

[결과](RESULTS_LF_V4.md) · [framework audit](findings/lf_v4_framework_audit.md) · [기전](findings/lf_v4_recovery_mechanism.md) · [methods](findings/lf_v4_model_methods.md) · [batch frontier](findings/lf_v4_batch_frontier.md)

**감사:** V3 pfs quality/timing 의미 불일치(.first/.fc)를 수정, lx가 실제 no-op인 것 확인→실제 입력을 사용하는 lxe, arbitrary selected depth grouped executor PhysEngine4, 동일 compile 처리. 이 비교에서 algorithmic gain과 native framework 차이를 구분한다.

| 모델 | 회복을 만드는 개입 증거 | 당시 권장 경로 | 한계 |
|---|---|---|---|
| Huginn | e 제거 시 gain>1, history 제거 후에도 수축 유지. ρ≈.73/loop, 측정 방향 간 차이 작음 | last-map serial r + 작은 R에서 lxe | r≥16에서 shared-KV floor, 복잡한 pfs는 같은 지연 serial에 지배 |
| Ouro | history 제거 시 회복 사라짐. act/tan 0.17–0.42 vs random 0.59–1.5 | 실제 state 경로, P3/bank 및 path013(3 calls) | 2-round ≫ 4-loop KL, 학습된 선형 p3도 실패 |
| Dory | L2Norm/보간 구조가 first layer 섭동을 ~0.1배로 줄임 | r2, last map, no corrector | nat panel 개선 미재현, 이전 장문 full-KV 결과와 조건 구별 |

V4에서 "Ouro 2-round 품질 보존 불가능"이라고 썼지만 **당시 평가한 predictor/corrector 및 정보 조건 범위의 negative**이다. 모든 가능한 알고리즘에 대한 이론적 impossibility는 아니다.

**Decision:** Self-recovery의 원인을 확인한 뒤 실제 필요한 계산량을 줄이는 쪽으로 전환. Huginn의 e에 대한 기전과 마지막 correction, 실제 multi-lane 정보, Ouro KV/방향 회복을 다음 질문으로 좁힌다.

### R9. LF V5 — Recovery-guided Parallel Folding (12-20)

[RESULTS_LF_V5](RESULTS_LF_V5.md) · [Q1 injection](findings/lf_v5_q1_injection_geometry.md) · [Q2 late](findings/lf_v5_q2_late_correction.md) · [Q3 Approx KV](findings/lf_v5_q3_approx_kv.md) · [Q4 parallel](findings/lf_v5_q4_parallel_information.md) · [Ouro bridge](findings/lf_v5_ouro_corrector_bridge.md) · [frontier](findings/lf_v5_frontier.md)

이때 대화에서 다음 네 질문을 핵심으로 정했다.

**Q1. Huginn의 회복은 무엇이 만드는가?**
- e의 크기는 수축률(0.5e=.90, e=.73, 2e=.52)을, e 방향은 수렴하는 attractor를 바꾼다. e 방향으로 매번 state가 이동하는 것이 아니다. `W_e e`와 update가 후반에는 거의 정렬되지 않았다.
- 초기 오차는 크게 감쇠하나 late 오차는 남는다(D28 .23, D31 .65배). 이것이 late correction의 동기이다.

**Q2. 보정은 언제 해야 하는가?**
- 깊이 초기부터 계속 보정하는 것보다 마지막 실제 round 직전 **late-only 결합**이 좋았다. 이후 실제 F를 한 번 적용하면서 결합의 어긋난 상태를 회복할 수 있다는 해석. Terminal-only Aitken/완화/e-homotopy 실패. Test l2q8/serial r8 KL ratio .84 nat / .80 sol.

**Q4. V5에서 처음 확인한 genuine parallel lane의 의미 (Q3을 이해하기 위한 전제).**
- 이전 cold folding은 동일 입력으로 동일 F를 실행해 중복 정보뿐이었다. 새로운 predictor는 미래 상태를 더 복잡하게 외삽하기보다 **시작점을 다르게 구성**한다.
- s0 = 현재 토큰의 native 시작 상태(해당 suffix 실행의 입력), pf = 이전 토큰의 확정된 최종 hidden. 두 시작점을 각각 R-1 round 전개한 뒤 last actual round 직전 응답/잔차 기반 aaL(Anderson-type)을 결합하고 실제 final F를 실행한다. R8의 경우 8 sequential rounds에 15 lane evaluations(8 serial vs 15 fold).
- 동일 lane 2개/serial KL ratio 1.001(구현 통제), 다른 token pf/serial .968/.911, 올바른 s0+pf .840/.804. 올바른 pf/다른 pf .868/.882 → 관련 있는 이전 토큰 정보가 있는 결과이다.
- Hidden/KV 결합 l2qx8/serial r8 .758/.730 (nat/sol). 다만 serial r9보다 KL이 높다. 측정 시간 기준 B2–B32에서 V5 serial frontier 대비 4–22% 낮은 KL, B1에서는 6–11% 높음(R8 중심). **동일 round 이득은 동일 latency 이득과 다르다.**

**Q3. Approximate KV — 왜 hidden correction만으로 충분하지 않은가?**
- 근사 입력으로 backbone을 실행하면 그 과정에서 생성된 K/V 역시 근사다. 최종 hidden을 뒤늦게 정확히 만들어도 이미 생성한 bank는 자동 수정되지 않는다. 다음 token의 attention이 오래된/근사 bank를 읽는다.
- Huginn r8 test: serial KL .0255/.0214, +lxe .0227/.0192, lane .0214/.0172, lane+lxe .0193/.0156(nat/sol). 서로 다른 오차 경로에 작용해 결합 이득. lxe 자체는 작은 KV projection 보정이지 전체 refresh가 아니다.
- Ouro P3 sharing 자체가 4-loop serial에 10–16배 KL. 2-round에서 oracle hidden을 넣어도 stale bank 때문에 same-map seq 대비 약 3배가 남음(.041–.045 vs .013). Last-bank 1차 K/V 복원은 layer0만 정확히 해도 무효, 전 layer 보정은 악화.
- 그렇다고 Ouro 2-round 실패를 **KV 단독 문제**로 결론 내릴 수 없다. V5 2-round에서 모든 deployable hidden method가 path03과 비슷하고 4-loop 품질에 크게 못 미쳤다. KV와 hidden을 교차 대조해야 한다(후속 V6).
- Full KV 3-round에서 ret/jac .57–.80, 방향 기반 correction의 효과 재현. P3에서는 path013보다 같거나 나쁘고 더 느렸다. Negative: 2-round Folding과 Approximate KV 모두 당시 목표 미달.

**대화의 Decision (12-21):** Huginn의 발견을 여러 R/batch/context/통제에서 재현해 robust 결론 도출. Ouro에서는 예전의 **direction-aware recovery/correction 발견**을 살려 exact/approx KV별 회복·실제 correction·KV 근사 방법을 재검증. 학습은 마지막 수단이며 lightweight predictor/corrector 한정(동결 backbone). 이 범위를 V6에 [계획](docs/LF_V6_ROBUST_FOLDING_DIRECTION_AWARE_KV.md)으로 커밋(90c8636), AGENTS에 등록(9e60789).

### R10. LF V6 (12-21~22) — 최신 중간 결과: 가설의 개선 및 반례

**상태: 진행 중, dev/fit 및 독점 H200 timing 결과만 기록.** [계획](docs/LF_V6_ROBUST_FOLDING_DIRECTION_AWARE_KV.md) · [RUN_STATUS](RUN_STATUS_LF_V6.md) · [스냅샷 커밋](https://github.com/heonniy/Loop-Folding/commit/c6f30f7dc96f610c0a82365479ccf1b506ef361b).

#### Huginn H1/H2: 병렬 lane 성공에서 더 단순한 predictor로

[Predictor](findings/lf_v6_huginn_predictor.md) · [Corrector](findings/lf_v6_huginn_corrector.md)

**Diagnostic (not final test):**
- s0와 pf lane의 최종 오차 cos .47–.54, 공통 에너지 .73–.76. aaL과 oracle 가중치 차이는 작고, aaR/clip/다른 solver는 거의 같은 결과. 세 번째 pf 계열 lane과 early lane freezing은 새 정보를 충분히 만들지 못하거나 악화.
- 핵심 반례: `x_start = w*s0 + (1-w)*pf`에서 출발하는 **단일 lane mix**가 2-lane late combination과 거의 같음. 단순 0.5 혼합은 별도 lane을 돌리지 않으므로 serial+lxe와 실측 비용 동일(≤0.5% 차).
- R8 dev nat/sol KL ratio mix/serial+lxe = .869 [.836,.904] / .739 [.688,.793]. R6 .824/.755; R7 .843/.717; R9 .877/.756. Long R8 .844 [.815,.873]. R≥12 이득이 작아지고 R14–16은 추세상 열위(불확실). R8 ctx2048 B1/B8/B32 latency serial+lxe 13.83/18.89/31.33 ms vs mix 13.87/18.93/31.31 ms; V5 l2qx8 14.69/19.57/32.33 ms.
- 해석 후보: V5의 효과는 단순한 ensemble보다 **서로 다른 시작점의 공통/비공통 오차 구조와 attractor 근처로의 시작점 보간**에 기인한다. 시간이 지날수록 self-recovery가 시작점 정보를 지우므로 작은 R에서 유리하고 큰 R에서 pf bias가 이득을 잠식. 두 구현의 정확한 함수 동치나 모든 경우의 전역 선형성은 주장하지 않는다.
- **현재 후보:** warm-start mix + lxe, R별 mix weight; 여러 lane을 유지하는 것보다 비용 효율적. 하지만 serial R+1을 품질로 넘지는 못함. 독립 test, R별 weight freeze, long/panel/timing 확인 전 final 아님. 학습 게이트는 Huginn에서 열지 않음.

#### Huginn H3/H4: KV는 V와 첫 layer 중심, lxe는 완전한 해결 아님

[Huginn KV](findings/lf_v6_huginn_kv.md)

Same-map conditional exact hidden/K/V 2×2, dev16 N128. R8 nat serial .0282→lxe .0246; exact K .0245, exact V .0205, exact KV .0181, exact hidden .0132, both .00281(map floor). lxe는 exact-KV로 가능한 감소의 29–36%만 회수, V는 KV 개선의 70–76%, layer0는 54–66% 설명(상호작용 있어 단순 가산하지 않음).
- lxe가 hidden 오차의 영향을 받으므로 mix 개선이 KV에도 도움을 줄 수 있음. Lane의 secant KV response는 lxe에 비해 새 정보가 부족(secx ≈ lxe). R·K/V별 gain sweep(H4)은 진행 중.
- Open: R-dependent gain, 첫 layer V 별도 보존의 실제 메모리-품질 trade-off, depth/panel 및 fresh test.

#### Ouro O1: 방향 선택적 회복이라는 관찰은 여전히 강하다

[Direction recovery](findings/lf_v6_ouro_direction_recovery.md)

FP32 matched-norm perturbation, 1.4B nat d1/d2 tan gain .14/.18, random .70/.63, ret의 actual error d2 .18. 2.6B d1 tan .11, random 1.39. Exact full history, P3, approximate history에서 d1 tan .13–.14로 비슷하지만 history 제거 시 tan .85, random 1.60, d2 input error 2.18. 즉 **history 존재가 회복에 중요하고, 측정 범위에서 history 정확성은 gain을 크게 바꾸지 않는다.**
- 3-round ret은 남은 실제 loop가 제거하기 좋은 tangent 방향에 오차를 놓는 것으로 해석된다. 1.4B dev jac KL .0403→ret .0269. 방향을 맞히는 correction의 기전은 유효하지만 latency frontier에서 이기는지는 별개.
- 2-round 마지막에는 남은 loop가 없다. 그 시점의 방향 오류는 회복되기 어렵다. Oracle 방향 sweep에서 1.4B nat r=.25 trajectory .0253, matched random .0737, tangent .0730, correction direction .452; c=.156. 같은 크기라도 방향은 매우 중요.

#### Ouro O3: "KV가 주 문제인가?"를 두 문제로 분해

[Ouro KV](findings/lf_v6_ouro_kv.md)

1. **KV map 자체의 오차.** Fullt(4-loop full bank) vs seq(4-loop P3)에서 1.4B nat KL .00076→.0112(15×), 2.6B .00074→.0106(14×). 같은 엔진 latency 차이 ≤0.3%, P3는 KV memory 25% 절감. 메모리 제약이 없다면 full KV가 강한 기본 대조군.
2. **2-round 내부의 근사 hidden 및 stale bank의 오차.** 1.4B nat c=.156, exact K=.151, exact V=.108, exact KV=.0972, exact hidden=.0541, both=.0124. KV를 정확히 해도 큰 hidden 오차가 남고 hidden만 맞춰도 KV floor보다 큼. Full map c=.153으로 2-round 자체 손실은 거의 그대로.
3. V가 exact-KV 개선의 ~50–81%를 설명한 주요 성분이고 layer 전체에 분포. 2.6B sol에서 정확 K만 교체하면 악화되는 반례도 있음. Approximate KV가 회복 gain 자체를 실험상 무너뜨리지는 않으나 출력에 직접 손해(및 상호작용)를 만든다.

**현재 판단:** Ouro KV가 중요한 문제라는 기존 대화의 관찰은 지지되지만, 2-round 전체 실패의 더 큰 병목은 hidden 입력/응답 정보 부족이다. V를 보존하고 K만 공유하는 split-map은 후보(oracle 상한 근거), 실제 물리 구현 및 closed-loop test는 미실행. 아직 deployable KV corrector 성공 없음.

#### Ouro O2: 방향 aware corrector, 제한된 학습까지 시험한 이유와 실패

[Corrector](findings/lf_v6_ouro_corrector.md) · [Training gate](findings/lf_v6_training_gate.md)

- Training-free affine interpolation/response span: R1 causal 특징으로 2-round 입력 x2/x3의 oracle linear span 상대오차 .68–.92; R2에 추가 F3(h1) 정보가 생기면 .21–.55이나 이미 늦다. Post-R2 최종 오차와 7개 관측 방향 |cos| .07–.18, oracle projection 개선 4–7%에 불과. 건너뛸 step과 이전 step cos −.07~.06.
- **제한적 마지막 수단 학습 (dev, 실패):** 게이트에 따라 동결 backbone의 5.77M parameter 예측기(1.4B의 .41%, 2.6B의 .22%), 3 seed dir loss와 MSE/linear 대조. 1.4B nat KL ratio 1.165–1.178; 2.6B nat 1.468–1.513; sol 1.4B 4–5% 감소, 2.6B 악화/불확실. MLP가 ridge/linear 대조를 넘지 못함. 자기 history에서 offline과 거의 같은 입력 오차라 이번 설정에서 on-policy shift가 주 원인으로 보이지 않음. 수직 오차 비용이 궤적 방향 감소 이득을 상쇄.
- **해석 제한:** 평가한 causal 관측량과 모델/손실의 정보 병목이라는 증거다. "다른 정보/비선형 함수도 원리적으로 불가능"하다는 증명은 아니다. 학습 arm은 사전 실패 gate에 따라 Method 후보에서 제외; Huginn 학습 없음.
- **측정 frontier (1.4B nat, ctx2048 B1):** fullt 4 rounds .00076 /15.92ms; path013 3 rounds .0258/11.94ms; d4c 2 rounds .147/9.07ms; path03 2 rounds .150/8.01ms; V2 ret P3 3 rounds .0269/19.85ms. Ret은 같은 schedule의 Jacobi보다 낫지만 overlap/live slot 비용 때문에 optimized 4-loop full보다 느림. System 동일 비교에서는 path/serial이 강하다. V6 dev에서 2-round d4c도 path03 대비 품질 이득 작고 속도 열위. O4 path 선택은 진행 중. 2.6B B32 ctx4096 4-loop OOM 사례 포함.

**V6 결론의 현재 수준:** Huginn은 training-free mix+lxe의 **dev 가설**이 가장 강하고, Ouro는 방향 회복 기전은 재현됐으나 2-round corrector/learned predictor/refresh-free KV correction의 성공이 아직 없다. Full KV / 3-loop path 및 메모리 제약별 정책이 현재 강한 대조군이다. Fresh test 후 판단을 갱신할 것.

## 3. Finding registry — 모델별로 무엇을 기억해야 하는가

| ID | Finding | 증거 / 적용 범위 | 현재 상태 |
|---|---|---|---|
| F01 | Depth reduction의 손해는 모델마다 다름; Ouro에서는 길이·cap 비용 중요, Huginn D8 cliff, Dory 둔감 | Cat0 held-out | supported |
| F02 | 작은 batch에서는 depth-parallel eval headroom, 큰 batch/ctx에서 감소 | oracle/실측 timing, C0 및 CORROP 이후 | conditional |
| F03 | Exact-history 미래 상태 외삽은 constant보다 자주 나쁨 | Cat1 4 models discovery | supported, 새 시작점 predictor와 구별 |
| F04 | 실제 error의 크기와 방향, output margin, depth가 별도 위험 축 | C1F FP32/perturbation, V4–V6 | supported, 전역 보장 아님 |
| F05 | Huginn 주입 e가 수축/attractor에 영향; 초기 오차는 남은 F가 회복 | V4/V5 개입·V6 geometry | supported in measured regimes |
| F06 | Ouro recovery는 history attention + 방향에 선택적 | CSR/V4/V6 exact/approx/no-history 개입 | reproduced diagnostic |
| F07 | Dory 강수축, complex corrector 불필요 | Cat1, CORROP, V4 | supported; 장문 KV/quality 조건 |
| F08 | Local response fit이 closed-loop convergence/round 개선을 보장 안 함 | CORROP/CSR/Huginn | supported |
| F09 | Cold identical shared-map lanes는 serial과 동치, K=1 folding은 skipping과 동치 | V2/V3 통제 | supported under same-state/map conditions |
| F10 | Huginn 서로 다른 정보의 lane이 실제 같은-round 품질 개선 | V5 independent test | supported; latency 조건부 |
| F11 | Huginn 단일 시작점 mix가 lane 이득 대부분을 더 싸게 얻을 수 있음 | V6 dev/long/timing | provisional |
| F12 | KV error는 hidden self-recovery와 별개; own-cache에 남고 상호작용 | CORROP V4–V6, CSR 2×2 | supported |
| F13 | Huginn Last map, lxe; layer0 V가 유력한 개선 지점 | V4–V5 test, V6 dev oracle | sharing/lxe conditional; 새 bank 미검증 |
| F14 | Ouro P3/First+Last 공유 손해, terminal V 및 hidden/KV 교차 오류 | CORROP, V3–V6 | supported; split map open |
| F15 | Ouro ret 3-round에서 방향 correction 효과 | CORROP V3/V5 replay, LF V2/V5, V6 | supported same-schedule; not system superiority |
| F16 | Ouro 2-round 실패는 현재의 causal 입력/응답 정보 부족 + KV 손해 | LF V2–V6; learned dev negative | supported negative for tested arms only |
| F17 | Adaptive tolerance는 사전 등록 tail/latency gate 실패 | Policy V1 | rejected in tested implementation |
| F18 | 물리 shared bank, pruning, optimized kernels 각각 이득 다른 원천 | V3–V4 system | supported; not pure folding gain |

## 4. Negative results & corrections — 다시 같은 실수를 하지 않기 위해

| 시도/문제 | 실제 실패 또는 한계 | 다음 조치 / 교훈 |
|---|---|---|
| Linear/mean/2nd order / cross-token update extrapolation | overshoot/회전; 대부분 constant 열위 | 미래 step extrapolation보다 시작점 개선과 causal 정보 |
| Picard drift 누적, scalar identity propagation | coherent error 누적 및 발산 | Jacobi/state baseline; propagation 길이·방향 제한 |
| Geometric/low-rank/operator fit, Huginn Whd/Anderson/Broyden | local fit 증가가 rollout 붕괴 또는 latency 증가; 일부 작은 regime 개선 | 동일 schedule 실제 own-cache, strong serial 대조; 범용 operator 억지로 주장 안 함 |
| prelude/coda/adapter 관측 신호 | 관측 d-pair 상한 작음; oracle cos를 deployable 지표로 오해한 기록 정정 | oracle feature 금지, 관측량/time-of-availability 명시 |
| Protected tail / all-lane execution | 같은 map에서 serial과 동일하거나 불필요 eval | path pruning 및 genuine information control |
| Exact-prefix only | own-cache에서 품질 악화, early exit KV 부재 | own-cache teacher forcing, cross-token KV sanity; AR는 별도 |
| Ouro ^K full refresh | 오차는 제거하나 호출 추가로 느림 | 진단 control, refresh-free 목표 유지 |
| Ouro First+Last/P3 공유 / layer0·secant·ridge·low rank KV 재사상 | full 대비 손실, 일부 vector fit에도 closed-loop 실패 | full baseline, V 우선 보존의 실제 구현/메모리 비교 |
| Huginn V2 phase 1 baseline 누락 | prior Last-share가 projection-only보다 좋음 | baseline 재사용·정정 기록, same-map+lxe 비교 |
| BF16 small perturb / coda 누락 / V3 lx no-op / quality-timing 의미 불일치 | 일부 진단 무효·과대 해석 위험 | FP32 진단, 버그 경로 격리 및 rerun, 동일 execution semantics |
| Tolerance risk predictor | round 절감에도 tail/실측 latency 손해 | 사전 metric/비용 gate, static 유지 |
| Huginn V5 2-lane, early freezing, 더 많은 lane | V5 test true lane gain이나 B1 열위; V6 dev mix가 비용상 유리, life1–4 악화 | 항상 serial+lxe 및 single-mix 통제, fresh test |
| Ouro learned predictor last resort | dir loss도 nat 악화; linear에 지배, 수직 오차 | 훈련 arm 제외, backbone frozen; 새로운 입력 정보 없이는 확대하지 않음 |
| 모든 모델에 하나의 최종 method | 회복/깊이/cache 특성이 서로 다름 | 공통 분석·선택 protocol, 모델별 실행 구성 |

## 5. Research decision log (대화 의사결정의 보존)

| RD | 당시 결정과 이유 | 지금의 적용 |
|---|---|---|
| RD01 | 12-03 Category 0의 KV RQ는 제외, full/reduced 품질과 GPU headroom 두 실험만. Category 1은 상세 trajectory/dynamics. | 완료 역사로 보존; 동기와 기여를 혼동하지 않음 |
| RD02 | Numerical correction은 Looped dynamics에서의 원인을 확인하고 선택. | constant/Jacobi/serial 강한 baseline 유지 |
| RD03 | Good predictor / good corrector가 필요한지부터 검증. 크기·방향·최종 output을 분리. | C1F의 error-chain 및 V6 predictor/response span |
| RD04 | CORROP 후 Huginn 새로운 방향 정보를 찾되 무거운 operator 탐색은 중단 가능. Ouro direction 회복 관찰 유지. | Huginn V6 mix, Ouro ret mechanism; solver 성능과 method 채택 분리 |
| RD05 | Refresh-free KV 우선. Ouro first/last 보호, Huginn Last, Dory Last 가설은 비교 후보. | V3–V6의 실제 결과에 따라 Ouro full KV 우선으로 재평가. 가설을 결론으로 고정하지 않음 |
| RD06 | Policy는 좋은 tolerance보다 actual commit → recovery → safe stride의 인과 연결. | Policy gate 실패 인정, CSR local/global 및 2×2 확장 |
| RD07 | Genuine parallel lane은 강한 serial/selected-depth 대비 추가 정보가 있어야 한다. | V5 identical/wrong-token control, V6 mix 반례 및 matched-time frontier |
| RD08 | 12-21 사용자 승인 V6: Huginn을 robust하게, Ouro에서 방향-aware correction과 KV, 최후 lightweight training만. | [V6 계획](docs/LF_V6_ROBUST_FOLDING_DIRECTION_AWARE_KV.md), [AGENTS](AGENTS.md). Training gate 기록; backbone 학습 안 함 |
| RD09 | 이후 결과 보고는 왜 이런 결론인지 설명, 성공만 선정하지 말 것. | 이 문서 및 각 findings의 failure/correction 유지 |
| RD10 | 최종적인 성공은 품질 제약 아래 measured latency, memory, compute와 AR 품질 개선. | 아직 통합 최종 Method lock / 대규모 AR 증거 없음 |

## 6. Open questions & next evidence gates

아래는 **미해결 질문**이며 새 실험 실행 명령이 아니다. 실제 작업 범위는 연구자가 승인한 [V6 계획](docs/LF_V6_ROBUST_FOLDING_DIRECTION_AWARE_KV.md)과 [AGENTS](AGENTS.md)를 따른다.

| 우선 | 남은 질문 | 성공/실패를 가를 대조 |
|---|---|---|
| 1 Huginn | warm-start mix + lxe가 독립 test에서도 작은 R에서 robust한가? 얼마나 많은 순차 계산을 대체하는가? | serial **+lxe** R 및 R+1, 동일 map·engine·latency, s0/pf/shuffled/mix, fresh family test/long/B1–32, PPL/tail/top1/KL |
| 2 Huginn | R별 mix coeff와 KV gain, V/layer0 선택의 이득이 유지되는가? | heldout calibration→freeze, exact conditional oracle는 상한만, 실제 저장 메모리 및 commit 비용 |
| 3 Ouro | 방향 선택적 corrector의 가치를 3-round 이하 비용에서 실제로 살릴 수 있는가? | full KV optimized 4-loop, path013 및 다른 path, ret vs Jacobi, 동일 map/elapsed time; O4 완료 후 비교 |
| 4 Ouro | KV V 중심 손해를 refresh 없이 줄일 수 있는가? | Full/P3/선택 bank/split K/V 실제 end-to-end 물리 map 비교; nested exact hidden/K/V 교차 및 long own-cache; 메모리 절감이 KL 손해를 정당화하는지 |
| 5 Ouro 2-round | 새 causal information을 얻지 않는다면 추가 predictor/corrector가 유효한가? | 이미 실패한 5.77M learned/linear/dir/MSE는 baseline; 새 정보나 비용 근거 없이는 무한 재탐색하지 않음 |
| 6 공통 | 좋은 local corrector/recovery가 실제 반복 stride 및 system 이득을 만드는가? | matched-quality static/serial graph, 실제 live lane/eval counts, multi-step own-history, calibrated tails |
| 7 최종 validation | Teacher-forced 품질이 실제 생성에서도 유지되는가? | 별도 승인된 free-running AR, accuracy+길이+truncation+총 loop work+TTFT/TPOT, 충분한 fresh task 수; 기존 소규모 pilot을 동등성 증명으로 쓰지 않음 |

### 결론적으로 남길 연구 내러티브 (현재 논문 주장 아님)

1. Looped inference 순차 계산에 dynamic redundancy와 hardware headroom이 있지만 단순 depth 축소/naive folding은 모델마다 다른 품질·비용 손해를 보인다.
2. 반복 실험으로 *오차 회복의 모델별 메커니즘*과 *저장된 KV의 독립적 역할*을 확인했다. 모델에 맞는 observable 정보의 선택이 핵심이다.
3. Huginn의 통제된 실험은 genuine lane 정보가 중요하다는 V5 결과에서 V6의 더 효율적인 단일 warm-start predictor 가설로 발전했다.
4. Ouro에서는 방향을 고려한 correction이 남은 loop의 self-recovery와 결합해 품질을 개선할 수 있지만, 현 2-round에서 관측 가능한 정보와 KV 근사 방식에 한계가 있다. Null result 자체가 설계 경계를 제공한다.
5. Method의 최종 가치는 동일 inference engine과 강한 serial/path/KV baseline에서 품질-지연-메모리 frontier로 입증해야 한다. **모든 모델에 공통 parallel corrector, Ouro 2-round full-quality 또는 V6 최종 성공은 아직 주장하지 않는다.**

## 7. 재현 및 원본 자료 탐색

이 표에 있는 계획/결과는 서로 다른 데이터·평가 범위·엔진 버전이다. 수치의 직접 cross-version ranking 금지.

| 단계 | 계획 / protocol | 주요 결과 | 실행 상태 |
|---|---|---|---|
| Cat0/1 | [README](README.md) | [RESULTS](RESULTS.md) | [RUN_STATUS](RUN_STATUS.md) |
| C1F | [Plan](docs/C1F_H200_EXPERIMENT_PLAN.md) | [F0](findings/c1f_phase_F0.md), [A](findings/c1f_phase_A.md) | [RUN_STATUS_C1F](RUN_STATUS_C1F.md) |
| CORROP V2 | [Plan](docs/CORRECTION_OPERATOR_SEARCH_H200.md), [literature](docs/CORRECTION_OPERATOR_LITERATURE.md) | [RESULTS_CORROP](RESULTS_CORROP.md), [final](findings/corrop_final.md) | [RUN_STATUS_CORROP](RUN_STATUS_CORROP.md) |
| CORROP V3 | [Plan](docs/CORROP_V3_STABLE_CORRECTION_H200.md) | [RESULTS](RESULTS_CORROP_V3.md), [final](findings/corrop_v3_final.md) | [RUN_STATUS](RUN_STATUS_CORROP_V3.md) |
| CORROP V4 | [Plan](docs/CORROP_V4_ARCHITECTURE_CACHE_H200.md) | [RESULTS](RESULTS_CORROP_V4.md), [cache](findings/corrop_v4_cache.md) | [RUN_STATUS](RUN_STATUS_CORROP_V4.md) |
| CORROP V5 | [Plan](docs/CORROP_V5_FINAL_CORRECTOR_H200.md) | [RESULTS](RESULTS_CORROP_V5.md), [decision](findings/corrop_v5_corrector_decision.md) | [RUN_STATUS](RUN_STATUS_CORROP_V5.md) |
| Policy V1 | [Plan](docs/POLICY_V1_PPL_RECOVERY_STRIDE_H200.md) | [RESULTS](RESULTS_POLICY_V1.md) | [RUN_STATUS](RUN_STATUS_POLICY_V1.md) |
| CSR V1 | [Plan](docs/CSR_V1_CORRECTOR_STRIDE_RECOVERY_H200.md) | [RESULTS](RESULTS_CSR_V1.md) | [RUN_STATUS](RUN_STATUS_CSR_V1.md) |
| LF V2 | [Plan](docs/LF_V2_KV_RECOVERY_JOINT_SCHEDULE_H200.md) | [RESULTS](RESULTS_LF_V2.md) | [RUN_STATUS](RUN_STATUS_LF_V2.md) |
| LF V3 | [Plan](docs/LF_V3_INFORMATION_AWARE_CORRECTION_SYSTEM_H200.md) | [RESULTS](RESULTS_LF_V3.md) | [RUN_STATUS](RUN_STATUS_LF_V3.md) |
| LF V4 | [Plan](docs/LF_V4_SELF_RECOVERY_DRIVEN_INFERENCE.md) | [RESULTS](RESULTS_LF_V4.md) | [RUN_STATUS](RUN_STATUS_LF_V4.md) |
| LF V5 | [Plan](docs/LF_V5_RECOVERY_GUIDED_PARALLEL_FOLDING.md) | [RESULTS](RESULTS_LF_V5.md) | [RUN_STATUS](RUN_STATUS_LF_V5.md) |
| LF V6 | [Plan](docs/LF_V6_ROBUST_FOLDING_DIRECTION_AWARE_KV.md) | [H predictor](findings/lf_v6_huginn_predictor.md), [H corrector](findings/lf_v6_huginn_corrector.md), [H KV](findings/lf_v6_huginn_kv.md), [O recovery](findings/lf_v6_ouro_direction_recovery.md), [O corrector](findings/lf_v6_ouro_corrector.md), [O KV](findings/lf_v6_ouro_kv.md), [training gate](findings/lf_v6_training_gate.md) | [RUN_STATUS](RUN_STATUS_LF_V6.md), 진행 중 |

### 이후 업데이트 양식

새로운 run이나 중요한 연구 대화가 끝나면 기존 기록을 지우지 말고 여기에 append한다.

- Date / version / commit / evidence path:
- 이전 질문과 기존 근거:
- 대조군 및 실험 조건 (split, precision, map, exact/own-cache, 비용):
- 관찰 (수치와 범위):
- 반례 / 실패 / 버그 / 실행 안 된 것:
- 해석 (증거와 가설 분리):
- Decision (유지 / 변경 / 보류), 다음 falsifiable RQ:

**Change log**
- 2026-12-22: 대화 회고 및 Cat0/1–LF V6 dev 증거를 통합. V6는 진행 중으로 남기고 독립 test/최종 결론 미확정. 기존 실험·코드 변경 없음.
