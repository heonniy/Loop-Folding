# LF V7 — Full KV, Sliding Window, Extrapolation Oracles and Recurrent Error Recovery

2026-12-23 KST · 실험 계획 / 코딩 에이전트 인계 · 기준 커밋 `d25dcae` · `exp/cat1f-error-profiling-h200`

이 문서는 실행 전 계획이다. 아래 표는 측정할 조건이다. 과거 결과를 V7 결과로 인용하지 않는다.

## 0. 연구 목표와 범위

**Ouro-1.4B와 2.6B의 목표는 첫 loop를 포함해 토큰당 순차 backbone 실행 총 2 round로 4-loop 품질에 접근하는 것이다.** 첫 loop 뒤에 두 번을 더 돌리지 않는다. 주 실험은 R1에서 Loop 0만 실행한다. 3-round 결과는 원인 진단용으로만 표시하고 성공 후보에 넣지 않는다.

1. Full-depth KV에서 실제 Sliding Window를 구현한다. 기존 corrector를 유지하고 window 이동, 보정값 전달, KV 재기록이 주는 품질과 비용을 분리한다.
2. 미래 상태의 방향, 크기, 과거 KV를 각각 바꿔 어느 정보를 개선할 때 최종 손실이 줄어드는지 확인한다.
3. 실제 외삽 오차가 어떤 방향으로 남으며 이후 loop와 다음 token에서 얼마나 회복되는지 측정한다. 세 모델은 동일한 지표로 분석하고 설계 결정은 모델별로 내린다.

최종 품질은 **PPL과 task accuracy**, 비용은 **실측 TPOT와 E2E latency**를 기준으로 본다. KL, top-1 agreement, norm, cosine은 진단에 쓴다. 목표는 기존 방법의 가능성과 한계를 판별하는 것이다. 새 모델 학습이나 광범위한 solver 탐색은 이번 범위에 넣지 않는다. 새로 fitting하지 않고 기존 fitted 계수는 출처·해시·적용 범위를 붙여 calibrated arm으로 분리한다.

### 시작 전

- [AGENTS.md](../AGENTS.md), [README.md](../README.md), [V6 상태](../RUN_STATUS_LF_V6.md), [V6 결과](../RESULTS_LF_V6.md)를 확인한다. 과거 실험은 보존한다. 새 코드/설정/집계는 `src/loopfold/lf_v7_*`, `scripts/lf_v7_*`, `configs/lf_v7/`, `analysis/lf_v7/`, `results/lf_v7/`, 비공개 원본은 `$LF_RAW/lf_v7`에 둔다.
- 기존 할당 및 운영 조건을 확인한다. 물리 GPU 0–5 중 실제 사용 가능한 장치만 사용하고 6/7과 다른 작업을 건드리지 않는다. 과거 할당을 현재 가용성으로 간주하지 않는다. 코드/테스트와 집계/결과를 분리해서 커밋한다. main 병합이나 최종 정책 확정은 범위 밖이다.
- [V2 warm/tail 처리](../src/loopfold/lf_v2_kv.py), [V4 window 실행](../src/loopfold/lf_v4_rig.py), [V6 실행기](../src/loopfold/lf_v6_rig.py), [V6 jobs](../scripts/lf_v6_jobs.py)를 대조한다. V2에서 tail을 보존하던 동작이 최신 경로에서도 실행되는지 값과 출처를 trace로 검증한다. 스케줄 문자열만 바꿔서 판정하지 않는다.
- 우선순위는 Ouro 두 크기 → Huginn-3.5B D32 → Dory D4다. 각 모델에서 세 축 모두 최소 pilot을 수행한다. 구현상 미지원·OOM·품질 실패를 구분해서 남긴다.

## 1. E1 — Full KV와 Sliding Window

### 1.1 실행 규약

0-based loop i의 입력은 h_i, 출력은 h_(i+1)이다. F_i는 공유 backbone, 현재 token의 모델 고유 conditioning, 해당 depth의 이전 token KV C_i를 포함한다. 같은 C에서 순차 실행한 상태와 native history의 상태를 구분한다.

- Full KV는 각 depth에 독립된 bank를 둔다는 뜻이다. Ouro/Dory는 [0,1,2,3], Huginn은 [0..31]. 공유, last-map, P3, 누락 bank의 임의 대체를 배포 후보에서 제외한다. 모든 후보는 동일한 native full-depth prefill에서 분기한다. 이후 과거 KV를 직접 누적하는 own-history가 기본이다. 정확한 과거 KV를 강제로 주입한 결과는 oracle로 분리한다.
- 한 round는 독립적으로 준비된 lane을 **한 번의 실제 grouped backbone 호출**로 실행한다. 논리 round, 실제 직렬 core 호출 수, 호출별 lane 수와 총 평가 수를 별도 기록한다. 단일 lane 호출을 여러 번 반복한 뒤 grouped라고 집계하지 않는다. 추가 probe, 재실행, refresh를 숨기지 않는다. 보정·결합·KV 기록 비용을 전부 시간에 포함한다.
- Window는 시작 a, 폭 W, 이동 S로 기록한다. 매 round 하나의 window를 평가하고 1 ≤ S ≤ W만큼 전진한다. 마지막에는 깊이 D를 넘지 않도록 자른다. 마지막 window에서 남은 출력을 채택하는 동작은 terminal commit으로 표시한다. 채택한 근사값에 정확성 보장은 없다.

~~~text
a = 0
state[0] = h0
for (W, S) in schedule:
    W = min(W, D-a)
    X = [state[i] if available else predict(i, available_info)
         for i in range(a, a+W)]
    Y, scratch = grouped_F(depths=a..a+W-1, inputs=X, history=C)
    Z[a] = X[0]
    for i in a..a+W-1:
        d = Z[i] - X[i-a]
        Z[i+1] = Y[i-a] + A_i(d)    # Jacobi uses A=0
    record_latest_per_depth(X, scratch)
    commit outputs Z[a+1..a+S]
    retain Z[a+S..a+W] with source round, depth and version
    a += S
assert a == D
~~~

핵심은 이전 window의 마지막 **출력** Z[a+W]도 다음 window의 입력으로 남기는 것이다. 이미 값이 있는 depth를 predictor가 덮어쓰지 않는다. 새 depth만 예측한다. Cold reset에서는 비교를 위해 확정 경계만 남기고 나머지를 다시 초기화한다. 기존 ret의 basis, retraction, depth별 계수와 이전 round 특징은 절대 depth로 정렬한다. 새 lane에 다른 depth의 특징을 물려주지 않는다. 지원되지 않는 profile은 명시하고 임의 대체하지 않는다.

토큰 t의 scratch는 t 이전 history와 격리한다. 같은 token·depth·layer·position의 KV는 최신 평가로 교체하고 token 종료 시 한 번만 확정한다. 각 lane의 self KV는 원래 모델 규약을 따른다. hidden 보정은 이미 계산한 KV를 자동으로 바꾸지 않는다. 실제 평가 입력과 최종 채택 입력의 버전 차이(stale), 채택 입력 자체의 오차(approximate)를 따로 기록한다. 과거 token의 native KV를 온라인에서 읽지 않는다.

### 1.2 Ouro의 두 round를 정확히 정의하기

| ID | R1 depth | R2 depth | 평가 수 | 목적 |
|---|---|---|---:|---|
| O13 | [0] | [1,2,3] | 4 | 주 후보. 첫 loop 단독 실행 후 병렬 예측과 최종 보정 |
| O23 | [0,1] | [1,2,3] | 5 | 보조 비교. R1과 동시에 한 lane을 추가해 h2 추정값을 전달 |
| O33 | [0,1,2] | [1,2,3] | 6 | 보조 비교. W3 S1 실제 sliding으로 h2, h3 추정값 모두 전달 |
| path03 | [0] | [3] | 2 | 동일 round 순차 생략 대조군. 실행 depth의 독립 KV만 보유 |

- O13은 prefix 1개를 확정한 후 마지막 window를 한 번 실행한다. **이 조건만으로는 overlap 이득을 검증할 수 없다.** R1에서 h1=F0(h0)를 얻고 p2, p3를 만든다. R2는 [F1(h1), F2(p2), F3(p3)] → [h2,y3,y4]. 기존 순차 보정 z3=y3+A2(h2-p2), z4=y4+A3(z3-p3)를 적용한다. R2에서 얻은 h2를 같은 호출의 F2 입력에 미리 넣으면 누출이다. F3(z3)를 다시 호출하면 세 번째 round다.
- O23/O33은 R1의 F0(h0)를 그대로 보존한다. 같은 batch의 미래 lane은 h1을 볼 수 없다. R1 완료 후 S=1로 이동하고 R2에서는 F0를 제거한다. O23은 z2를 넘기고 p3만 새로 추정한다. O33은 z2,z3 모두 넘긴다. 각 조건에서 carry와 cold를 동일한 호출 수로 비교한다. R2에서 재평가한 KV를 보존한다. R1의 speculative KV를 history처럼 읽지 않는다. 보조 결과는 첫 loop 단독 조건과 구분한다.
- 동일 엔진 순차 D4, native D4, 순차 D2와 path03을 모두 측정한다. path013과 아래 O122는 진단용이다. 총 2회 초과한 Ouro 후보는 자동 탈락시키고 실제 call trace를 첨부한다.
- O122 진단은 [0] → [1,2] → [2,3]. 두 번째 호출에서 얻은 h2와 z3를 세 번째 호출에 그대로 넣는다. O121은 [0] → [1,2] → [3]이다. 두 조건의 차이에서 F2 재평가가 주는 마지막 보정 정보와 KV2 재생성 효과를 분리한다. 예컨대 동일 trace에서 마지막 A3를 끄고 KV2의 첫/최신 버전을 교차한다. 이 결과를 2-round 수치와 섞지 않는다.

### 1.3 Huginn과 Dory, 공통 대조군

- Huginn D32는 첫 [0]을 확보한 뒤 (W,S)=(4,1),(4,2),(4,4),(8,4)부터 시작한다. 남은 길이 ≤ W이면 한 번 실행하고 종료한다. 같은 W에서 S를 바꾸고, 같은 S에서 W를 바꾼다. 앞·중간·후반에 동일한 window를 한 번만 삽입한 진단과 연속 sliding을 구별한다. 같은 실제 round 수의 shortened serial 및 단일 시작점 mix와 비교하고 각자의 KV 수와 초기화를 표기한다. 이전 last-map mix의 이득이 Full KV에서도 유지된다고 가정하지 않는다.
- Dory D4는 O13/O122/O121 구조와 순차 D4/D3/D2를 비교한다. 보정 없음이 필수 대조군이다. massive 좌표 1239, 1939는 분석용 masked/raw를 병기하고 실제 forward와 PPL 계산은 변경하지 않는다.
- predictor는 constant, 마지막 update 외삽, 기존 감쇠 외삽으로 시작한다. 같은 anchor h_a에서 horizon k의 기본값은 h_a, h_a+k·v_a, h_a+(g+…+g^k)·v_a이다. v_a=h_a-h_(a-1), g는 기존 설정 또는 사전 지정한 0.5다. 이전 update가 없으면 constant로 표시한다. Carry와 predictor가 적용된 위치를 따로 센다.
- Jacobi를 기준으로 기존 ret의 효과를 같은 입력·schedule에서 비교한다. 기존 commit-time h2 보정은 해당 schedule의 호환 profile이 있을 때만 별도 arm으로 둔다. 새 계수를 학습하지 않는다. 첫 pilot은 constant × Jacobi/ret와 carry/reset이다. 이후 해당 모델에서 의미 있는 두 schedule 이내로 외삽 비교를 확장한다.
- 검증은 작은 deterministic toy와 실제 모델에서 수행한다. W=S=1의 hidden/logit/각 bank가 순차 실행과 맞는지 확인한다. FP32/BF16의 동일 엔진 반복 오차로 허용치를 먼저 기록한다. O122에서 R3 입력 출처, O33의 R2 출처, 확정 prefix 중복 0, cache 길이 +1/token, 덮어쓰기 주소, RoPE 위치, padding/배치 순열/시퀀스 reset, 유효 depth 범위를 검사한다. O13에서는 A3=0일 때 A2만 바꿔도 같은 R2의 y4가 바뀌지 않아야 한다. Oracle 비활성화 시 teacher tensors를 제거해도 동일해야 한다.

## 2. E2 — Direction × Magnitude × history KV

**질문** 2-round 제약에서 어느 정보를 정확히 알면 PPL이 가장 많이 회복되는가? [초기 geometry](../findings/c1a_geometry.md)와 [V6 o3_step](../scripts/lf_v6_o3_step.py)은 history, KV map, 표본, 통계량이 다르다. 동일 문서·위치·정밀도에서 Full KV의 v1→v2, v2→v3, v3→v4를 먼저 측정한다. 평균·중앙값·분위수를 함께 낸다. 기존 차이를 sharing의 인과 효과로 단정하지 않는다.

### 2.1 독립 개입

각 token과 history C를 고정하고 같은 C에서 순차 계산한 teacher `h*`를 별도 scratch로 만든다. predictor 입력은 실제 후보가 가진 anchor b를 고정한다. 예측 목표 j마다 `v*=h*_j−b`, v̂=p_j−b를 분해한다. O13은 b=h1에서 j=2,3을 각각 보고, h3−h1과 h3−h2를 혼동하지 않는다. 단일 lane 개입 후 두 lane 동시 개입도 수행한다.

| 방향 / 크기 | 예측 크기 m̂ | 정답 크기 m* |
|---|---|---|
| 예측 방향 û | `b + m̂·û` | `b + m*·û` |
| 정답 방향 u* | `b + m̂·u*` | `b + m*·u*` |

여기서 m은 L2 norm, u는 단위벡터다. constant는 방향이 없어 별도 기준선으로만 둔다. 교차표에는 nonzero 외삽 방향을 사용한다. near-zero 기준과 제외율을 남기고 영벡터에 정답 방향을 몰래 채우지 않는다. Arm마다 같은 corrector와 KV 정책을 쓴다.

각 2×2를 (a) 독립 native prefix KV, (b) Full KV이지만 후보가 만든 own-history에서 실행한다. 먼저 동일한 저장 snapshot에 fork하여 한 번의 조건부 효과를 얻고, 이후 arm마다 자기 KV로 연속 실행하여 누적 효과를 얻는다. native history와 own-history의 teacher는 각자 다시 계산한다. 두 비교의 의미를 구분한다. Oracle은 teacher-forcing 진단 전용이다.

- 기준 평균 NLL을 L00, 방향/크기/양쪽 교체 시 L10/L01/L11로 두고 각 개선량과 상호작용 L11−L10−L01+L00을 보고한다. KV 조건별로 반복한다. PPL은 exp(전체 유효 token 평균 NLL)로 계산하고 변화율도 병기한다. 혼합 개입이 악화되면 그대로 남긴다.
- 별도 corrector 진단에서 d=z_i−p_i, T=F_i(z_i,C_i)−F_i(p_i,C_i)를 같은 history로 계산한다. 기존 A(d)의 방향/크기를 T 기준으로 하나씩 교체한다. 수정된 입력 자체의 오차 F_i(z_i)−F_i(h*_i)와 A(d)−T를 분리한다. 전체 순차 재실행을 실제 알고리즘에 포함하지 않는다.
- 방향 정보 후보는 hidden 변화, 직전 토큰의 같은 depth, 이미 계산한 attention/MLP 출력, Huginn의 Prelude/adapter, Ouro의 depth별 history response, Dory의 normalization 전후다. 정보가 사용 가능한 round와 추가 비용을 명시한다. 검증된 시점의 후보만 모아 oracle projection 잔차를 비교한다. 실제 F_i를 더 부르는 probe는 진단으로 격리한다. R1에 병렬로 넣은 경우에만 별도 lane 비용을 포함한 2-round arm으로 다룬다. 정답 계수는 배포에 사용하지 않는다.

### 2.2 Full KV에서도 남는 cache 오차

동일 prefix와 동일 token t에서 분기한다. 현재 token의 readout과 미래 token의 KV 영향을 분리한다.

1. native/근사 hidden 실행 × native/근사 과거 KV의 2×2를 측정한다. 여기서 native hidden 실행은 주어진 history에서 순차 F를 실행한다는 뜻이다. history 고정 시 순수 hidden 경로 손실, 순차 실행 고정 시 history 손실, 두 변화의 상호작용을 NLL로 제시한다.
2. t에서 전체 token 출력은 고정하고 KV 쓰기만 바꾼다. 첫 평가, 최신 평가, 같은 최종 채택 입력에서 재생성한 조건부 KV, native KV를 분기한다. 재생성·native swap은 oracle이다. 첫→최신은 자연 재평가, 최신→조건부는 stale, 조건부→native는 남은 입력·history 차이를 진단한다.
3. t+1, +4, +16, +64까지 동일 정답 token을 공급하며 이후에는 동일 순차 규칙으로 각 fork의 history를 전개한다. 문서 경계를 넘지 않는다. 영향이 크면 K-only/V-only, depth별 교체로 좁힌다. K/V 상대오차만으로 순위를 정하지 않는다. O13의 F2와 F3는 재평가가 없으므로 latest만으로 stale KV가 고쳐지지 않는다.

## 3. E3 — Extrapolation error와 recurrent error recovery (RER)

**질문** 초기 오차가 작은 예측과 이후 실제 실행에서 손실이 작은 예측의 순위는 언제 바뀌는가?

- E1/E2의 실제 prediction error, correction 전후 error를 token·depth·round·남은 실제 호출 수와 함께 재사용한다. 같은 위치와 history에서 e=h_approx−h*를 주입하고 같은 norm의 궤적 방향(±), 직교 방향, 무작위 방향과 비교한다. 궤적은 명시한 native local update를 정규화한다. 실제 오차의 평행/수직 성분도 각각 주입한다. 미래 정답을 쓴 방향은 oracle로 표시한다.
- 두 trajectory를 같은 고정 history로 k개의 실제 순차 loop에 통과시켜 ρ(k)=‖h'_(i+k)−h*_(i+k)‖/‖e‖와 readout ΔNLL, KL을 측정한다. 영오차는 별도 집계한다. ρ<1이면 감쇠, ρ>1이면 증폭이다. 즉각적인 오차와 끝까지 남는 오차를 둘 다 제시한다. 별도로 실제 sliding 정책을 계속 실행한 결과와 E2의 미래 KV 손실을 붙인다.
- **Ouro**는 R2 병렬 lane 사이에 후속 F가 없다. R2 후 hidden에 대한 남은 recurrent step 수는 0이고 이때 ρ(0)=1이다. R2 입력에 대한 단일 F 응답, R2 내부 algebraic correction, 이후 token의 KV 효과를 구분한다. 가상의 순차 suffix나 O122에서 발견한 회복을 O13/O23/O33의 이득으로 이전하지 않는다. O23/O33에서 R1 tail이 R2의 어느 입력을 바꾸었는지 직접 확인한다.
- **Huginn**은 depth 4/8/16/24/28/31에서 가능한 k=1,2,4,8 및 끝까지 측정한다. 동일 k 비교로 depth 자체와 남은 횟수를 분리한다. 한 번의 근사와 연속 window 근사를 대조한다. **Dory**는 depth 1,2,3에서 남은 모든 k를 확인하고 보정이 자연 감쇠보다 유리한지 본다.
- 최종 분석은 같은 문서에서 초기 오차 순위와 최종 NLL 순위가 역전되는 비율, 방향별 ρ 분포와 악화 꼬리, isolated/반복 차이로 한다. 실제 입력에서 관측 가능한 신호와 사후 oracle을 분리한다.

## 4. 실행 순서와 평가 계약

1. **Smoke** — 전 모델, 2문서 × 최대 16 token, 실행·인과성·cache parity와 hand trace부터 통과시킨다. 공통 버그가 있으면 고친 뒤 해당 비교를 재실행한다.
2. **Pilot** — V6 nat/sol 정의를 유지한다. 각 패널 dev 16문서 × 최대 128 scored token으로 E1 → E2 → E3를 연결한다. 비용이 큰 단일 개입 진단은 문서당 최대 8개 사전 고정 위치에서 시작한다. 표본 수와 위치를 남긴다. 전 조합을 곱하지 않는다. 이 숫자는 시작 설정이며 가용 자료가 부족하면 차이와 실제 n을 기록한다.
3. **확인** — 개발용 평가와 겹치지 않는 family 단위 문서를 먼저 확보한다. V6와 과거 노출 문서·근접 중복을 제외한다. dev 확장은 패널당 48문서, 최종 fresh test는 96문서 × 최대 256 token을 권장한다. 독립 표본이 없으면 재사용 여부를 표시하고 탐색 결과로 제한한다. 모델별 배포 후보 최대 2개와 기준선, split ID, seed, checkpoint, tokenizer, prefill, 정밀도, profile, schedule, scorer를 test 전에 동결한다. 같은 문서·mask에서 paired bootstrap 95% CI를 계산한다.
4. **품질** — teacher-forced own-history PPL 및 native 대비 상대 변화가 첫 지표다. 정답률은 기존 GSM8K 계열의 정확한 버전과 MATH-500에서 동일 prompt, greedy, stop, 출력 한도, answer extraction으로 평가한다. 문제별 paired accuracy 차이(pp), 출력 길이, cap 도달률, E2E를 기록한다. 기존 README의 데이터/채점 규약과 AGENTS의 free-running AR 실행 승인 범위를 따른다. AR이 아직 승인되지 않은 경우 평가 설정·채점 테스트까지 준비하고 실제 task accuracy와 생성 E2E는 미측정으로 표시한다. top-1 일치율을 task accuracy로 대체하지 않는다.
5. **비용** — FP32 분석과 BF16 실행을 분리한다. 동일 가중치, 엔진, KV, schedule, predictor, corrector, carry, dtype, kernel 경로를 포함한 config ID로 품질과 시간을 연결한다. [V6 bench](../scripts/lf_v6_bench.sh)와 [frontier](../scripts/lf_v6_frontier.py)의 s13_12처럼 jac 시간과 ret 품질이 합쳐지면 집계를 실패시킨다. 두 경로에서 실제 호출 수·lane 목록·출력 parity도 검증한다. native teacher와 oracle은 측정 구간에서 제거한다.
6. **측정** — 같은 GPU에서 BF16 B=1/8/32, context=2048로 시작한다. 후보만 B=2/4/16과 context=512, 모델이 지원하는 긴 문맥으로 확장한다. 충분히 예열 후 동기화된 반복 측정으로 TPOT p50/p95, throughput, peak memory, KV bytes와 실제 호출/평가 수를 남긴다. 동일 엔진 D4/D32 및 같은 round 순차 대조군 대비 speedup을 따로 계산한다. OOM도 셀로 유지한다. BF16 기준 엔진과 native의 차이를 먼저 보고한다.

## 5. 완료 조건과 다음 판단

| 관찰 | 다음 결정 |
|---|---|
| 2-round 후보가 같은 엔진 순차 D4보다 느림 | 해당 B/context의 가속 주장은 보류하고 grouped 호출, KV traffic, 보정 비용을 분해 |
| 방향 또는 크기 교체 시 손실이 재현성 있게 감소 | 개선량이 큰 항목과 실제 사용 가능한 정보의 잔차를 함께 보고 다음 predictor 연구 결정 |
| history/현재 KV 쓰기 교체가 지배적 | 우선 고칠 depth와 K/V를 명시하고 hidden 개선만으로 남는 손실 제시 |
| RER가 특정 방향에서만 나타남 | 실제 스케줄에 회복 단계가 남아 있는지 검증한 뒤 direction-aware correction의 가치 판단 |
| 3-round에서만 이득 | Ouro 2-round 목표 미달로 기록. 3-round는 원인 분석에 한정 |

- `RUN_STATUS_LF_V7.md`에 실행 명령, commit, 환경, 실제 GPU 사용량, 실패·재시작, 생략 사유를 남긴다. 각 run에 model, split, panel, seed, arm ID, W/S, absolute depths, carried/predicted/committed 상태, online/diagnostic 구분, F calls, lane evals, KV 버전 및 결과 경로를 연결한다.
- `findings/lf_v7_sliding.md`, `lf_v7_oracles.md`, `lf_v7_rer.md`를 findings 아래 작성하고 재생성 가능한 집계 코드와 표를 연결한다. 원본 텐서, 비공개 문항, 체크포인트는 커밋하지 않는다.
- `RESULTS_LF_V7.md`는 한국어로 작성한다. 첫 표는 Ouro 두 크기별 2-round 후보와 순차 대조군의 PPL, accuracy, TPOT, 길이, E2E다. 두 번째 표는 세 모델별 방향·크기·KV 개입 효과와 회복 여부다. 같은 예산에서 품질을 개선했는지, full-depth 대비 얼마나 남았는지, 다음 실험 하나씩을 답한다. 미측정과 동률, 실패를 구분한다. 허용 정확도 손실이 사전 지정되지 않았으므로 임의로 품질 보존을 선언하지 않는다.
