# LF V16 · MATH-500에서 Predict–Evaluate–Correct 검증

**실행 계획 · 미측정** | 2026-12-30 KST | `exp/cat1f-error-profiling-h200` | [V15 기준 5600eb3](https://github.com/heonniy/Loop-Folding/tree/5600eb3a9466158710d0a62252e0aeed421a43b6)

**연구 질문**  동일한 token 안에서 미래 depth의 입력을 예측하고 한꺼번에 실행한 뒤, 관측한 입력 차이로 hidden과 KV를 즉시 보정하면 같은 순차 호출 수의 단순 축소 및 Jacobi보다 더 많은 품질을 보존할 수 있는가? 이때 Full보다 실제 답을 얻는 시간을 15% 이상, 목표 20% 줄이는가?

## 0. 이번 실행의 범위

- 평가 데이터는 **MATH-500 한 개**, 실제 동시 요청 수는 **B1과 B4만** 사용한다. pilot, ablation, profiler, timing, 재실행에도 적용한다. lane 수 W와 요청 수 B를 구분한다. 타 과제, 별도 WikiText-2, 다른 요청 배치, SD 비교는 이번 실행에서 제외한다.
- 모델은 Ouro 1.4B Thinking, Ouro 2.6B Thinking, Huginn 3.5B, Dory 1.0 4B BF16이다. [registry](../src/loopfold/registry.py)의 revision을 고정한다. 본 표는 4개 모델 × 4개 방법 × 2개 배치 = **32칸**, 전수 1회당 16,000개 응답이다. 표에는 B별 Acc와 시간 모두 기록한다.
- [설정](../configs/lf_v16/plan.json)은 개발 출발값이다. [검사기](../scripts/lf_v16_check.py)는 32칸의 실행 규약을 생성하고 관측 trace 요약을 대조한다. V15의 [동결 스크립트](../scripts/lf_v15_freeze.py)·후보명·작업 큐를 재사용하지 않는다. 이 문서와 설정을 V16의 기준으로 삼는다. AGENTS.md, README.md의 검증·보안·보고 규칙을 따른다.
- 이번 범위에 지정된 MATH-500 자유 생성과 채점, 같은 수학 문제군의 독립 calibration·개발 자료를 이용한 계수 적합을 포함한다. 기존에 승인된 물리 H200 0–5 중 실제 가용 장치만 UUID로 확인하고, 다른 작업 및 6/7은 건드리지 않는다. 한 요청 묶음은 단일 GPU에서 실행한다. backbone 고정, 추가 신경망 학습 없음. 원문, 모델, 계수, 개별 출력, 원시 trace, 서버 경로, 비밀정보는 저장소에 올리지 않는다. 기존 버전과 main은 보존한다.
- **어떤 속도 또는 품질 목표도 알고리즘 변경을 허용하지 않는다.** V16은 모든 경로에서 pipe, verification, draft token, accept/reject, rollback, delayed KV, 다른 token의 recurrent 실행 동봉, 이전 token 재선택을 금지한다. 완료한 과거 token의 특징을 읽는 검색은 허용한다. V15의 w0123, w013, v03a, v013a, d013a, d03a, i10을 Ours로 대체하거나 이름만 변경하지 않는다. 미달은 수치와 원인을 남긴다.

## 1. 본 표의 네 행

동일한 Full prefill, tokenizer, prompt, 초기 상태·난수, 종료 규칙, dtype, 공통 최적화 엔진으로 비교한다. 모든 방식이 생성 중 자기 history를 사용한다. 각 모델의 native cache 의미를 먼저 확인하고 Ours와 Naive에서 depth별 KV를 분리한다. KV 공유·압축 효과를 섞지 않는다. 아래 depth 번호는 0부터 시작한다.

| 방법 | 실행 및 출력 정의 |
|---|---|
| Full Depth | 원래 순서로 D회 전부 순차 실행. D4 또는 D32 |
| Depth Reduction | Ours의 실제 순차 호출 수 R만큼 원래 prefix 0…R−1을 그대로 실행하고 종료. 03·013·mix13 및 뒤쪽 loop 선택 금지 |
| Naive Parallel | Ours와 같은 R, 같은 라운드별 W. 미관측 입력은 마지막으로 확보한 기준 상태의 복사로 초기화. 각 창에서 이전 추정들로 동시에 계산한 y를 다음 추정으로 쓰는 Jacobi, stride 1. 추가 H/K·검색 없음. 마지막 호출의 가장 깊은 y를 읽음 |
| Ours | 동일 token의 모든 목표 depth를 순서대로 포함. 새 입력을 예측하고 겹치는 입력을 이어받아 병렬 실행. H와 즉시 K를 적용하고 지정한 stride만큼 전진. 마지막 확정 상태로 출력 |

- R에는 첫 단일 loop가 포함된다. Ouro 두 크기와 Dory는 `[[1,1],[3,3]]`(폭, 전진량), 총 2호출·4평가다. 첫 호출에서 h₁을 얻고 두 번째 호출에서 **[h₁, p₂, p₃] → [h₂, y₃, y₄]**. p₂와 p₃ 모두 실제 계산에 들어가야 한다. D4의 Naive는 마지막 호출만으로 종료하므로 다음 Jacobi 반복은 없고 stride 효과도 분리되지 않는다.
- Huginn은 D32 전체에서 출발한다. 첫 개발 예시는 단일 1회 + (4,3)×9 + (4,4)로 11호출·41평가다. 이 예시에서 Depth Reduction은 h₁₁, Naive는 마지막 창의 y₁₄, Ours는 보정된 h₃₂를 읽는다. Naive의 마지막 출력은 stride 1로 확정된 prefix보다 깊은 잠정값이다. 실제 호출 수·평가 수·도달 깊이·확정 깊이를 따로 표시한다. 동일 목표 depth까지 진행한 Naive는 부록 진단으로만 둔다.
- Huginn의 초기 상태는 모든 행에서 native와 같은 조건을 사용한다. 이전 token의 마지막 상태를 섞는 초기화는 별도 B1 대조로만 측정한다. Dory도 native 대비 Full의 cache·normalization 동등성을 먼저 확인한다.

## 2. 원안 구현과 실험 순서

### S0. 기존 효과 재현과 엔진 이식

[V14 설정](../configs/lf_v14/bench.json)의 lo8, g13, M64_nr, hm1에서 P/H/K 연산과 calibration 출처를 추적한다. 지연 lane 없이 저장된 계수와 같은 입력으로 원본·이식본의 중간값과 출력을 대조한다. 과거의 여러 과제 표를 재실행하지 않는다. 예전 데이터로 맞춘 계수의 일치 검사는 개발 재현용으로만 쓰고 본 평가에는 검증된 수학 calibration split으로 다시 적합한다. 재현용 계수 누락·불일치와 신규 적합을 구분한다. V15의 공통 graph·KV 메모리·kernel 최적화는 보존 가능하다. 복사로 대체한 P, 생략한 H, 단순 K를 원본 재현으로 기록하지 않는다.

### S1–2. 방향과 크기를 추정하는 Predictor

- 기준 b는 이미 관측한 가장 깊은 상태, v는 b와 직전 depth의 차이다. 관측 안 된 k번째 이동을 **b + 크기 제어(내부 추정 + β × 이력 추정)**으로 예측한다. depth별 독립 ridge, gain·이동 상한·norm 복원 순으로 비교한다. fitting은 Full 상태를 목표로 삼되 자기 실행에서 관측되는 특징으로 맞춘다.
- **Internal-only**는 v, b부터 시작한다. Ouro는 첫 호출의 1/4, 1/2, 3/4 residual, Huginn은 prelude와 adapter의 두 기여분, Dory는 normalization 전후와 이동 크기를 추가 비교한다. 이전 token 상태·V 요약·검색·warm start를 모두 끄고 계수를 다시 맞춘다. 정상적인 causal attention은 유지한다.
- **Cross-token**은 같은 요청의 완료된 token만 ring에 보관한다. Ouro는 (v, h₂−h₁, y₃−h₁)처럼 실제 관측한 이동을 저장한다. 새 token에서 v의 cosine이 양수인 상위 k개를 골라 정규화된 이전 이동의 ridge 조합으로 현재 v를 복원한다. 이전 norm을 반영해 같은 계수로 대응하는 미래 이동을 조합한다. 한 창당 한 번 검색한다. 이력이 비면 내부 추정으로 시작한다. 출력 확정 뒤에만 기록하며 다른 요청·미래 정보 유입을 금지한다. [검색 구현](../src/loopfold/lf_v10_rig.py#L233-L307)과 [V12 비교](../findings/lf_v12_predictor.md)를 참고한다.
- 기본 M은 Ouro 공통 16, Huginn 32, Dory 16이다. k=4, λ=.01로 시작한다. B1 dev에서 M=0/8/16/32/64, k=1/2/4/8을 한 축씩 바꾼다. M=0은 검색 off다. cosine 대 V 특징 추가, 평균 대 유사도 가중 대 ridge, 올바른 짝 대 섞은 짝, BF16 대 FP32 저장을 비교한다. 같은 자료와 적합 예산으로 직접 과거 특징 on/off × 검색 on/off를 분리한다.
- **Carry**는 같은 token에서 이전 창의 미확정 출력을 다음 창의 입력으로 재사용한다. 예를 들어 h₁부터 W4/S2이면 h₂와 z₃까지 확정, z₄·z₅를 보관한다. 다음 창은 [z₃,z₄,z₅,p₆]을 실제로 다시 평가한다. Huginn의 첫 창 검색과 이후 carry를 독립적으로 제거한다. Copy, linear, damped linear, internal, history, 결합, 크기 제어, 방향·크기 oracle을 대조한다. oracle은 진단 전용이다.

### S3–4. Hidden 및 즉시 KV Response

- **Ouro 공통 H**는 d₂=h₂−p₂, z₃=y₃+C₂(d₂,φ₂), d₃=z₃−p₃, z₄=y₄+C₃(d₃,φ₃)다. 같은 입력 특징, 사상 구조, rank, gain 규칙과 적합 절차를 두 크기에 적용한다. C는 기존 상태별 gain과 calibrated response를 포함한다. 각 checkpoint에서 맞춘 수치 계수와 차원만 달라도 된다. V13의 [중간값 전달식과 직접식](../findings/lf_v13_nll.md)을 두 모델 모두에서 비교하되 직접식은 보조 실험이다.
- **Ouro 공통 KV**는 현재 token에서 depth 2는 calibrated KV delta(rank 1024), depth 3은 감쇠 projection(.25)을 우선한다. 두 depth 모두 calibrated, depth 2만 보정도 양쪽에 동일하게 시험한다. K와 V 계수는 분리하고 K의 위치 회전을 일관되게 처리한다. rank 256/512/1024/2048을 비교한다. 다른 후보 채택 시에도 두 크기에 같은 규칙 하나만 동결한다.
- **Huginn**은 H rank 256과 gain .5, KV 차분 .5로 출발한다. 중간 결과를 다음 창에 전달하는 경우와 보정 전 값을 넘기는 경우를 비교한다. **Dory**는 norm 보존 P, 감쇠한 H, 즉시 KV 차분 사상을 시험한다. Dory에 동일한 이득이 보장되지는 않는다.
- 공통 대조는 H 없음 / identity / scalar / calibrated / 내부 특징 추가 / 출력 KL 고려 / 정확한 재실행, K 없음 / projection / 감쇠 / calibrated / 정확한 KV다. K만·V만·둘 다를 비교한다. 재실행과 Full KV 주입은 오프라인 상한에만 허용한다. 기존 [V14 KV 결과](../findings/lf_v14_kv.md)와 개선 방향이 다른 경우 입력·출력별 원인을 남긴다. **추가 backbone 호출은 없다.**


### S5–6. 어떤 방향을 보정하고 얼마나 전진할까

- calibration에서 같은 depth와 같은 크기로 실제 예측 오차 e, 부호 반전, 이동에 평행·직교한 방향, 무작위 방향을 주입한다. FP32로 같은 이후 입력·과거 KV에서 남은 backbone G를 통과시켜 R(e)=‖G(h+e)−G(h)‖/‖e‖를 측정한다. 0은 제외하고 건수를 남긴다. 크기·방향·남은 깊이별 R과 최종 KL, ΔNLL을 함께 그린다. 마지막 depth는 추가적인 recurrent 회복이 없다.
- **Selective correction**은 회복되지 않는 방향을 우선 보정한다. calibration에서 잘 회복되는 성분과 남는 성분에 저차원 투영과 서로 다른 gain을 적용한다. 동일 norm의 무작위 기저, 전체 보정, 크기만 고려, 무보정, oracle과 비교한다. 온라인에서는 d와 이미 관측한 φ로 방향을 정한다. d가 실제 오차를 대변하는지 별도로 확인한다. 위치만으로 선택하는 구현은 이 실험을 충족하지 않는다.
- **Stride**는 Huginn에서 같은 호출·평가 수를 유지하며 균일에 가까운 전진, 초반 큰 전진, 후반 큰 전진, 무작위, calibration 위험도 기반 전진을 비교한다. 창 폭과 전진량을 함께 바꿔 마지막 창이 32를 넘지 않게 한다. 실제로 다른 스케줄인지 확인한다. 첫 호출 포함 11회·41평가 안에서 먼저 비교한다. D4의 2호출은 고정한다. 방향 선택과 stride는 독립적으로 검증한다.

### S7. 고정 조건에서 기여도 판별

같은 스케줄로 P/H/K의 on/off 조합 8개를 dev에서 비교한다. off는 각각 새 입력 복사, y 그대로 전달, 해당 depth의 최신 병렬 KV 그대로 기록이다. carry와 검색은 별도 제거한다. 다음으로 방향 선택과 stride 효과를 분리한다. B1에서 원인을 분석하고 B4에서 결합 후보와 각 하나를 제거한 결과를 재확인한다. P는 방향 cosine·크기 비·상대 오차, H는 실제 출력 변화와 추정의 정렬·보정 전후 오차, K는 K/V 오차 및 다음 token KL, 공통으로 NLL·정답률·시간을 남긴다. 동일한 특징을 쓸 수 있는 곳에서 Ouro 방식의 H와 history-only P를 Huginn에도 대입한다. 모델마다 다른 결론이 나오면 근거를 남긴다.

### S8. 최적화 및 동결

- 공통 엔진의 사전 할당, CUDA graph, 고정 lane 배치, depth별 cache 주소와 mask를 점검한다. 검색과 ridge 조합을 GPU에 두고 projection·gain·쓰기 연산을 합친다. 동기화, host 복사, 전체 cache 복제, 매 token 할당, 불필요한 backbone 실행을 프로파일한다. 동일한 최적화를 가능한 모든 행에 적용한다. prefill, backbone, P, H, K, 검색, 기타 비용을 분리하고 중첩 시간을 이중 합산하지 않는다.
- dev_a에서만 탐색한다. dev_b에서 조건을 만족하는 후보 중 B1 E2E가 가장 짧은 설정을 우선하고 동률은 B4, 작은 memory 순으로 결정한다. Ouro는 두 크기 중 더 나쁜 정확도 하락과 더 작은 시간 절감률을 기준으로 한 가지를 택한다. 통과 후보가 없으면 정확도 하락이 가장 작은 유효한 P/H/K 조합을 고르고 목표 미달로 표시한다. 단순화로 특정 요소를 끈 결과는 ablation에 둔다.
- 본 표의 memory 16/32, top-k 4/8, λ=.01 범위와 설정 파일의 연산 계열을 유지한다. 더 넓은 S1–6 탐색값은 진단용이다. 코드 SHA, `configs/lf_v16/frozen.json`(plan과 동일 스키마), 별도 상세 설정과 계수 hash, stride 목록, gain·rank, 채점기와 prompt, ID 순서, seed, GPU 및 라이브러리 버전을 **본 평가 전에** 동결해 커밋한다. 두 배치에서 같은 방법을 쓴다.

## 3. 실행 전 검증과 중단 조건

아래 명령은 저장소 루트에서 실행한다. 이 커밋은 계획과 검사기만 제공한다. 실행기, hook, 실제 trace 수집기는 서버에서 구현해야 한다.

```bash
set -eu
: "${LF_RAW:?set a private artifact root}"
mkdir -p "$LF_RAW/lf_v16"
python3 scripts/lf_v16_check.py
python3 scripts/lf_v16_check.py --self-test
python3 scripts/lf_v16_check.py --emit > "$LF_RAW/lf_v16/planned.json"
```

1. native Full과 이식 Full의 같은 입력에 대한 prefill·첫 3개 decode step·긴 prefix·종료 직전의 hidden/KV/logits를 대조한다. 고정 seed에서 eager 반복의 수치 편차와 별도로 허용 오차를 사전 기록한다. baseline prefix와 Jacobi도 독립적인 느린 구현과 대조한다. B4는 같은 네 요청을 B1로 실행한 결과, 순서 변경, 서로 다른 종료 시점, 요청 초기화 후 빈 memory와 비교한다.
2. dev에서 네 모델의 B1/B4 첫 두 token별 lane 입력 출처, 실제 호출 depth 목록, h₂·p₂·p₃·y₃·z₃·y₄·z₄의 norm 및 차이, depth별 KV 쓰기와 다음 읽기, carry 재사용을 확인한다. H의 중간 보정을 교란하면 해당 z와 뒤의 z가 달라져야 한다. 최종 창에서 K만 바꾸면 현재 logits은 유지되고 다음 token의 해당 KV 읽기가 달라져야 한다. P를 바꾸면 실제 backbone 입력도 바뀌어야 한다. 검색 이력 섞기와 미래·타 요청 차단, graph 재생의 stale buffer도 검사한다. 비활성·무조건 identity·oracle 누수·차이 원인 불명은 해당 경로를 고치고 재검증한다.
3. **본 실행 전** 32칸 dev smoke와 독립 검토를 완료한다. 각 유효 decode token마다 실행기에서 실제 backbone 입력·창 이동·출력 선택·호출된 연산·플래그를 수집해 동결 조건과 대조한다. graph 경로는 capture의 연산과 replay한 버퍼·호출 수를 연결한다. 요약 스키마는 `--emit`과 같다. calls는 호출별 실제 0-based depth 목록, strides는 확정량, output_depth는 읽은 상태 번호다. 모든 token이 일치할 때만 셀당 한 줄의 객체로 축약해 32개짜리 JSON 배열을 만든다. 예상 파일을 복사하거나 설정값만 읽어 관측값으로 쓰지 않는다. 검사기는 **요약 구조만** 확인한다. tensor 정확성, ID별 완결성, 계수와 실제 계산 경로는 실행기 테스트로 보장한다.

```bash
f=configs/lf_v16/frozen.json
python3 scripts/lf_v16_check.py --plan "$f" --emit > "$LF_RAW/lf_v16/expected.json"
# 실제 smoke 및 본 평가의 수집기가 각각 생성한 뒤 검사
python3 scripts/lf_v16_check.py --plan "$f" --observed "$LF_RAW/lf_v16/smoke.json"
python3 scripts/lf_v16_check.py --plan "$f" --observed "$LF_RAW/lf_v16/observed.json"
```

하나라도 불일치하면 해당 결과를 표에 넣지 않는다. 수정 전후 로그, 재실행 범위와 이유를 남긴다. 누락·OOM·오류를 숨기거나 미지원 연산을 다른 방법으로 대체하지 않는다.

## 4. S9. MATH-500 본 평가와 보고

- [기존 ID 목록](../configs/lf_v15/tasks.json)의 dev.mathdev cal 192 / dev_a 64 / dev_b 128은 MATH train의 적합·개발 자료로만 쓴다. test.math500 500문항 순서와 내용 hash, split 간 중복을 확인한다. 다른 과제는 로드하지 않는다. V15에서 이미 평가한 문항이므로 새 독립 test라고 주장하지 않는다.
- 원래 모델별 수학 prompt·chat template·EOS와 동일한 고정 수학 채점기를 네 방법에 적용한다. BF16, greedy, 1회 생성, 도구·재시도·best-of 없음. 생성 한도는 min(8192, 모델 context 한도−실제 prompt 길이)로 두고 Huginn은 context 4096을 확인한다. 길이 초과, 추출 실패, 무응답은 오답으로 세고 건수를 표시한다. 500개 ID를 중복·누락 없이 평가한다. 고정한 동일 MATH 풀이의 답변 token에 한해 teacher-forced PPL=exp(총 NLL/총 토큰 수)을 별도 보고한다. 풀이를 확인할 수 없으면 미측정 사유를 적는다. 자유 생성 정확도와 시간을 우선한다.
- 같은 장치에서 동일한 dev warm-up, graph 준비와 동기화 후 순서를 교차한다. B1은 500회, B4는 고정한 연속 4문항씩 125회다. 중도 보충 없이 종료된 요청만 mask하고 패딩은 token 수에서 제외한다. 첫 입력 ID 제출 직전부터 마지막 출력 ID 확보까지 prefill·검색·보정·종료 처리를 포함한 wall time을 잰다. 로딩·채점·컴파일은 별도 기록한다. 무거운 hook은 별도 검증 replay로 옮기고 동일한 graph와 결과를 확인한다. 고정 길이 decode timing은 warm-up 후 3회 이상 별도 측정한다.
- **주지표**는 B1의 Full 대비 동일 500문항 총 시간 절감률 100×(1−T방법/TFull)이다. B4도 별도 판정한다. 목표는 각 모델에서 15% 이상 절감, 도전 목표 20%다. 품질 기준 제안은 Full 대비 정확도 하락 ≤1%p, 길이 초과율 증가 ≤1%p다. dev에서 기준을 확정하고 결과를 본 뒤 바꾸지 않는다. Depth Reduction 및 Naive 대비 차이도 함께 기록한다. 문항별 paired bootstrap 95% 구간을 보고하고 B4는 고정 4문항 묶음을 재표집한다. 표본상 차이와 통계적 불확실성을 구분한다.
- **표 형식**은 모델 / B / 방법 / Acc(%) / PPL / 총 wall(s) / Full 대비 절감(%) / 요청 지연 p50·p95 / TTFT / TPOT / 평균 출력 길이 / 길이 초과율이다. 처리량, peak memory, 호출·평가·도달·확정 depth와 세부 비용은 부록에 둔다. B4의 총 시간÷500을 개별 요청 latency로 표시하지 않는다.
- 코드·테스트, 동결 설정, 결과를 차례로 분리 커밋한다. `RUN_STATUS_LF_V16.md`에 명령·예산·GPU·검증·예외를, `RESULTS_LF_V16.md`에 핵심 결론을, `results/lf_v16/MAIN_TABLE.md`에 32칸과 실패 사유를, `findings/lf_v16_*.md`에 P/H/K 및 회복 분석과 음성 결과를 남긴다. main에는 병합하지 않는다.
