# LF V11 · Cross-token Prediction and Calibrated Backbone Correction

**실행 계획 · 결과 미측정** | 기준 [V10 a23ab5e](https://github.com/heonniy/Loop-Folding/tree/a23ab5e397e6c50c84039d1f5adc0be24906719e) | `exp/cat1f-error-profiling-h200`

## 0. 실행자에게

과거 토큰의 recurrent trajectory로 **새로 들어갈 모든 lane의 입력**을 예측한다. 병렬 실행이 끝나면 앞 lane에서 관측한 예측 오차로 뒤 lane의 출력을 고친다. 두 단계 각각이 최종 PPL과 비용에 얼마나 기여하는지 증명하거나 반증한다. Ouro의 핵심 질문은 **세 번째 호출 없이, 두 번째 호출에서 얻은 h₂로 마지막 출력을 얼마나 복원할 수 있는가**이다. Huginn에서는 같은 원리를 겹치는 창의 재평가에 적용한다.

- 이번 커밋은 계획만 담는다. 실행 요청을 받으면 [AGENTS.md](../AGENTS.md), [README.md](../README.md), [V10 계획](LF_V10_OPERATOR_SEARCH.md), [결과](../RESULTS_LF_V10.md), [실행 이력](../RUN_STATUS_LF_V10.md), [P](../findings/lf_v10_predictor.md)·[H](../findings/lf_v10_hidden.md)·[결합](../findings/lf_v10_joint.md)을 읽고 S0부터 시작한다.
- **S0에서 재현과 수정부터 한다.** 아래 의심점이 실제 실패인지 검사한다. 실패를 찾은 실행자가 최소 재현, 수정, 회귀 검사, 영향받은 결과 재실행까지 책임진다. 구현이 틀린 후보를 방법의 실패로 집계하지 않는다. GPU가 많아도 검사 전 대형 sweep은 금지한다.
- 두 계열, 세 체크포인트에서 P와 H 모두 충분히 판다. 모델별로 P와 H 각각 최소 두 번의 실질적 개선 사이클을 진행한다. 유망한 가설은 §7에 따라 추가 탐색한다. 소규모 pilot 무유의, 한쪽 패널 악화, 특정 모델 실패만으로 전체 축을 종료하지 않는다.
- **연구 구성 R**은 새 입력 전부 예측 + 앞에서 뒤로 연결되는 H다. **성능 구성 E**는 비용까지 고려해 일부 끌 수 있다. E가 더 좋아도 R을 독립 평가하고 원인을 남긴다. R에서 상수 입력으로 조용히 대체하거나 H를 끄지 않는다. fallback 비율과 실제 변화량을 공개한다.

| 모델 | 고정 실행과 주 KV 정책 | 필수 대조 |
|---|---|---|
| Ouro 1.4B | D4 O13, 첫 호출 포함 2회, 1+3 lane, 기본 KV 후처리 없음 | Full D4, path03, path013, O13 OFF, V8, V9 B, V10 x110, x100, w0/wK |
| Ouro 2.6B | D4 O13, 2회, 1+3 lane, 기본 dl .25 | 동일 순차·OFF·V8·V9 B 및 V9 P+H, V10 x100, w0/wK |
| Huginn 3.5B | D32, mix .5, W8/S4 sliding, 8회 56 lane, 기본 dl .5 | Full D32, mix .5 순차 8/13/20/32, OFF, V8, V9 B, V10 x100, cP, tP |

원문은 [V9 freeze](../configs/lf_v9/freeze.json), [V10 freeze](../configs/lf_v10/freeze.json)와 [jobs](../scripts/lf_v10_jobs.py)에서 읽는다. B는 V10의 base다. Full은 native 초기화·원래 mix 규약을 쓰고 별도 mix 대조와 구분한다. Full KV는 depth별 독립 bank다. native prefill 후 정답 텍스트의 토큰을 입력하면서 각 후보가 직접 쓴 근사 history를 누적한다. 공유·압축·전체 refresh, Dory, depth/stride 변경, backbone 학습, 새 신경망 학습은 제외한다. V11은 **추가 fit 없는 온라인식**과 **별도 과거 자료로 계수를 맞춘 calibration**을 모두 허용하고 분리 보고한다. 후자를 무보정 training-free로 부르지 않는다.

## 1. S0 · V10 감사 및 수정 의무

아래는 기준 SHA의 **정적 대조**다. 전체 V10 수치가 잘못됐다고 전제하지 않는다. 원본 SHA 실행과 격리된 V11 수정본을 같은 문서·seed로 비교한다. 모든 항목에 재현 명령, 실패하는 최소 예제 또는 정상 증거, 수정 diff/커밋, 회귀 결과, 영향받는 모델·표·순위·결론을 [신규] `findings/lf_v11_v10_audit.md`에 남긴다.

| ID | 근거와 구분 | 확인·수정 및 재측정 |
|---|---|---|
| A1 | **표기 불일치.** V10 joint는 C0 P를 one-step이라고 썼다. [remember](../src/loopfold/lf_v10_rig.py#L932-L947)의 생략값은 t=tr이다. | 고유한 y₂,y₃를 넣어 저장된 W를 직접 확인한다. 명시 t=o, t=tr, 생략을 같은 mask·n으로 비교한다. config에 target·n·gain·mask를 전부 명시하고 보고서는 해석된 설정에서 생성한다. Huginn cP와 tP는 우선 tr에서 n=4/8 차이로 재현한다. |
| A2 | **진단과 실행 차이.** [V9 위임](../src/loopfold/lf_v9_rig.py#L336-L349) → [V8 ex](../src/loopfold/lf_v8_rig.py#L165-L179)는 avail=a이면 b 복사다. [거리 진단](../scripts/lf_v10_dist.py#L29-L41)은 첫 창에도 감쇠 v를 계산한다. | Huginn 첫 창·이후 창의 실제 backbone 입력을 hook으로 채취한다. legacy ex, 명시 상수, 첫 창부터 실제 감쇠 v를 넣는 새 식을 각각 비교한다. 0 변위 cosine은 NA로 두고 coverage와 전체 상대오차를 병기한다. 진단용 가상 방향을 실사용 방향으로 적지 않는다. |
| A3 | **mask 차이.** Ouro x100의 /d3는 p₂=h₁이다. cP, tP에는 /d3가 없다. [이식 코드](../scripts/lf_v10_select.py#L63-L67)는 mask를 지운다. | 각 arm의 실행 depth별 소비 입력 해시와 기준 대비 변화율을 남긴다. 원문 이식과 mask까지 맞춘 이식을 분리한다. V10 전체가 p₂를 안 썼다고 결론내리지 않는다. [legacy y ring](../src/loopfold/lf_v10_rig.py#L850-L857)의 p₂=h₁ 전제를 새 식에 재사용하지 않는다. static에서도 검증한다. |
| A4 | **비교군 혼입.** [S2b](../configs/lf_v10/s2b.json#L153-L165)와 freeze에서 Ouro 2.6B w0는 dl:.25, dx=0이고 wK는 기본 K 공란, dx=k다. S2 wK는 다른 probe다. | 원문 비교를 복원한 뒤 P 고정, H OFF/동일 pp, 기본 K 없음/dl .25, delay 계산 후 폐기/쓰기의 2×2×2를 두 Ouro에서 재측정한다. 4-lane 대조도 둔다. dl이 실제로 남기는 bank별 변경과 지연 쓰기에 덮이는 변경을 추적한다. 동일 K·H 내 차이만 delay 효과다. wKh0와의 H 차이도 직접 paired로 낸다. |
| A5 | **잠재적 분기 오염.** [fork의 both/take](../scripts/lf_v10_fork.py#L32-L40)는 현재 scratch 위주로 교체한다. [delayed](../src/loopfold/lf_v10_rig.py#L910-L930)는 직전 위치 bank 3을 즉시 바꾼다. | V10 실제 fork manifest에서 delay 사용 여부부터 확인한다. 미사용이면 과거 영향 없음으로 기록한다. V11은 각 분기에 이전 위치·pending까지 독립 보관하고 실행 순서 반전 및 독립 단독 실행 일치를 강제한다. |
| A6 | **대조군 유효성 위험.** [pair_h](../src/loopfold/lf_v10_rig.py#L593-L600)의 roll은 invalid 슬롯이나 다른 batch 행을 읽을 수 있다. [P shuffle](../src/loopfold/lf_v10_rig.py#L254-L265)도 초기·reset 시 실제 짝 변경을 확인해야 한다. | 원본 재현 후 동일 요청의 유효 과거 slot만 순열화한다. 교란 불가 시 NA, 변경률·노름·개수·age를 공개한다. B=1, 짧은 history, ring wrap, 부분 reset에서 검사한다. 실제 비교가 바뀌면 기존 'shuffle과 동일' 판단을 재검증한다. |

**완료 조건.** 각 항목을 문서 오류 / 비교 설계 / 구현 결함 / 재현되지 않음 / 미확인으로 판정한다. 문서 오류만 있으면 기존 동작은 보존하고 정정표와 명시적 새 대조를 추가한다. 오류가 있으면 기존 버전에서 실패하고 수정본에서 통과하는 테스트를 남긴다. 이전 결과 파일은 보존한다. 과거 test는 노출된 감사 자료로만 사용한다. 오류가 닿은 경로는 재검사까지 격리하고 독립 경로는 계속 진행한다.

## 2. 계산 그래프와 구현 검증

### 2.1 어떤 정보가 언제 생기는가

Fᵢ는 depth i의 독립 KV와 같은 토큰 조건을 고정하고 상태 i에서 i+1로 가는 backbone이다. h⁎는 그 후보의 현재 history 및 초기 상태를 고정한 순차 재계산, hⁿ은 native history 순차 기준이다. 둘은 진단·오프라인 label 전용이다. h⁎를 찍느라 online cache, RNG, scratch 또는 ring이 변하지 않게 한다.

| Ouro 순서 | 실제 계산 | 금지/주의 |
|---|---|---|
| R1 | h₁=F₀(h₀), v=h₁−h₀. 과거와 현재 R1만으로 p₂, p₃를 **각각** 생성 | h₂, y₃, y₄, 현재 토큰의 미완료 ring 금지. p₄는 별도 출력 prior 실험에만 쓴다. |
| R2 한 배치 | 입력 [h₁, p₂, p₃] → 각 bank [1,2,3] → [h₂, y₃, y₄] | h₂=F₁(h₁), y₃=F₂(p₂), y₄=F₃(p₃). p₄를 F₄에 넣지 않는다. |
| 보정 | e₂=h₂−p₂, z₃=y₃+A₂(e₂), d₃=z₃−p₃, z₄=y₄+A₃(d₃) | e₂는 현재 history에서 관측된 오차다. y₃−p₃는 h₃*−p₃의 proxy다. A는 추가 backbone 호출 없이 계산한다. |
| 채택 | z₄로 readout, [h₀,h₁,h₂,z₃]와 실제 평가 입력의 차이를 KV 정책에 전달. 완료 후 memory 기록 | h₂와 z₃를 바꾸면 현재 출력 외에 다음 토큰도 달라질 수 있다. |

**Huginn.** 첫 순차 호출 뒤 첫 병렬 창은 h₁이 기준이다. 창 (a,W,S)에서 입력 depth a..a+W−1, 확정할 출력 a+1..a+S, 다음 창에 넘길 임시 출력 a+S+1..a+W다. 기존 carry는 그대로 넣고 마지막 가용 depth r부터 새 입력 r+1..a+W−1만 예측한다. 첫 창은 r=a, 이후에는 가장 깊은 carry가 r이다. 매 창 실제 X,Y,Z 및 depth 목록, 마지막 짧은 창까지 검산한다. 첫 관측 y[a+1]−X[a+1]이 **carry에 대한 차이**인지 **새 예측에 대한 차이**인지 표시한다. 뒤 창의 h⁎와 현 창 시작점에서 다시 푼 순차 기준도 분리한다. 새 입력이 없는 창은 P 사용률 분모에서 뺀다. mix 입력과 동일 토큰 carry를 다른 상태로 관리한다.

### 2.2 대형 실행 전 필수 gate

1. **독립 기준기.** production parser·group·commit과 수식을 공유하지 않는 작은 FP64 CPU 기준기를 둔다. depth에 따라 다른 affine Fᵢ, 비선형 toy, 알려진 Jacobian, 서로 다른 bank sentinel로 입력 순서·부호·offset·누적/증분·마지막 partial window·carry·A₂→A₃를 수치 대조한다. affine에서 Aᵢ(d)=Jᵢd면 순차 해가 나와야 한다. 실제 모델에서는 동일 snapshot에서 각 lane을 개별 실행한 결과와 대조한다.
2. **경로와 무효 연산.** R2 직전 입력 및 직후 raw 출력을 계측한다. 고정 history에서 p₃·나머지 입력 고정, H OFF이면 p₂만 바꿔도 현재 Ouro logits는 불변이다. 미래 KV는 바뀔 수 있다. K 후처리만 바꾸면 현재 logits 불변, H gain=0이면 OFF 복원, response 식은 d=0이면 0이다. 직접 출력 회귀는 별도 분류한다. 의도한 nonzero fixture에서 P와 H를 각각 바꾸면 대응 출력이 변해야 한다. gain=0, 상수 fallback, 같은 수식 중복을 새 방법으로 세지 않는다.
3. **인과성.** 미래 토큰·정답·교사 버퍼를 교체해도 그 직전까지 온라인 결과가 같아야 한다. online 실행에서 teacher/F_diag/JVP 접근은 즉시 실패시킨다. profile ID와 요청 ID를 추적한다. reset, reorder, ring wrap 전후, 다른 요청 교체, padding, 다양한 prefix 길이와 B=1/다중 배치에서 독립 요청과 대조한다. 잘못된 bank, swap된 key/value, 미래 label, 누락된 H, 잘못된 mask를 일부러 넣어 검사가 실패함을 확인한다.
4. **지연 경로.** 별도 2+3 lane에서 시점 t의 R1에 F₃(z₃[t−1])를 병렬로 얹는다. 이전 위치의 RoPE·causal mask로 계산하고 유효할 때만 bank 3의 t−1을 R2 전에 덮는다. 채택 입력에서의 재평가이며 native h₃*를 뜻하지 않는다. 첫 토큰·요청 경계·종료·padding·pending reset·prefix 불변을 검사한다. 두 Ouro 모두 독립 순차 재평가와 대조한다. drop은 출력·쓰기·검색 memory 모두 폐기해 기본 경로와 대조한다. response memory만 쓰는 실험은 별도 이름을 준다. V10의 dx+need_rec 금지 조건을 무작정 제거하지 않는다. lane별 hook 분리와 shape 검사를 먼저 한다.
5. **분기.** 같은 시작점에서 pre/core/post KV, 이전 위치, scratch, mix, carry, key·value·ptr·valid, pending, feature cache, RNG를 복제한다. 기준 단독=all-base, 후보 단독=all-candidate를 개입 구간 전체 및 동일 continuation에서 검증한다. 한 토큰 logits-only 교체는 이후 teacher-forced 상태에 영향을 주지 않아야 한다. 개입 외 구간까지 checksum을 대조한다.
6. **수치와 비용.** 모든 모델에서 Full, 순차 대조, B, V10 대표, R 및 동결 arm마다 eager/graph, 실제 품질·시간 경로를 같은 유효 token 64개 이상으로 비교한다. logits, NLL, 중간 입력, per-layer K와 V, memory, fallback과 호출 수를 검사한다. 결정적 동일 경로는 bitwise, 다른 커널은 pilot에서 동일 연산 반복 오차와 FP32 대조로 tensor별 atol/rtol 및 NLL 한계를 먼저 동결한다. NaN/Inf, 초과·누락, 다른 계산 그래프는 실패다. 수치 잡음보다 작은 차이를 개선으로 판정하지 않는다. 실제 core hook으로 호출·lane·추가 projection·부분 재실행을 집계한다.
7. **재현 보장.** arm 문자열, 해석된 설정, 실행 trace, 결과표가 일치해야 한다. 코드 SHA·dirty diff hash·모델 revision·split·seed·설정·환경이 다른 결과의 자동 합산을 막는다. 실패한 shard는 덮어쓰지 않고 재시도 ID와 유효성 판정을 남긴다. S0, 변경된 각 경로, 동결 직전 및 결과 집계 직전에 gate를 반복한다. 독립 집계기로 소표본 NLL과 문서 수를 재계산한다.

## 3. S1–S2 · Predictor

기준 상태 b=hᵣ 또는 carry, v=b−hᵣ₋₁(실제 가용 상태 사용), 거리 k의 목표 w⁎ₖ=h⁎ᵣ₊ₖ−b, 예측 pᵣ₊ₖ=b+ĝₖ ûₖ. Ouro는 k=1,2를 따로 채점하며 p₂ 예측을 필수로 둔다. 모든 모델에 공통식 → 같은 식의 모델별 계수 → 고유 신호 추가 순서로 시험한다.

**P1. 검색 실패와 정보 부족을 나눈다.** 같은 snapshot에서 최근 M={8,32,128}개 토큰을 고정한다. 기준은 복사, 선형 b+kv, 감쇠 외삽, 직전 토큰, 평균, 무작위, V9, V10이다. (a) 실제 검색, (b) 사후 최선 단일 이웃, (c) 실제 top-n 공간의 oracle 계수, (d) 전체 공간의 oracle 계수를 비교한다. W를 과거 변위 열로 두고 최소화하는 값은 ‖Wα−w⁎ₖ‖²다. nonnegative, ridge, 자유 최소제곱과 effective rank·계수 norm을 기록한다. 방향 최선과 L2 최선을 구분하고 동일 n과 동일 gain 대조를 둔다. 같은 공간 차원·노름의 random 및 matched shuffle도 낸다. oracle은 진단 전용이며 hidden 최선이 PPL 상한이라는 가정은 하지 않는다.

- W를 실제 과거 raw 출력, 채택 상태, 실제 재평가된 쌍, 별도 calibration bank, 과거 순차 oracle로 구분한다. 동일 과거 후보군에서 가능한 비교를 하고 희소 label의 coverage를 기록한다. raw→oracle 차이가 크면 과거 값 품질, (a)→(c)면 계수, (c)→(d)면 이웃 선택을 우선 개선한다.
- 거리별 cosine, norm ratio, 전체 상대오차, retrieval recall@1/4/8, 방향·크기 한쪽만 oracle로 바꾼 현재 KL 및 own-history ΔNLL을 보고한다. 영벡터의 cosine은 제외하되 비율과 L2는 남긴다.

**P2. 무엇을 보고 이웃을 고를까.** v 단독과 V10의 v + 직전 토큰 V bank 2−1 sketch(각 .5)를 기준으로 한다. h₀,h₁, embedding/prelude, R1 attention·MLP, 과거 K/V 요약, Huginn adapter의 state/prelude 기여·carry 속도를 한 항씩 비교한다. 새 후보는 **layer별 residual 경로**다. 앞/중간/뒤 구간별 norm, 방향 전환, v와의 cosine, 고정 random projection 32/64차원을 이용한다. 이전 토큰 feature의 시점도 key에 붙인다. 검색 순서만 바꾸는 조건과 예측 회귀에도 쓰는 조건을 분리한다. 실제 attention 기여량을 측정하지 못하면 V bank 대체값이라고 명시한다.

**P3. 무엇을 이웃에게서 가져올까.** 누적 wₖ 직접 예측, 증분별 예측 후 합산, 기존 예측의 잔차, profile 평균 + 온라인 중심화 잔차를 비교한다. 같은 이웃·계수·선형 gain이면 누적과 증분 합이 일치하는지 먼저 확인한다. 이후 거리별 이웃·감쇠·직교 성분 중 하나씩 바꾼다. Ouro에서 h₂−h₁은 관측 가능한 과거 label이다. h₃* 대신 과거 y₃, z₃를 사용할 때는 입력 p₂와 당시 e₂도 함께 저장한다. **p₂가 바뀌면 y₃의 분포도 바뀐다.** 과거 p₂=h₁인 기록만으로 새 p₂ 경로를 평가하지 않는다.

**P4. 방향과 크기, 신뢰도를 분리한다.** top-n={1,4,8}, ridge={.001,.01,.1}, 고정 gain={.125,.25,.5,1}, 설명률, 이웃 합의도, 유사도 margin, 과거 관측 가능한 오차로 선택한 gain을 단계적으로 비교한다. calibration에서 방향을 고정하고 비음수 L2 최적 투영과 NLL 기준 감쇠를 따로 맞춘다. 거의 0인 v, cold start, 이웃 없음, 낮은 합의도는 복사/기존식/profile prior로 분리한다. 이득이 고신뢰 subset에 몰리면 사전 정보만 쓰는 연속 shrinkage로 재검증한다. coverage·유효 사용률·ms까지 낸다.

## 4. S3–S5 · Hidden Corrector

### 4.1 S3에서 다시 모을 것

먼저 서버에서 과거 profile의 실제 존재 여부·스키마·모델·precision·split·P·H·history·cache 규약을 검증한다. [CORROP V5](../RESULTS_CORROP_V5.md)와 [Ouro bridge](../findings/lf_v5_ouro_corrector_bridge.md)는 가설의 출발점이다. `$LF_RAW/corrop/v3/profiles`, `$LF_RAW/lf_v2/profx2`, `$LF_RAW/corrop/v5/v5_splits_fit`는 확인할 후보 경로다. provenance가 불명확하거나 test와 겹치면 제외하고 재수집한다. 예전 3회 실행에서 맞춘 계수는 2회 실행 대조군으로만 쓴다.

B, V10, 새 P 상위 2개 이상(연구 구성 포함)으로 실제 rollout에서 x, y=Fᵢ(x), z, d=z−x, 관측 feature φ, 창·lane·이력 종류를 채취한다. 같은 snapshot에서 다음 세 양을 구분한다.

| 양 | 정확한 정의 | 답하는 질문 |
|---|---|---|
| T | Fᵢ(z)−Fᵢ(x) | 채택한 입력으로 다시 실행했다면 출력이 얼마나 바뀔까 |
| Bᵢ | h⁎ᵢ₊₁−Fᵢ(z) | 채택한 입력 자체의 오차가 얼마나 남았나 |
| Eᵢ | h⁎ᵢ₊₁−y = T+Bᵢ | 순차 목표까지 총 얼마를 바꿔야 하나 |

보정 후 오차는 A−Eᵢ다. ‖A−T‖, ‖Bᵢ‖, 내적과 합성오차를 함께 보고한다. 동일 history에서 d 크기 {0,.25,.5,1}배의 정확한 유한 응답과 FP32 JVP를 비교한다. 연쇄 A₃의 학습용 입력은 **실제 A₂ 출력**으로 만든다. family 단위 교차 적합으로 앞 단계가 본 적 없는 문서에 낸 출력으로 뒷 단계를 맞추고, 최종 결합 뒤 새 rollout으로 분포 이동을 확인한다. Huginn도 이전 창부터 실제 후보를 실행한다.

### 4.2 S4–S5의 필수 비교

**H1. 국소 응답.** OFF, identity, scalar, V9·V10, d의 y−x 평행/직교 분해부터 재현한다. 이후 입력 x, 출력 y, z, d, ‖d‖/‖x‖, 방향 정렬, R1·R2의 구간별 residual 변화, P의 신뢰도, 이전 창의 실제 재평가 차이를 차례로 추가한다. 큰 벡터를 더하기 전에 조건부 gain으로 쓰는 경우를 비교한다. 입력을 작게 움직였을 때만 선형성이 높다면 크기별 damping과 방향 회귀를 비교한다.

**H2. 가장 먼저 확인할 가설은 앞쪽 예측 오차의 전달이다.** 같은 R2 출력을 고정하고 다음 경로를 모두 평가한다.

| 방식 | Ouro 계산 | 분리할 효과 |
|---|---|---|
| Local chain | z₃=y₃+A₂(e₂), z₄=y₄+A₃(z₃−p₃) | 원래 목표인 단계별 재평가 근사 |
| Intermediate | z₃=p₃+C₂₃(e₂,φ), 이후 같은 A₃ | h₃*−p₃를 더 잘 추정할 수 있는가 |
| Direct | z₄=y₄+C₂₄(e₂,y₃−p₃,φ) | 마지막 잔차 E₃를 바로 추정하면 더 나은가 |
| Hybrid | local chain + 남은 E₃ 잔차에 대한 축소 보정 | 선형 응답으로 남는 부분을 관측값이 설명하는가 |
| Final only | z₃=y₃, z₄=y₄+A₃(y₃−p₃) | 앞 lane의 명시적 오차 전달이 필요한가 |

- **구체적인 첫 식.** 예측 전 정보 φ₀만으로 목표 u와 e₂의 조건부 평균을 추정한다. u는 h₃*−p₃ 또는 h₄*−y₄다. residual u′, e′를 만들고 `G = Cov(u′,e′) (Cov(e′,e′)+λI)⁻¹`를 저차원에서 맞춘다. 추론식은 `û = μu(φ₀) + G(e₂−μe(φ₀))`다. μ만, G만, 전체, e₂를 섞은 경우를 비교한다. 다음 단계에서 y₃−p₃와 내부 신호를 더하고 같은 조건의 잔차 비교를 반복한다. e₂는 기존 정보에서 결정되므로 관측 가능한 계산량 내 추가 예측력으로만 해석한다.
- Huginn은 첫 창의 첫 오류, 이후 창의 첫 carry 재평가 차이, 처음 새로 예측한 입력에 대한 앞 lane의 차이를 따로 넣는다. 목표는 다음 lane, 다음 commit 경계, 마지막 출력 순이다. **아직 계산 전인 창의 신호는 사용할 수 없다.** commit 경계 이후 효과는 원래 sliding으로 끝까지 전파한다.
- 명시적 e₂ 항을 빼는 비교에서는 h₂와 p₂ 등으로 그대로 복원되는 feature도 점검한다. raw y₃ 등을 유지한 조건은 '명시적 경로의 추가 효과'라고 쓴다. 동일 신뢰도·거리·크기 내 shuffle, norm-only, direction-only, 부호 반전, 동일 비용 random basis를 둔다.

**H3. R2 이후 재검색.** 과거 P 이웃 그대로, V10 raw d secant, R2 관측 e₂·y₃−p₃·R1/R2 내부 신호로 다시 검색, 두 이웃 집합 합치기를 같은 메모리로 비교한다. 이웃 교체율·응답 cosine·현재 KL·rollout NLL을 측정한다. 과거에 label이 실제로 생긴 시점과 검색 가능 시점을 기록한다.

- Ouro 기본 폭은 동일 bank의 두 번째 실행이 없다. 온라인에는 실제 관측한 e₂와 proxy 쌍만 저장한다. 진짜 T/E label은 분리한 offline bank에서만 가져온다. 별도 지연 lane은 이전 토큰의 F₃(z₃)−F₃(p₃)를 줄 수 있다. 이는 그 채택 입력의 응답이다. 대응 token ID·원래 history·depth를 맞추고, 원래 P 이웃의 ring 인덱스를 한 토큰 늦은 memory에 그대로 쓰지 않는다.
- Huginn은 같은 토큰·depth의 중첩 창에서 얻은 (x′−x, y′−y)와 과거 토큰 쌍을 분리한다. 두 평가의 history·조건이 같은지 확인한다. 관측되지 않은 응답을 0 label로 채우지 않는다. 정답 profile, 실제 online 쌍, proxy의 차이를 표로 남긴다.

**H4. 조건부 calibration.** 공통 scalar → 평행/직교 2계수 → ridge 저랭크 8/16/32/64 → 신뢰도·크기·정렬 기반 4/8/16개 그룹별 계수를 비교한다. 표본 적은 그룹은 global로 수축한다. 선택 입력은 online으로 제한하고 oracle 그룹 선택과 실제 routing 사이 격차를 잰다. singular value cap, 출력 norm cap, damping, chain 길이별 증폭률과 p95/p99를 본다. 응답식에는 A(0)=0을 강제한다. 과거 fit 그대로/새 P로 재보정/다른 P로 이식 대조를 둔다. 두 계열에 동일 식과 동일 계수, 동일 식에 개별 계수, 모델 고유 신호를 각각 보고한다. 차원이 다르면 무차원 gain과 규칙만 이식한다.

**H5. 목적함수.** 같은 feature와 rank에서 T 최소제곱, E 최소제곱, readout 민감 방향에 가중한 근사, 소수 gain의 실제 KL/rollout NLL 선택을 비교한다. KL은 순차 기준 분포에서 후보 방향으로 정의한다. hidden이 좋아지는데 NLL이 악화되면 oracle T, oracle E, teacher 방향만, teacher 크기만 바꿔 어느 목표가 어긋나는지 확인한다. readout·정답 기반 선택은 오프라인에 한정한다. 마지막 상태 직접 보정과 국소 응답 근사를 섞어 성과를 주장하지 않는다.

## 5. S6 · 결합과 인과성

1. **완전 2³ 실험.** Ouro 비트는 (p₂ 예측, p₃ 예측, H chain)이다. 각각 OFF는 h₁ 복사, h₁ 복사, z₃=y₃ 및 z₄=y₄다. V10의 P/H/K 비트와 별도 이름을 쓴다. 000부터 111까지 모든 조합을 같은 K에서 평가한다. Δ는 앞 조건 NLL에서 뒤 조건 NLL을 뺀 값이다. 110−010은 H 없이 p₂를 넣은 효과, 111−011은 H가 있을 때 p₂ 효과, 111−110은 H 효과, 두 p₂ 효과의 차이는 상호작용이다. 111−101도 낸다. Huginn은 (첫 창 새 입력 P, 이후 창 새 입력 P, H)로 정의하고 OFF는 마지막 가용 상태 복사, carry 유지다. 첫 창에서 최근거리/먼거리 분리도 한다.
2. **경로 고정과 재최적화를 분리한다.** 위 표는 동일 계수로 mask만 바꾼다. P를 바꾸며 과거 값까지 달라지는 전체 rollout과 p₃를 고정한 단일 snapshot을 구분한다. 이후 각 P에 H를 다시 맞춘 비교를 추가한다. B에서 P만, H만, 둘 다 교체한 2×2와 V10 대표 대비도 별도로 낸다.
3. **현재와 미래.** 공통 snapshot에서 1, 32 token 개입 뒤 동일 baseline으로 복귀한다. logits만, KV만, mix만, ring만, pending만, 전체를 교체하고 현재와 이후 1/8/32/64 token ΔNLL, 완전 own-history를 따로 낸다. 동일 유효 문서·위치만 비교한다. 지연 쓰기는 이전 bank의 변화와 다음 pending 기록을 분리한다.
4. **KV 조건 고정.** 기본 폭의 P/H 결과가 본표다. 두 Ouro에서는 R·E와 대응 성분 제거군을 기본 4 lane, 5번째 계산 후 폐기, 지연 쓰기, 응답 memory만, 둘 다로 비교한다. S0 A4의 동일 K 비교를 유지한다. extra lane 개선을 기본 폭 성과로 합산하지 않는다. Huginn은 동일 dl .5에서 먼저 평가하고 K OFF 감도와 첫 창/후속 창 차이를 확인한다.

## 6. 실행 규모와 순서

**여유 있는 장기 실험으로 편성한다.** V10의 약 70 GPU-h는 일부 큐 합계일 뿐이다. V11의 상한으로 사용하지 않는다. 실행 시작 전 실제 할당, 기간, 디스크·메모리와 pilot 처리율로 단계별 예상 GPU-h, wall time 및 여유분을 갱신한다. 이 계획은 할당 확대 권한을 주지 않는다. 물리 GPU 0–5 중 가용 장치만 UUID로 검증한다. 6/7 사용, 기존 작업 중단·간섭은 금지한다. 빈 자원이 충분하면 Ouro 두 크기와 Huginn에 독립 큐를 주고 병목에 따라 재배치한다. 같은 GPU의 timing과 다른 작업은 겹치지 않는다.

| 단계 | 권장 규모 · 패널별 독립 문서 수 | 다음 단계에 넘길 근거 |
|---|---|---|
| S0 | toy → 2–4개 smoke → V10 dev 16 및 필요 시 당시 전체 해당 split | 감사표, 수정·회귀 증거, 호환 baseline, split과 시간 예측 |
| S1 | dev 64, FP32 진단 층화 추출, BF16 전체 rollout | P1 정보·검색·계수의 격차, causal bank별 coverage |
| S2 | dev 64 → 별도 확장 dev 128 이상 | P2~P4 전 계열과 2차 개선, 모델마다 P 2–4개 |
| S3 | fit 256부터 512/1024까지 학습곡선, 별도 calibration 128 이상 | 실제 P별 profile, T/Bᵢ/Eᵢ 분해, calibration 포화 여부 |
| S4 | dev 및 확장 dev, H1/H2/H4/H5 | chain과 direct 비교, 실패 원인별 2차 개선 |
| S5 | 동일 dev, 별도 장문과 cold start | H3 재검색, online/offline label 차이, 비용 |
| S6 | 확장 dev에서 결합·후속 탐색 후 validation 128 이상 1회 | R, E, 비교군, timing, 효과 판정과 코드 동결 |
| S7 | 새 test 256 이상 목표, 필요 표본에 따라 사전 확대 | 독립 확증, 원래 목표와 실제 Pareto, 미해결 항목 |

- 규모는 모델별 nat/sol 각각의 목표다. 독립 family를 먼저 확보한다. 기존 모든 노출 split, 신규 fit/calibration/dev/확장 dev/validation/test 사이 ID·원문 hash·유사 중복과 같은 문제의 다른 풀이를 검사한다. V10 dev 재현은 감사·탐색 전용이다. 모델 간 가능한 한 같은 원문을 사용한다. 정규화 통계·PCA·이웃 bank·계수 fit은 fit 세트에서만, shrinkage·gain은 calibration에서, 탐색은 dev에서 한다. test는 마지막까지 열지 않는다.
- pilot과 dev의 문서별 paired 분산으로 ΔNLL .001 및 .002 수준 차이의 검출력을 추정한다. 부족하면 **test를 보기 전** 독립 문서 수를 늘린다. 자료 부족 시 재사용으로 n을 부풀리지 않는다. 실제 n, 유효 토큰, 검출 가능 차이와 미확증 사유를 공개한다. 기본 평가에서 최대 256개 유효 next-token을 채점한다. prefix, EOS, 정답 mask, tokenizer, Huginn 초기 seed를 고정한다. 별도 긴 문맥은 동일 문서·동일 채점 구간에서 prefix 512/2048을 비교한다. 짧은 sol과 이어 붙인 문서는 따로 표시한다.
- 각 원리의 대표 한 개 이상을 세 모델의 실제 history에서 실행한다. 공통 snapshot의 싼 진단으로 조합을 좁힌 뒤 평균 개선, 최악 패널, 시간 관점의 대표를 유지한다. R을 별도 보존한다. 계산량이 부족하면 중복 grid부터 줄이고 검증·필수 비교·독립 평가를 남긴다. checkpoint와 resume manifest를 유지하고 중단 시 누락 및 재개 명령을 쓴다.

## 7. 유망한 가설을 더 파는 기준

실행자는 범위 안에서 추가 실험을 설계해 계속할 수 있다. 각 모델 × P/H에 **기본 비교 → 관측에 따른 1차 수정 → 남은 실패 항을 겨냥한 2차 수정 → 확장 dev 재현**을 채운 뒤, 아래 신호가 있으면 세 번째 이상도 진행한다. 추가 탐색은 validation 전 dev에 한정한다. 후보마다 질문, 사용 가능한 시점, 한 가지 변경, 반증 조건, 고정한 대조군, 예상 비용, 실행 SHA, 실제 결과, 다음 결정을 기록한다.

| 관측 | 추가 실험 | 반증 또는 분기 기준 |
|---|---|---|
| 실제 검색과 oracle span 차이가 큼 | R1 layer 경로로 재정렬, R2 관측 후 재검색, coefficient만 교체 | 같은 n의 random·mean·shuffle과 차이가 없으면 과거 값 품질을 바꾼다. |
| 과거 순차 bank만 좋음 | 과거 e₂를 이용한 proxy 편향 보정, 관측한 재평가 쌍만 사용, profile prior | 실제 얻을 수 있는 label에서 이득이 사라지면 oracle 의존으로 기록한다. |
| e₂가 특정 조건에서만 유용함 | 조건부 G, 직교 잔차, 신뢰도별 damping, 별도 입력 신호를 하나씩 제거 | 같은 크기의 교란과 같거나 calibration이 다른 P에서 붕괴하면 분포 의존성을 정량화한다. |
| 국소 T는 좋아지나 전체는 악화 | T/E 목표 교체, 중간 경계만/마지막만, 전달 길이 제한, 오차 증폭 추적 | 입력항과 응답항의 상쇄가 깨지는지 확인한다. |
| nat과 sol의 부호가 반대 | 공통 길이·위치·신뢰도별 paired 재비교, 패널 ID 없이 관측 신호로 shrinkage | 특정 패널을 알려줘야만 좋아지는 규칙은 온라인 후보에서 제외한다. |
| 품질 신호는 좋고 시간만 손해 | 검색·projection 묶기, 작은 선형계 재사용, hook 비용 제거 및 동치성 재검사 | 같은 수치 경로에서 실측한 결과만 속도 개선으로 인정한다. |

한 가설이 독립 dev 묶음에서 반복되거나, 강한 oracle 격차·효과 방향 반전·설명되지 않는 이상치가 있으면 기전을 분리할 후속 실험을 최소 하나 수행한다. 반대로 충분한 표본과 정상 구현에서 두 번의 구조적 수정 후에도 차이가 없고 정보 상한이나 비용으로 설명되면 해당 조건만 종료한다. CI가 넓으면 불확실로 둔다. 새로운 아이디어 때문에 필수 6칸(3모델×2축)과 S7을 밀어내지 않는다.

## 8. 동결·판정·보고

- **선택.** validation을 열기 전에 dev 후보, 동률 규칙과 선발 코드를 고정한다. 주 후보 R은 기본 폭·고정 K·전체 새 입력 P·연결 H를 만족하는 후보 중 B 대비 두 패널 ΔNLL의 최댓값이 가장 작은 것이다. .0005 이내 동률은 두 패널 평균, B1+B8 ctx 2048 실측 p50 합, 메모리, 고정 ID 순으로 푼다. E도 같은 규칙으로 별도 선발하며 추가 lane은 별도 표다. validation 양쪽에서 이기지 못해도 R을 가장 유리한 단일 축으로 바꾸지 않는다. 후보가 gate를 못 통과하면 원인과 수정 이력을 남긴다.
- **test 전 커밋.** 모델별 R/E와 pure online 및 calibrated 대표, 기준군, 비용 다른 후보, 2³와 성분 제거군, 주 대비·보조 대비, 코드·계수 hash, split·seed·평가·통계 규칙을 동결한다. 이후 재선정하지 않는다. 동결 후 구현 결함은 영향 범위를 명시하고 기존 결과 무효 처리 후 수정한다. 이미 본 test로 튜닝하지 않는다. 선택에 영향이 있으면 새 family로 재확증한다.
- **첫 표는 Full 대비다.** PPL=exp(유효 token NLL 총합/유효 token 수). nat과 sol 원값·Full 대비 비율·차이, 실제 순차 시간, 호출·lane, 성분별 추가 비용을 낸다. 같은 문서 family로 paired bootstrap 10,000회, 매번 token 가중 통계 재계산, 95% CI와 표본 수를 보고한다. 모델별 R−B가 양쪽 CI 상한 <0일 때 두 패널 개선이다. V10 대비·빠른 순차 대안 대비는 따로 판정한다. P 단독, H 단독, p₂ 추가 효과(Huginn 첫 창 P), P×H를 독립 성과로 주장할 때 모델 내 사전 지정 대비×패널에 Holm 보정을 적용한다. 다중 모델 통합 주장은 별도 보정한다. 유의하지 않음과 동등성을 구별한다.
- **속도.** 실제 배포 가능한 동일 BF16 구현, 동일 엔진·배치·문맥에서 Full과 순차 대안을 모두 잰다. B=1/8/32 × ctx=512/2048, shuffle된 독립 5회 이상, warm-up 및 동기화, TPOT p50/p95, tokens/s, peak 및 요청별 memory, 검색·추가 lane·KV·동기화 포함 시간을 보고한다. 실행 간 변동이 크면 장비 부하와 clock을 확인해 반복한다. OOM은 누락 대신 실제 조건과 원인을 표시한다. 시간 차이 ±2%를 벗어나면 인접 대안을 그대로 표시한다. 호출 수 감소만으로 속도 향상을 주장하지 않는다.
- **최종 과제.** PPL과 task Accuracy가 최종 목표다. 별도 자유 생성 승인이 있는 경우에만 동결한 Full/B/V10/R/E/순차 대조로 GSM8K·MATH-500의 greedy, 동일 프롬프트·채점기·최대 길이·종료 규칙을 고정하여 paired accuracy, 생성 길이, 잘림, E2E를 보고한다. 미승인 시 미측정으로 두고 PPL 또는 Top-1 agreement로 대체하지 않는다.
- **산출물.** `lf_v11` 이름 공간만 새로 사용한다. `configs/lf_v11/`에 split, audit, registry, 후속 가설, freeze, `tests/`에 독립 기준기·회귀·누출 검사, `results/lf_v11/`와 `analysis/lf_v11/`에 공개 가능한 집계와 재현 도구를 남긴다. 원문, raw tensor, 계수 파일·가중치, 비밀정보는 올리지 않는다. 재생성 명령과 hash를 기록한다.
- **진행 기록.** 감사·수정/검사 → 탐색 코드·단계별 결과 → test 전 동결 → 최종 결과를 분리 커밋한다. `RUN_STATUS_LF_V11.md`에 모델×축별 상태, 실행 명령, 실제 GPU UUID·점유 시간·wall time, 실패·재시도·누락·잔여 가설을 계속 갱신한다. `findings/lf_v11_{v10_audit,predictor,corrector,joint}.md`에 근거를 둔다. `RESULTS_LF_V11.md` 첫 페이지에는 Full 비교, 6칸별 실제 수식과 신호·사용률, p₂의 기여, 앞 오차 전달의 기여, 어떤 가정이 남았는지, 추가 비용을 한국어로 적는다. 기존 실험 브랜치에서만 작업하고 main 병합 및 최종 방법 확정은 하지 않는다.
