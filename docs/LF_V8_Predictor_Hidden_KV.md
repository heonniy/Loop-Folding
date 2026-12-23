# LF V8 — Pre-backbone predictor, post-backbone hidden corrector, KV corrector

연구자용 실험 설계 및 코딩 에이전트 인계 · 2026-12-24 KST · V7 기준 3966cff · 실행 전 계획

## 0. 이번에 답할 질문

**같은 backbone 호출과 같은 window에서 입력을 바꾸는 것(P), 현재 token의 출력을 보정하는 것(H), 다음 token이 읽을 KV를 보정하는 것(K) 중 어디에 비용을 쓰는 것이 효과적인가?**

Ouro-1.4B / 2.6B와 Huginn-3.5B만 실행한다. Dory, 새 stride 탐색, KV sharing, adaptive depth, 추가 모델 학습은 제외한다. RER는 세 개입의 성패를 설명하는 분석으로만 사용한다. [V7 실행기](https://github.com/heonniy/Loop-Folding/blob/3966cfff757461396976a005038b2e79b2dca575/src/loopfold/lf_v7_rig.py), [V7 결과](https://github.com/heonniy/Loop-Folding/blob/3966cfff757461396976a005038b2e79b2dca575/RESULTS_LF_V7.md), [V7 oracle](https://github.com/heonniy/Loop-Folding/blob/3966cfff757461396976a005038b2e79b2dca575/findings/lf_v7_oracles.md), [KV fork](https://github.com/heonniy/Loop-Folding/blob/3966cfff757461396976a005038b2e79b2dca575/scripts/lf_v7_kvfork.py), [이전 V6의 Huginn KV 실험](https://github.com/heonniy/Loop-Folding/blob/3966cfff757461396976a005038b2e79b2dca575/findings/lf_v6_huginn_kv.md)을 읽고 동일 입력·출력을 재현한 뒤 확장한다.

### V7 재분석에서 가져온 비교 기준

[실험 집계](https://github.com/heonniy/Loop-Folding/blob/3966cfff757461396976a005038b2e79b2dca575/analysis/lf_v7/e2_dev.txt)에서 다음 셋을 비교했다. 일반 텍스트 dev 16문서에서 얻은 native 대비 PPL 비율이다. 과거 기준 arm의 KV를 빌리는 fork와 각 arm이 스스로 KV를 생성하는 own의 차이가 크므로 현재 hidden 효과와 누적 KV 효과를 구분해야 한다.

| 모델 | V7 기준 arm | 방향 oracle, 기준 history 고정 | 방향 oracle, 자체 history |
|---|---:|---:|---:|
| Ouro 1.4B | 1.1230 | 1.0535 | 1.0190 |
| Ouro 2.6B | 1.0256 | 1.0176 | 1.0031 |
| Huginn | 1.0582 | 1.0295 | 1.0034 |

기준은 Ouro O13 constant+ret, Huginn W8/S4 constant+Jacobi다. 방향 oracle은 geo의 크기를 유지하고 정답 방향을 사용한다. Huginn의 위 진단은 mix를 쓰지 않았으므로 V8의 mix 조건으로 다시 확인한다. 입력을 바꾸면 실제 KV와 다음 시점의 oracle 목표까지 달라질 수 있다. 두 열의 차이를 별도 KV corrector의 인과 효과로 해석하지 않는다.

### 고정 조건

| 대상 | 주 실행 | 별도 대조군 |
|---|---|---|
| Ouro 두 크기 | O13, 첫 loop 포함 정확히 2회. R1=[0], R2=[1,2,3] | 동일 엔진 순차 D4, path03, O13 Jacobi 및 기존 ret. 3회 이상은 진단용 |
| Huginn D32 | V7 W8/S4 carry, 첫 loop 포함 8회. 마지막은 남은 depth 전부 채택 | 동일 시작의 순차 8회와 시간 인접 순차 후보, V7 mix, D32. W4/S2 16회는 최종 이식 확인에만 사용 |

- V7의 depth별 독립 bank, native prefill, own-history, 현재 위치 최신 KV 쓰기, 전처리, RoPE와 평가 코드를 보존한다. 공유·복사로 비어 있는 bank를 채우지 않는다. Huginn은 V7 mix0.5를 주 대조군과 후보 모두에 동일하게 적용하고 초기화만 바꾼 효과를 별도 기록한다. W4/S2 이식 시 V7 mix0.8을 양쪽에 적용한다.
- 기준선은 frozen backbone, 추가 학습 없는 방식이다. 이전 fit 계수 ret/lxe는 출처와 설정을 확인한 calibrated 대조군에만 허용한다. 과거 last-map용 계수를 Full KV에 직접 이식하지 않는다. teacher, 정답 투영 계수, 정확한 미래 상태, 추가 F 재실행은 진단 전용이다.
- 같은 token t에서 C는 t 이전의 읽기 전용 KV, x_i는 실제로 F_i에 넣은 입력, y_(i+1)은 출력이다. z_i는 앞 lane의 결과와 보정으로 새로 얻은 입력, d_i=z_i−x_i다. P는 호출 전, H는 병렬 출력 수집 후, K는 해당 depth에서 마지막 평가가 끝난 후 다음 token이 읽기 전에 실행한다. K는 현재 token의 attention/logit에 소급 반영하지 않는다.

## 1. P — 미래 입력의 방향과 크기 추정

### Ouro

1. R1의 h0,h1, 실제로 확보한 첫 loop 내부 출력, 이전 token에서 저장한 상태와 독립 history bank만 사용한다. R2는 [h1,p2,p3]를 한 번에 실행한다. h2=F1(h1)와 y3=F2(p2)는 R2가 끝나야 관측된다. 이들을 같은 R2의 p3에 넣으면 누출이다.
2. 우선 p2=h1로 고정하고 p3를 바꾼다. 동일 history의 순차 h2, 중간 근사 F2(h1), 순차 h3를 p3에 각각 대입해 허용 오차를 비교한다. 같은 노름의 과소·과대·직교 오차를 넣어 마지막 F3가 얼마나 회복하는지 측정한다. 이 단계는 oracle이다. 이후 유효한 후보에서 p2만 변경, p3만 변경, 둘 다 변경을 비교한다.
3. 실제 후보의 방향 원천은 (a) h1−h0, (b) 첫 loop 안의 attention/MLP residual, (c) 이전 token의 같은 depth 변위다. 이전 token은 실제 커밋된 상태만 쓰고 첫 token fallback을 기록한다. 내부 텐서 추출과 보관 비용도 포함한다. 동일 query로 다른 depth의 history를 읽는 선택적 attention probe는 별도 비용 arm으로 구분한다. 추가 전체 F는 금지한다.
4. 각 목표 t에 대해 t−h1의 방향 cosine, 크기비, 후보 부분공간에 투영한 상대잔차, 그 투영으로 실행한 최종 손실을 함께 본다. 한 정보군씩 추가하고, 이전 token을 섞은 음성 대조군을 둔다. 후보 벡터가 거의 0이면 constant fallback을 기록한다. 계수는 정답을 보지 않는 고정 감쇠 또는 관측된 과거 norm 비율만 사용한다. V7 constant/geo를 반드시 포함한다.

### Huginn

1. mix는 최초 h0의 초기화다. Window가 이동할 때는 기존 tail을 보존하고 **값이 없는 새 입력**만 예측한다. 동일 실행에서 초기화 효과와 새 입력 예측 효과를 섞지 않는다.
2. 비교는 anchor 복사, 가장 깊은 carry 상태 복사, 마지막 두 가용 상태의 차이를 감쇠해 외삽, 이전 token의 동일 depth 변화량을 더한 방법 순으로 한다. 입력마다 정보가 생성된 round와 절대 depth를 남긴다.
3. Prelude/adapter를 통과한 hidden 변화와 이전 token 정보를 각각 추가해 방향 설명력을 진단한다. Prelude 자체를 update 방향으로 단정하지 않는다. 초기·중기·후기와 신규 lane horizon별로 예측 오차, 다음 window까지 전달된 오차, 마지막 NLL을 연결한다.

**판정** H와 K를 끈 채로 공통 history에 한 token만 개입한 효과와 각자 KV를 누적한 효과를 나눈다. Oracle 개선폭과 실제 배포 후보 개선폭을 같은 표의 별도 열에 둔다. 단순 방향 외삽이 실패하면 실패한 horizon과 수직 오차를 남긴다.

## 2. H — 병렬 실행 후 hidden 보정

같은 X,Y,C를 저장하고, 먼저 K 쓰기까지 고정한 상태에서 보정이 현재 token을 개선하는지 평가한다. 그 다음 각 조건이 스스로 만든 history로 누적 실행한다.

- 목표 응답 T_i=F_i(z_i;C)−F_i(x_i;C), 근사 응답 A_i(d_i), 보정 출력 z_(i+1)=y_(i+1)+A_i(d_i). 동일 history를 fork해 T를 얻고 scratch를 복원한다. 입력 자체의 오차 F_i(z_i)−F_i(h*_i)와 응답 오차 A_i−T를 분리한다.
- 대조군은 A=0(Jacobi), A=0.5d, 기존 ret이다. 신규 후보는 관측된 현재 lane의 update, 직전 lane의 update에 d를 평행·직교 분해하고 성분별 감쇠를 적용한다. 같은 크기의 반대 방향을 대조한다. 다른 depth와 history의 차이를 동일 함수의 Jacobian으로 취급하지 않는다.
- Ouro는 (A2,A3)=(off,off),(on,off),(off,on),(on,on)을 분리한다. d2=h2−p2, z3=y3+A2(d2), d3=z3−p3, z4=y4+A3(d3)이다. A3와 K가 꺼진 경우 A2만 바꿔도 현재 logits는 불변이어야 한다. R2 이후 남은 recurrent step은 0이다. F3(z3)를 추가 실행한 값은 진단으로만 남긴다.
- Huginn은 같은 W8/S4에서 commit 경계에만 적용, carry tail에만 적용, 양쪽 적용을 분리한다. 재평가로 덮이는 값과 실제로 다음 입력에 반영된 값을 구분한다. 초기/중간/마지막 window에서 한 번만 보정한 결과와 계속 적용한 결과를 비교한다. 방향이 뒤집히거나 norm 오차가 줄면서 NLL이 악화되는 조건을 기록한다.
- 후보별 T와의 cosine, 크기비, 실제 ΔNLL, 다음 round까지의 잔차, 남은 실제 호출 수, 계수 계산·직렬 보정 비용을 함께 기록한다. 정확한 T가 좋아도 실측 후보의 개선이 없으면 보류한다.

## 3. K — Full KV 상태에서 현재 token의 KV 쓰기 보정

### 진단과 구현

1. 동일 prefix에서 현재 hidden 계산과 logits를 고정하고 쓰기만 분기한다. latest, 최종 채택 입력 z_i로 재계산한 conditional oracle, native bank swap을 분리한다. latest→conditional은 stale 입력을 교체할 여지, conditional→native는 채택 입력과 누적 history 차이를 포함한다. 재실행은 온라인 비용표에서 제외한다.
2. 실제 KV의 입력 변화는 **해당 depth를 마지막으로 평가한 입력**과 **최종 채택된 그 depth의 입력**의 차이다. 출력 z_(i+1)을 입력 z_i로 착각하지 않는다. lane의 최신 K/V와 입력 버전을 함께 저장하고 중복 보정하지 않는다. d=0은 no-op이어야 한다.
3. 학습 없는 첫 후보는 첫 내부 attention layer의 입력 전처리와 원래 K/V projection만 다시 적용하는 것이다. 모델별 adapter, norm, positional 연산을 그대로 따른다. K의 RoPE 위치를 검증하고 두 번 회전시키지 않는다. 같은 입력에서 실제 첫 layer K/V와 동치인지 검사한다. 이후 layer에서 같은 경계 변화를 재사용하는 방식은 근사로 분리한다. 내부 oracle 상한이 작으면 비싼 갱신을 확대하지 않는다.
4. 한 token 및 32개 연속 쓰기를 바꾼 후 +1,+4,+16,+64 token의 누적 평균 ΔNLL을 동일한 정답 token과 동일 후속 정책에서 비교한다. fork 수와 문서별 CI를 표기한다. 이후 전체 own-history에서 PPL, TPOT, 저장량을 확인한다. K 변경으로 현재 token의 고정 logits가 달라지면 누출 여부를 먼저 점검한다.

### 대상별 비교

- Ouro는 우선 Loop 3의 V만, K만, K+V를 교체한다. Loop 2 단독과 Loop 2+3을 추가한다. 특히 d2는 같은 history에서 실제 h2를 확보하지만 d3에는 z3의 추정 오차가 섞인다. 1.4B sol에서 관찰한 V 효과가 2.6B와 nat에서도 재현되는지 별도 판정한다.
- Huginn은 depth 0–7, 8–23, 24–31과 내부 layer 0/나머지를 구분한다. 최신 평가로 자연 갱신된 depth와 stale 입력이 남은 depth를 분리하고 두 그룹의 조건부 swap을 먼저 비교한다. 유효한 그룹에만 V-only, K-only, K+V를 적용한다. V6 last-map 계수의 성과를 Full KV의 근거로 사용하지 않는다.

## 4. 조합 실험과 판단 기준

세 축의 독립 비교 후 모델별로 실제 사용할 수 있는 후보를 각 한 개씩 고정한다. 독립 효과가 작더라도 조합 효과를 확인할 수 있도록 저비용 후보 하나를 남긴다. P0는 Ouro constant, Huginn 고정 mix + 새 입력 anchor 복사다. H0는 Jacobi, K0는 latest write다. K가 켜져도 H가 꺼진 경우에는 Jacobi가 채택한 z_i만 쓴다. K를 끈 조합에서도 P/H로 달라지는 이후 window의 실제 KV는 정상 반영한다.

| P/H/K | 의미 |
|---|---|
| 000 | 공통 기준선 |
| 100, 010, 001 | 각각 단독 효과 |
| 110, 101, 011 | 두 축 상호작용 |
| 111 | 전체 결합 및 한 축씩 제거한 결과 |

1. V7 parity smoke → 각 축의 공통 snapshot 진단 → 실제 후보 단독 pilot → 8조합 own-history → 동결 후 독립 평가 순서로 진행한다. 우선 dev nat/sol 각각 16문서 × 최대 128 token, 확대 48문서, test는 이전 실험과 family가 겹치지 않는 패널별 96문서 × 최대 256 token을 목표로 한다. 데이터 부족 시 실제 n과 탐색 여부를 표시한다.
2. 후보 선택은 패널별 paired ΔNLL·PPL과 실측 TPOT의 관계로 결정한다. 두 패널의 손익이 다르면 함께 제시한다. KL 단독 선발은 피한다. 테스트 전에 후보 최대 2개, 동일 시간 인접 순차 대조군, 프로필·분할·시드·판정 규칙을 동결한다. task accuracy는 동일 prompt와 생성 정책의 GSM8K 계열 및 MATH-500에서 측정하고 생성 길이와 E2E도 함께 기록한다. 저장소의 자유 생성 실행 범위를 확인하고 미실행 시 미측정으로 남긴다. Top-1 일치율은 정답률이 아니다.
3. FP32 국소 진단과 BF16 배포 실행을 구분한다. 동일 엔진 B1/B8, ctx 2048부터 시작하고 후보에 한해 확대한다. warmup 후 동기화 측정한 TPOT p50/p95, E2E, 처리량, peak memory, P/H/K별 추가 시간, 실제 grouped 호출·lane 수, 부가 attention과 KV write 비용을 기록한다. 품질과 시간은 모델, 코드, 설정, dtype, 프로필을 포함한 동일 실행 ID로만 결합한다. teacher 진단 호출은 분리한다.
4. Ouro는 path03 대비 개선과 순차 D4 대비 손실·속도를 동시에 보고한다. Huginn은 동일 호출과 유사 시간의 순차 실행을 구분한다. 문서/문제 단위 paired bootstrap 95% CI, 악화 조건, 비용 때문에 탈락한 후보도 공개한다. 기준선보다 개선이 없으면 그대로 결론을 낸다.
5. [AGENTS.md](https://github.com/heonniy/Loop-Folding/blob/3966cfff757461396976a005038b2e79b2dca575/AGENTS.md)와 [README.md](https://github.com/heonniy/Loop-Folding/blob/3966cfff757461396976a005038b2e79b2dca575/README.md)의 운영·데이터 범위를 확인한다. V7의 공용 모델 목록을 그대로 실행하지 않고 모델 allowlist를 검사한다. 새 작업은 lf_v8 namespace로 분리하고 과거 파일을 보존한다. 재현 코드·테스트·설정, RUN_STATUS_LF_V8.md, 세 축별 findings, RESULTS_LF_V8.md에 실측값과 한계를 기록한다. 개인 데이터, 원본 텐서와 가중치는 저장소에 올리지 않는다.
