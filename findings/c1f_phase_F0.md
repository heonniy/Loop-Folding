# C1-F Gate F0 — 사전검증(preflight) 결과

protocol `c1f-v1` · 2026-12-07 · H200×8 · 코드 커밋 `55fe909` (이 문서와 집계 결과는 다음 커밋)

> **범위.** F0는 Phase A를 시작하기 전에 측정 도구가 믿을 만한지 확인하는 단계입니다. 확인 대상은 엔진 충실도, 개입(intervention) 원시연산, 수치 floor, split, 재시작성, 비용입니다.
> 아래 smoke 수치(8문항×2위치)는 **도구가 맞게 동작하는지 보는 sanity 값일 뿐 연구 결과가 아닙니다.** Phase A 이후로는 진행하지 않았습니다.

## 0. 판정 요약

| 항목 | 판정 | 근거 |
|---|---|---|
| 엔진 충실도(engine = native) | **supported** | 4모델 모두 fp32에서 engine과 native forward의 logits가 **bitwise 동일**합니다(T1 prefill, T2 decode, T3 greedy 생성). bf16 차이는 native bf16 자체의 잡음과 같은 크기입니다. Dory bf16은 decode와 prefill 사이 rel 2%(top-1 0.88–1.0)인데, fp32에서는 0입니다. |
| 개입 원시연산(cand_core/readout, prefix 불변, JVP/VJP) | **supported** | fp32 기준: zero-control ≤ 7e-6, batch 불변 ≤ 7e-7, readout logit ≤ 7.4e-5, adjoint ≤ 6.6e-3, 재실행 bitwise 동일, prefix KV digest 불변 |
| 수치 floor | **supported (조건부)** | fp32 oracle KL ≤ 1.7e-7, 음수 KL ≥ −4.2e-7. **KL < ~1e-6은 0으로 해석**해야 합니다. |
| bf16 확인 실험 | **conditional** | 1% 섭동에서는 bf16 gain이 1.5–35배 왜곡됩니다. Ouro/Huginn은 10% 이상, Dory는 30% 이상에서만 fp32와 일치합니다. FD/Krylov는 bf16에서 쓸 수 없습니다. |
| split/재시작성 | **supported** | 4모델 모두 role 크기, group-disjointness, provenance, nested prefix, LODO, 재고정(re-freeze) 결정성을 통과했습니다. resume 단위테스트 7/7 통과. |
| 비용 | **supported** | mechanism tier 추정치: 모델당 0.8–2.3 GPU-h, rows ≤ 2 GB. 전체 Phase A는 H200×8로 수 시간 규모입니다. |

**Gate F0 verdict: supported (conditional).** 아래 §5의 조건(fp32 우선, KL floor, bf16 사용 범위, gsmsym 유효 표본수)을 지키면 Phase A를 시작할 수 있습니다. 연구자 검토를 위해 여기서 멈춥니다.

## 1. 실제 완료 그리드

| 작업 | ouro14t | ouro26t | huginn | dory |
|---|---|---|---|---|
| heldout 레퍼런스 추가 생성 (tag `c1fref`, native 설정) | 0 필요 | gsmp 60 | mmlupro 60 | math500/mmlupro/smallmath 각 60 |
| split 고정 (fit 200/cal 100/test 200/policy 100) | ✓ | ✓ | ✓ | ✓ |
| `validate_engine.py` bf16 (기존 reference) | ✓ | ✓ | ✓ | ✓ |
| `validate_engine.py` fp32 (신규 옵션) | ✓ | ✓ | ✓ | ✓ |
| `noise_floor.py` | ✓ | ✓ | ✓ | ✓ |
| `test_c1f_gpu.py` (fp32 + bf16) | PASS | PASS | PASS | PASS |
| fp32 smoke F1/F4/F7 (8문항×2위치, Krylov 8) | 8/8 | 8/8 | 8/8 | 8/8 |
| bf16 smoke (3문항×2위치, 동일 shape) | 3/3 | 3/3 | 3/3 | 3/3 |
| CPU: `test_c1f_unit.py`, `test_grading.py`, `test_c1f_split.py --refreeze` | ✓ / ✓ / ✓ (4모델) | | | |

실패와 재시도는 §6에 정리했습니다. 이 그리드에서 계획했지만 수행하지 않은 항목은 없습니다. 다만 Phase C용 테스트(exact-anchor Jacobi/Picard prefix, W/S 경계, approximate-anchor rollout)는 **아직 구현하지 않았습니다.** 해당 코드(F10)는 Phase C에서 작성합니다.

## 2. 관찰 (Observation → 반례 → 해석 → Technique implication)

### O1. Ouro는 bf16 반올림 오차를 depth를 따라 증폭하고, Huginn은 증폭하지 않습니다
- **관찰.** native bf16과 native fp32의 logits 차이를 비교했습니다. 긴 chat 프롬프트(1278 tok)에서 Ouro-1.4B의 rel-L2는 depth 1→2→4에서 0.6% → 2.9% → **11.8%** 로 커졌습니다(KL max 14.5, top-1 일치 0.94). Ouro-2.6B도 0.6% → 4.2% → **14.2%** 입니다(top-1 0.89).
  Huginn은 depth 4→32 전 구간에서 0.8–1.8%로 거의 일정합니다. Dory는 긴 chat에서 depth 1부터 3.9%로 크고, 2→4에서 6.3% → 9.0%(KL max 6.1 → 13.7)로 커집니다. 짧은 MMLU 연결 프롬프트에서는 1.1%에 머뭅니다.
- **반례.** 같은 Ouro라도 짧은 MMLU 연결 프롬프트(384 tok)에서는 depth 4에서도 1.0–1.2%에 그칩니다. 따라서 증폭은 "Ouro라면 항상"이 아니라 **context와 위치에 따라 달라지는** 현상입니다.
  기존 bf16 `validate_engine`의 T1에서 Ouro long-prompt KL이 11까지 나온 것도 같은 현상입니다. fp32로 다시 돌리면 engine = native가 bitwise로 성립하므로 엔진 버그가 아닙니다.
- **반례 2 (Dory).** Dory도 bf16 logit 편차가 depth를 따라 커집니다. 그러나 fp32 smoke에서 전 공간 1% 섭동 gain은 0.06으로 강한 수축입니다. "상태 gain > 1이면 출력 잡음이 증폭된다"는 단순한 대응은 massive 좌표가 norm을 지배하는 모델에서는 성립하지 않습니다. 출력 잡음은 readout 이방성과 소수의 확대 방향(σ_hi 최대 41)으로 설명해야 할 가능성이 큽니다.
- **해석.** 반올림 오차는 루프마다 1% 안팎으로 주입됩니다. 이것이 Ouro에서는 루프 Jacobian의 확대 방향(smoke Krylov σ_hi 9–48)을 타고 커지고, Huginn에서는 축소 방향(σ_hi 5–7, 무작위 방향 gain < 1)으로 흡수된다는 해석과 들어맞습니다. 즉 **production 정밀도 자체가 이미 모델별 error-propagation 실험**인 셈입니다.
- **Technique implication.** 근사 오차의 허용치를 0이 아니라 "native bf16 실행이 이미 만들어내는 편차"에 맞춰 잡을 수 있습니다. 다만 이 편차가 context마다 크게 달라지므로, 하나의 전역 상수로 쓰면 안 되고 위치별로 측정해야 합니다(Phase A F7/F8에서 bf16 floor를 함께 기록할 것을 제안합니다).

### O2. bf16은 작은 섭동의 전파를 측정할 수 없습니다 — 1% 섭동에서는 gain을 체계적으로 과대평가합니다
- **관찰.** 같은 key(uid, pos, anchor, direction, magnitude)로 bf16/fp32 F4 gain 비율을 비교했습니다.
  - mag 0.01: Ouro anchor 0에서 중앙값 **35–37배**, anchor 1–3에서 1.9–3.4배, Huginn은 전 anchor에서 1.5–2.2배.
  - mag 0.1: Ouro/Huginn 1.01–1.07배. mag 0.3: 1.00–1.01배.
  - **Dory는 다릅니다.** mag 0.01에서 4.5–9.5배, mag 0.1에서도 1.18–1.54배이고, mag 0.3에서야 1.00–1.10배가 됩니다. F7 top-1 flip도 18건입니다.
  - FD-JVP와 VJP의 adjoint 오차는 bf16에서 0.84–1.26으로(4모델), fp32의 ≤ 5e-3과 크게 다릅니다.
  - zero-control 오차는 bf16에서 0.7–1.6%(Dory 0.9%)입니다.
- **반례.** 행 수 parity와 F1·F7의 top-1 판정은 Ouro에서 bf16도 fp32와 완전히 같습니다(flip 0). 반면 Huginn에서는 F1 9건, F7 2건이 flip했습니다. "결정(decision) 수준에서는 bf16도 충분하다"는 말은 Ouro smoke에서만 성립하고 Huginn에서는 성립하지 않습니다.
- **해석.** bf16 출력에는 ‖F(h)‖의 약 1%(Dory 0.9%)에 해당하는 양자화 잡음이 늘 섞입니다. 주입한 섭동의 응답이 이보다 작으면 gain = 잡음/섭동이 됩니다. anchor 0(embedding, ‖h‖ ≈ 1)은 다음 상태의 norm(≈ 40)보다 훨씬 작아서 이 효과가 극단적으로 나타납니다.
  Dory는 한 루프 변위(0.3–0.6%)가 bf16 상태 잡음(0.4–1.0%)과 같은 크기입니다. 즉 **bf16 Dory에서는 후반 루프의 update 자체가 반올림 해상도 근처**에 있습니다.
- **Technique implication.**
  - 1% 이하 오차의 전파 연구(F1/F4/F7/F8)는 **fp32에서만** 수행합니다. bf16 confirmation은 Ouro/Huginn에서는 mag ≥ 0.1, Dory에서는 mag ≥ 0.3에서만 씁니다.
  - deployment 관점에서는 bf16 루프 출력에 이미 ~1% 잡음이 있으므로, 예측 오차를 1% 아래로 줄여도 얻는 이득이 없을 가능성이 큽니다. 이 가설은 Phase A에서 검증해야 합니다.

### O3. fp32 수치 floor와 음수 KL
- **관찰.**
  - oracle(진짜 상태) 대입 후 최종 KL ≤ 1.7e-7이고, zero-control 상대오차 ≤ 6.8e-6입니다.
  - KL이 음수인 행이 있습니다: Ouro는 F4 308–332행·F7 45–55행, Huginn은 F4 1736행·F7 34행, Dory는 F4 781행·F7 44행입니다. 최솟값은 −4.2e-7입니다.
  - 크기–방향 분해 항등식의 잔차를 ‖d‖²로 나누면 Huginn에서 최대 0.12가 나왔습니다. 이는 2차 예측기를 28 step 외삽해 ‖d̂‖/‖d‖ ≈ 650이 된 경우의 fp32 소거(cancellation) 오차입니다. (‖d‖² + ‖d̂‖²)로 정규화하면 4.7e-7 이하입니다.
- **해석과 implication.**
  - KL < ~1e-6, 상대오차 < ~1e-5는 **측정 불가 영역**입니다. Phase A에서 "영향 없음"과 "작은 영향"을 이 floor 밑에서 구분하면 안 됩니다.
  - 음수 KL은 clamp하지 않고 그대로 보고합니다.
  - 항등식 잔차는 scale-normalized 지표(`identity_scaled`)로 판정하도록 코드를 고쳤습니다(커밋 `55fe909`).

### O4. Cat0 split에는 데이터셋 간 중복이 있었고, gsmsym의 유효 표본수는 8 family입니다
- **관찰.**
  - digit-정규화 5-gram Jaccard ≥ 0.6으로 near-duplicate를 찾았고, GSM-Sym의 `original_question`도 연결했습니다. 그 결과 GSM-P ↔ GSM-Sym 사이에서 96쌍이 Jaccard 1.0으로 같은 원문제를 공유했습니다.
  - 이 중 24쌍은 **Cat0의 discovery/heldout 경계를 넘습니다.** gsmp/43(discovery)는 gsmsym family 24(heldout)와, gsmp/99(heldout)는 family 13(discovery)과 같은 원문제입니다.
  - C1F split은 이런 group을 하나의 role로 묶고, discovery uid가 포함된 heldout group은 제외해 누수를 차단했습니다.
  - gsmsym discovery는 **8개 family**(×3 variant ×4 instance)뿐입니다. 그래서 fit/cal 60문항이 실제로는 8개 group입니다(per-group cap 8). test/policy는 25 family에 cap 3입니다.
- **반례.** gsmp, math500, mmlupro, smallmath는 모두 cap 1로 채워져, 문항 = group입니다.
- **해석과 implication.**
  - Cat0 E0-1의 GSM 계열 discovery → heldout 비교는 이 2개 원문제만큼 오염되어 있습니다. 비중이 작아 결론이 바뀔 가능성은 낮지만 기록해 둡니다.
  - Phase B에서 gsmsym 일반화를 주장하려면 **group(=family) bootstrap**을 써야 하고, 유효 n은 8입니다. gsmsym 단독 결론은 "unresolved" 이상으로 올리기 어렵습니다.

### O5. Smoke sanity는 C1 결과와 일치합니다 (sanity이지 근거가 아닙니다)
Ouro mid anchor(a=2) 기준 수치입니다.
- **F1 k=1 상대오차.** const 0.22–0.25 < geom 0.24–0.29 < linear 0.41–0.48 < second 1.36–1.45. 이 순서는 C1-B와 같습니다.
- **F4 1% gain.** 직전 update 방향은 0.28–0.37로, 무작위 방향(0.77–0.89 / 1.33–1.43)보다 작습니다. Krylov σ_hi/σ_lo 비는 약 50–100배(Ouro), 약 18배(Huginn)입니다.
- **F7 readout.** 10% 섭동 기준으로 margin-gradient 방향은 top-1을 뒤집습니다(KL 1.1–3.4). 같은 크기의 무작위·update·span 방향은 KL 1e-6–4e-4입니다. readout 이방성(anisotropy)이 4–6 자릿수로 매우 큽니다.
- **새로 보인 힌트(검증 필요).** Ouro-2.6B의 무작위 방향 gain(>1)과 readout 민감도(rand KL 1e-6)는 Ouro-1.4B(gain < 1, KL 3e-5)와 반대 방향입니다. 즉 **크기가 큰 모델이 backbone에서는 더 증폭하고 readout에서는 더 둔감**하다는 힌트입니다. smoke n이 작으므로 Phase A의 첫 검증 대상으로 제안합니다.
- **Dory는 성격이 다릅니다(검증 필요).**
  - 한 루프 변위가 ‖h‖의 0.3–0.6%(anchor 2–3)에 불과합니다. 그래서 const 예측 오차는 0.56%이고, 1% 섭동의 전 공간 gain은 0.06(무작위·update·span 방향 모두)입니다.
  - 그런데도 Krylov σ_hi는 1.4–41입니다. 즉 Dory는 대부분의 방향에서 강하게 수축하지만, 소수의 확대 방향이 존재합니다.
  - 단, Dory의 ‖h‖는 massive 좌표 1239/1939가 지배합니다. 따라서 ‖h‖ 대비 상대 크기는 non-massive 부분을 과소평가할 수 있습니다(아래 반례 참조). `rand_offmassive` gain 0.058은 일반 무작위 방향과 같았습니다.

### O6. 비용과 저장공간 (측정값 기반 추정)
| 모델 | sec/position (smoke) | peak HBM | mechanism tier (200×8) GPU-h | rows | vectors(전부 저장 시) |
|---|---|---|---|---|---|
| ouro14t | 1.8 | 22.6 GB | 0.8 | 0.48 GB | 6.3 GB |
| ouro26t | 5.2 | 43.3 GB | 2.3 | 0.52 GB | 7.0 GB |
| huginn | 4.5 | 37.2 GB | 2.0 | 2.05 GB | 34.6 GB |
| dory | 2.9 | 33.9 GB | 1.3 | 0.52 GB | 8.5 GB |
- smoke의 위치는 길이가 맞춰져 있지 않고 magnitude panel도 축소된 상태입니다. 따라서 위 추정치는 **하한 쪽으로 치우쳐** 있습니다.
- 그래도 Phase A 전체(4모델)는 8 GPU에서 1–2시간 수준이므로 비용은 제약이 아닙니다.
- vector 저장은 계획대로 층화(stratified) subset에만 하기를 권합니다. Huginn은 depth 32 때문에 vector 크기가 약 5배입니다.

## 3. 해석의 한계
- smoke의 표본 크기(8문항×2위치)로는 모델 간 차이나 방향 간 차이에 대해 어떤 통계적 주장도 할 수 없습니다. O5의 수치는 순서·부호 sanity로만 써야 합니다.
- bf16 parity는 3문항×2위치에서만 측정했습니다. 위치·길이에 따른 bf16 왜곡의 분포는 Phase A의 bf16 confirmation 부분집합에서 다시 측정해야 합니다.
- O1의 증폭 패턴은 프롬프트 3종(합성 반복문, MMLU 연결, 긴 chat)에서만 확인했습니다.

## 4. 연구자 검토가 필요한 결정
1. **Phase A 진입 승인.** 조건은 fp32 primary, bf16은 mag ≥ 0.1(Dory ≥ 0.3) confirmation, KL floor 1e-6입니다.
2. **bf16 native floor를 Phase A 지표에 포함할지.** O1의 위치별 bf16 vs fp32 편차를 F7/F8 행에 같이 기록할지 결정이 필요합니다. 비용은 위치당 forward 1회입니다.
3. **gsmsym 처리.** 유효 n = 8 group을 받아들일지, 아니면 GSM 계열을 gsmp+gsmsym 하나의 group-bootstrap 단위로 합쳐 보고할지 결정이 필요합니다.
4. **Dory 상대 크기의 기준.** 섭동 크기를 ‖h‖ 대비로 둘지, massive 좌표를 제외한 norm 대비로 둘지 결정이 필요합니다. 현재는 ‖h‖ 대비이고, masked 지표는 함께 기록하도록 제안합니다.
5. **Phase A 첫 우선순위.** 제안: F4/F7 mechanism tier를 먼저 돌려 O5 힌트(Ouro-2.6B는 backbone에서 증폭하고 readout에서 둔감, Dory는 전반적으로 수축하지만 소수의 확대 방향이 있음)를 검증하고, 그다음 F1, 마지막으로 F8 join 순서로 진행합니다.

## 5. Phase A 실행 조건 (이 F0 결과에서 도출)
- 모든 F1/F4/F7 측정은 fp32로 하고, FD/Krylov도 fp32로만 합니다.
- bf16은 동일 shape의 confirmation subset에서 mag ≥ 0.1(Dory는 ≥ 0.3)에만 씁니다.
- KL < 1e-6과 상대오차 < 1e-5는 floor로 표시합니다. 음수 KL은 보고하되 clamp하지 않습니다.
- 항등식은 `identity_scaled`로 판정합니다.
- gsmsym은 group bootstrap으로 다루고, LODO는 mmlupro와 math500만 대상입니다.
- Dory는 모든 크기와 gain을 전 공간과 massive 좌표(1239/1939) 제외 공간에서 **둘 다** 보고합니다. 마스크는 fit 프로파일에서만 선택하며, 실제 오차와 readout 입력은 마스킹하지 않습니다.
- 오프라인 oracle 특성(진짜 상태, Krylov 방향, margin gradient)은 **진단에만** 쓰고 deployed decision rule에는 넣지 않습니다.

## 6. 실패와 수정 내역
- **c1f_freeze의 assertion 실패.** "group in test and policy"가 났습니다. 원인은 데이터셋 간 group을 데이터셋별로 배정한 것입니다. 전역 `taken` map으로 고친 뒤 `--plan_refs`를 다시 돌렸고, 추가로 필요한 레퍼런스는 0이었습니다.
- **probe_uids 첫 줄만 읽던 버그.** 수정했습니다.
- **`--plan_refs`의 덮어쓰기.** 재실행이 `configs/uids/c1fref_*.txt`를 빈 목록으로 덮어썼습니다. 실제 생성 결과(jsonl의 uid)로 복원했습니다.
- **항등식 지표의 fp32 소거.** scale-normalized 지표를 추가했습니다. 기존 smoke 행은 `mag_ratio`에서 정확히 역산합니다.
- **queue 작업 목록 파일.** `*.jsonl`이 `.gitignore`에 걸려 `.jobs`로 이름을 바꿨습니다. 내용은 같습니다.
