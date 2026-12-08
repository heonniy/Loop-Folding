# RESULTS — CORROP-v4: architecture-aware correction & cache-consistent depth (H200×8, 2026-12-09)

**출처 문서**

- 계획: `docs/CORROP_V4_ARCHITECTURE_CACHE_H200.md`, `configs/corrop_v4_search.json`.
- 상세 findings:
  - `findings/corrop_v4_architecture.md` (B1/B2, Huginn 구조별 정보)
  - `findings/corrop_v4_operator.md` (A2, 모델별 operator)
  - `findings/corrop_v4_cache.md` (C1–C4/C7, KV 공유 · protected tail · Ouro gate · 1024-token replay)
  - `findings/corrop_v4_integration.md` (실측 BF16 지연, fused refresh proxy, AR pilot)
- 상태 · 비용 · 실패 · 미실시: `RUN_STATUS_CORROP_V4.md`. 그림: `figures/corrop_v4/`.

**평가 조건**

- 모든 품질 수치는 v4 fresh family-level split을 쓴다. test는 후보 동결 후 실행했다.
- teacher-forced approximate own-cache replay다. 각 토큰이 자기 근사 KV를 commit한다.
- 기준은 같은 prefix의 native full-depth 분포다.
- AR pilot은 제한된 규모이며 방법론 확정이 아니다. 전체 AR과 최종 lock은 별도 검토다.

## 핵심 결론 (5)

1. **Huginn에서 실행 시 관측 가능한 새 correction 정보는 adapter의 선형 작용 W_h d 하나다. 그러나 rollout에서는 Jacobi를 이기지 못했다.**
   - late oracle energy는 0.25 → 0.50으로 오른다 (+25 pp).
   - prelude e, block 내부 attention / MLP / norm branch, coda, 이전 round secant, 이전 토큰 history는 rank-matched random 대조와 구별되지 않는다 (+0.00–0.02).
   - 국소 선형 사상 자체는 거의 정확하다 (중심 FD 오차 3.5%). 그러나 그 절반이 softmax / SiLU-gate 미분에 있어, 추가 backbone 실행 (≈ F 1회) 없이는 얻을 수 없다. 즉 oracle 정보다.
   - WhdOp는 벡터 heldout 오차 0.80 (v3 0.94)이지만 A2 rollout에서 모든 schedule에서 Jacobi보다 1.1–245배 나빴다. on-policy 오차가 0.84–0.97로 올라가기 때문이다.
   - → Huginn operator는 Jacobi로 fallback했다 (overhead 0).
2. **Huginn의 approximate-cache drift는 decode KV를 last loop 하나로 공유하면 사라진다. 이 경우 parallel window / protected tail은 같은 순차 depth의 suffix path와 정확히 같다.**
   - test (8403 tokens), last vs full per-loop KV: suf16 KL 0.29배, ΔMM −0.96 pp. 메모리는 1/16.5다. First+Last와 First2+Last는 Last-only와 차이가 없다.
   - 1024-token stream에서도 last vs full은 0.15배 (suf16)다. 단, Huginn의 1024+ native continuation은 반복 루프라 장문 추론의 증거로는 약하다.
   - shared KV에서 `t12b = 20:2^12` ≡ suf14, `t16` ≡ suf18이 token 단위로 같다. 앞 lane은 품질에 기여하지 않는다.
   - 실측 BF16에서 suffix는 모든 B / ctx에서 32/L배 (suf16 1.94×)를 유지한다. grouped 일정은 B16 ctx2048에서 0.98×까지 떨어진다.
   - → Huginn의 품질-지연 frontier는 "last KV 공유 + suffix depth 선택"이다. 이것은 기존 기법 (KV 공유 + depth 축소)의 조합이며, 새 correction 기법이라고 주장하지 않는다.
3. **Ouro: v3 operator의 이득은 own-cache에서도 유지되지만, 계획 후보 (s13_12 + ret, full KV)는 두 checkpoint 모두 C3 cache gate를 통과하지 못했다.**
   - 이득 크기: 같은 일정 Jacobi 대비 14t 0.67, 26t 0.47.
   - 실패 기준: approx / exact-prefix 14t 1.59, 26t 1.60. 14t는 KL (6.12e-3 > .006), 26t는 late / early (2.30 > 2)도 넘는다.
   - drift 원인은 마지막 loop의 depth-3 KV bank 하나다. 나머지 bank 오차는 0이다.
   - `^K` (마지막 loop KV만 확정된 x_{D−1}로 재계산)를 쓰면 approx KL이 exact-prefix KL과 정확히 같아진다.
     - 14t test: KL 3.86e-3, mm 1.82%, best path 대비 0.37.
     - 26t test: KL 2.15e-3, mm 1.39%, best path 대비 0.40.
     - 둘 다 cal과 test에서 gate 5개 기준을 통과한다.
     - AR 50문제: 14t 0.38 vs native 0.34, 26t 0.48 vs 0.48.
   - 지연:
     - 그대로 실행하면 순차 call이 1회 늘어 native보다 느리다 (0.55–0.89×).
     - 다음 token 첫 call과 합친 fused refresh의 비용 proxy는 B1 1.06–1.10×다. 작은 이득이고 실제 engine 구현은 하지 않았다.
4. **Dory는 operator가 필요 없지만, 2-loop path는 장문에서 기준을 넘는다.**
   - 256 tokens: p23 (1.71×)이 KL 1.64e-3, mm 0.80%로 통과한다. Jacobi window (s31, t1)는 p23과 token 단위로 같고 더 느리다.
   - 1024 tokens (정상 텍스트 16문제):
     - p23은 KL 4.70e-3, mm 1.81%로 기준을 넘는다. 512 이후 포화한다.
     - 3-loop path p123|full (1.26×)은 KL 1.26e-3, mm 0.99%로 1024까지 기준 안이다.
     - 장문에서는 last 공유가 p123을 2.65배 나쁘게 한다.
   - → Dory는 생성 길이에 따라 path 깊이를 고르고 full KV를 유지한다.
   - AR 50문제 (모두 1024 cap): native 0.62, p23 0.64, p123 0.68. 정확도 신호는 약하다.
5. **세 모델에 같은 선택 protocol을 적용한 결과, 모든 모델에서 이기는 단일 correction operator는 없다. 실제 품질 개선은 operator보다 "어떤 depth의 KV를 어떤 상태로 commit하느냐"에서 나왔다.**
   - Huginn: 마지막 loop KV 공유가 drift를 없앤다.
   - Ouro: 마지막 bank만 refresh하면 drift가 0이 된다.
   - Dory: path 깊이와 full KV 유지로 장문 drift를 막는다.
   - correction operator가 의미 있게 기여한 곳은 Ouro (v3 operator)뿐이다.

## 모델별 요약

| model | 구성 | test 품질 (KL / mm) | 실측 속도 (B1 ctx2048; B16) | gate | AR pilot (50문제) |
|---|---|---|---|---|---|
| Huginn | **suf16 \| last KV**, Jacobi | 1.55e-3 / 0.51% (p95 1.6e-3) | 1.94×; 1.94× | C3 / C4 통과 | −2 pp (native 12%, chance 근처); identical 0.40 (full KV 0.18) |
| Huginn | suf20 \| last | 1.70e-3 / 0.30% | 1.57×; 1.57× | 통과 | +2 pp, same-pred 0.88 |
| Ouro14t | s13_12 + ret, full KV (계획 후보) | 6.12e-3 / 2.31% | 1.11×; 0.70× | **실패** (KL, ratio) | 실행 안 함 |
| Ouro14t | **s13_12K + ret** | 3.86e-3 / 1.82% (= exact-prefix) | unfused 0.87×, fused proxy 1.06×; 0.62× | 품질 통과 | 0.38 vs 0.34 (p023 0.34) |
| Ouro26t | s13_12 + ret, full KV (계획 후보) | 3.44e-3 / 1.64% | 1.13×; 0.70× | **실패** (ratio, late) | 실행 안 함 |
| Ouro26t | **s13_12K + ret** | 2.15e-3 / 1.39% (= exact-prefix) | unfused 0.88×, fused proxy 1.08×; 0.64× | 품질 통과 | 0.48 vs 0.48 (p023 0.40) |
| Ouro26t | s112K + ret | 2.95e-3 / 1.52% | fused proxy 1.19×; 0.92× | replay 통과 | 0.36 (−12 pp). 2048 재생성 시 flip uid에서 −6 → −2 (truncation 주도). 생성 길이 증가 → 보류 |
| Dory | p23 (2 loops), full KV | 256 tok 1.64e-3 / 0.80%; 1024 tok 4.70e-3 / 1.81% | 1.71×; 1.71× | 256 통과, 1024 초과 | 0.64 vs 0.62 |
| Dory | p123 (3 loops), full KV | 1024 tok 1.26e-3 / 0.99% | 1.26×; 1.26× | 1024 통과 | 0.68 vs 0.62 |

## 계획 보고 항목 1–5에 대한 답

**1. Huginn prelude / adapter / core / coda의 역할과 신호.**

- 관측 가능 / 추가 실행 필요 / offline 전용을 나눴다 (`findings/corrop_v4_architecture.md` §1).
- causal하고 싼 신호는 W_h d (adapter, matvec 1회) 하나다.
  - prelude e는 토큰 내 고정이라 T에서 상쇄된다.
  - block branch, secant, history, coda는 random 수준이다.
- 국소 선형성은 높지만 (FD 3.5%), 싸게 근사할 수 없다.
  - frozen-nonlinearity 근사는 55% 오차를 남긴다.
  - 설명하지 못한 성분은 coda / head에서 억제되지 않는다 (민감도 비 1.18).
- 벡터 이득은 rollout 이득으로 이어지지 않았다 (on-policy 분포 이동).
- 부수 정정: v2의 "cos .93"은 oracle c-pair 적합도다. 관측 가능한 d-pair에서는 cos .242다. v3 문서의 "잔차 기준" 서술은 틀렸다.

**2. 같은 operator protocol의 모델별 결과.**

| model | 결과 |
|---|---|
| Huginn | Jacobi fallback (A2 전 schedule 열위) |
| Ouro | v3 `ret_a_lin_urxp` 유지 (own-cache에서 Jacobi 대비 0.67 / 0.47) |
| Dory | zero operator |

- 근거는 `findings/corrop_v4_operator.md`다.
- 실제 적합 계수로 잰 operator 비용:
  - WhdOp: 같은 일정 Jacobi 대비 +5–6% (Huginn ctx 4000).
  - Ouro ret: B1에서 약 +3%.

**3. KV 정책과 terminal protection.**

- Huginn: Last ≈ First+Last ≈ First2+Last이고, 셋 다 full보다 낫다 (근사 일정에서).
  - native 깊이에서 last 공유 비용은 mm 0.26%다.
  - protected tail L의 품질은 "실제 순차 실행 depth 수"로 정해진다. stale vs refresh (`^R`)는 dev에서 비교했다.
  - prompt는 per-loop exact, decode token만 공유했다. 메모리는 last 0.17 MB / token, full 2.79 MB / token이다.
- Ouro: 공유는 7–46배 해롭다. full KV를 유지한다. stale 마지막 bank가 drift의 전부이고, `^K` refresh로 제거된다.
- Dory: 256 tokens에서는 정책 간 차이가 없다. 1024 tokens에서는 last 공유가 해롭다 (p123 2.65배).
- 장문 drift 확인 범위:
  - Huginn: ≤ 320 (C4) + 1024 (반복 텍스트).
  - Ouro: 512.
  - Dory: 256 + 1024 (정상 텍스트).

**4. Ouro gate와 Huginn / Dory 판정.**

- Ouro 계획 후보는 두 checkpoint 모두 gate에 실패했다. 계획에 따라 추가 탐색을 했다.
  - `^K`는 품질 gate를 통과했고, AR에서도 native와 구별되지 않았다.
  - 다만 지연 이득은 fused 구현을 전제로 B1에서만 작게 (1.06–1.08×) 있다. Ouro에 대한 추가 노력은 fused refresh의 실제 구현 여부로 결정할 일이다.
- Huginn에서 protected-tail 통합 일정은 같은 품질의 suffix path에 모든 B / ctx에서 지배된다.
- Dory sanity는 256 tokens에서 통과했고, 1024 tokens에서는 p123이 필요하다.

**5. 실측 BF16, 독립 확인, AR, 비용.**

- 모든 timing은 품질 평가와 같은 구현이다. parity: Huginn 0.0, Ouro body ≈ 1%, Dory 1.1%.
- test는 동결 후 실행했다. Ouro `^K`는 cal에서 통과를 확인한 뒤 test로 확인했다.
- AR pilot (승인 범위, replay gate 통과 구성만): Huginn 50, Dory 50, Ouro14t 50, Ouro26t 50.
- AR 정확도 차이에 대한 주의:
  - 대부분 1024 cap truncation이 원인이다. Ouro flip의 27/28과 10/10이 cap에 닿은 경우다.
  - Huginn native 정확도는 chance 수준이다.
  - 따라서 방법 비교에는 same-pred / 첫 분기 위치 / identical 비율을 함께 봐야 한다.
- 실제 비용: occupied 52.4 GPU-h (80 cap 이내), co-located job 합 129.0 GPU-h, wall 7.46 h, 219 job (OOM 실패 4, 재실행 복구).
- 비용과 미실시 항목: `RUN_STATUS_CORROP_V4.md`.

## 함의와 다음 결정

- **Huginn:**
  - correction operator를 더 연구하려면 관측 정보가 아니라 on-policy 분포 이동을 다뤄야 한다 (rollout objective 직접 적합 등).
  - 다만 shared KV에서는 병렬 lane이 품질에 기여하지 않으므로, operator가 이겨도 suffix 대비 지연 이득을 얻을 자리가 좁다.
  - 실용 경로는 last KV + suffix depth (suf16–suf20)다. full AR에서 이를 검증하려면 native 정확도가 chance보다 높고 반복 퇴화가 적은 과제가 필요하다.
- **Ouro:**
  - 남은 문제는 operator가 아니라 마지막 KV refresh의 비용이다.
  - 다음 단계 후보: 비연속 bank group context로 fused deferred `^K`를 실제 engine에 구현하고, 같은 replay / AR로 측정한다. 기대 이득은 B1 1.06–1.08× (s13_12K) 수준으로 작다.
  - 더 빠른 s112K (proxy 1.19×)는 AR 손실의 대부분이 truncation이었지만 생성 길이를 늘리므로 보류했다.
- **Dory:** operator 없이 path 깊이만 정하면 된다. 생성 길이 ≥ 512에서는 p123|full을 쓴다.
- **방법론 확정 (lock)과 full AR은 하지 않았다.** 위 결정은 연구자 검토 대상이다.

## 부록: 음성 · 미실시 결과 요약

- **음성 결과**
  - WhdOp (Huginn adapter operator): 전 schedule에서 Jacobi보다 나빴다. 감쇠 / 축소 변형도 동일하다.
  - v3 rw_lin_urxp (Huginn): Jacobi와 동등 이하.
  - trajectory warm start (C1 E1–8): 음성.
  - Huginn G1 / G3 / G4 / G5 관측 방향: random 수준.
  - cheap-JVP (frozen nonlinearity): 55% 오차.
  - Ouro 계획 후보의 cache gate: 실패 (두 checkpoint).
  - s112K AR: −12 pp (보류).
  - Ouro / Dory 장문에서 KV 공유: 해롭다.
- **정정**
  - v2 cos .93의 의미 (oracle c-pair).
  - "W:K:S = path" 등가는 v3 결과이며, v4는 shared-KV own-cache 확장만 주장한다.
  - Dory 256-token 결론의 장문 일반화 실패.
- **미실시와 이유:** `RUN_STATUS_CORROP_V4.md`의 표에 있다.
  - Dory / Ouro 구조 유사물, untied 모델, WhdOp on-policy 재적합.
  - Huginn 2048 / 4096 context 품질 replay.
  - dynamic stride, cache-Jacobian 진단, fused refresh 실제 구현.
  - full AR / lock.
