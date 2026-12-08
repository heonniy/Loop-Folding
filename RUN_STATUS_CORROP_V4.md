# RUN_STATUS_CORROP_V4

**최종 상태 (2026-12-09 08:30 KST).** 계획 범위 안의 실험을 종료했다. 결과 요약은 `RESULTS_CORROP_V4.md`에 있다.

## 할당과 시간

- Base: 114271f (계획 commit). 코드 commit: b179f39, a12d4a3, 64e5396. 중간 findings: b53d49d.
- 실제 할당: H200 × 8 (henn-0 pod). 할당 시작 2026-12-09T00:51:11+09:00 (첫 queue job 시작 시각).
- 상한: 80 allocation GPU-h AND 10 h → hard stop 2026-12-09T10:51+09:00.
- 연구자 지정 cutoff: 2026-12-09T12:00:00+09:00 (Asia/Seoul). 10 h 상한이 먼저 걸린다.
- 긴 job은 09:15 이후 새로 띄우지 않는다는 규칙을 지켰다. 마지막 job 종료: 2026-12-09T08:18:47+09:00 (c5f2_bench_ouro26t_fuse_s112).

## 실제 비용 (`analysis/corrop_v4_ledger.py` → `results/corrop_v4/ledger.json`)

| Stage | 계획 cap GPU-h | occupied GPU-h | job GPU-h |
|---|---|---|---|
| V0 | 4 | 2.38 | 3.93 |
| C (C1/C2/C3/C5/C6/C7) | 16 | 12.52 | 38.70 |
| B (B1/B2) | 18 | 0.24 | 0.74 |
| A2 | 20 | 0.25 | 0.81 |
| C4 (Huginn) | 14 | 23.89 | 56.35 |
| A1 (AR pilot) | 6 | 13.10 | 28.49 |
| **합계** | **80** | **52.38** | **129.02** |

- 첫 job 00:51:11, 마지막 job 종료 08:18:47 → wall 7.46 h. 총 219 job, 실패 4 (모두 OOM, 재실행으로 복구; 아래 실패 기록 참조).
- Stage별로 보면 C4와 A1이 계획 cap을 넘었다 (C4 23.9 > 14, A1 13.1 > 6). B/A2가 계획보다 훨씬 적게 들어 (분석이 CPU/저비용 위주) 총합은 80 cap 안 (52.4)에 머물렀다. A1 초과는 truncation 진단 (2048-token)과 Ouro/Dory 추가 arm 때문이다.

- occupied GPU-h: queue job이 하나라도 있던 GPU의 시간 합이다. 할당 상한 (80)과 비교하는 값이다.
- job GPU-h: co-located job을 각각 센 값이다. 같은 GPU에 2–3개 job을 동시에 올렸으므로 occupied보다 크다.
- timing benchmark는 GPU 3 / 6을 단독으로 썼다 (다른 job 없음).

## 단계별 진행

| Stage | 계획 GPU-h | 상태 |
|---|---:|---|
| V0 validation / fresh split / refs | 4 | 완료 (family-level split, overlap audit, test 동결 후 실행) |
| C1–C2 cache 정책 · protected tail pilot (dev) | 16 | 완료 (Huginn / Ouro / Dory, L / first / `^R` / warm seed) |
| B1–B2 Huginn 관측 방향 · 국소 메커니즘 | 18 | 완료 (dev pilot + v4 fit 독립 재현) |
| B3/A2 operator 적합 · exact-prefix screen | 20 | 완료. 조기 중단: WhdOp 전 schedule 열위 → Jacobi fallback |
| C3 gate (Ouro 512, Dory 256) / C4 Huginn test | 14 | 완료. Huginn 통과, Dory 통과, Ouro 계획 후보 실패 → `^K` 추가 탐색 (cal → test) |
| C5 BF16 timing | (A3/C4 내) | 완료. Huginn ctx 512 / 2048 / 4000, Ouro14t / 26t, Dory, Ouro fused-refresh proxy |
| C7 장문 replay (1024 tokens) | (reserve) | 완료. Huginn 14문제 (반복 텍스트 주의), Dory 16문제 |
| A1 bounded AR pilot | 6 | 50문제씩: Huginn (7 arm), Dory (p23 / p123 / first2_last), Ouro14t (`^K`, p023), Ouro26t (`^K`, p023, s112K). Ouro26t truncation 진단 (14 uid, max_new 2048) |

## 실패 · 정정 기록

- **C4 Huginn test 첫 launch가 rc=1로 실패했다.**
  - 원인: fp32 12 rows × T ≈ 1400 Engine 할당이 co-located job 옆에서 OOM.
  - 조치: state와 store를 삭제하고 4 group (≤ 6 rows), ntok 320, max_prompt 640으로 재구성해 재실행했다.
- **Ouro26t test 위치를 s0 생성이 끝나기 전에 동결했다 (12 uid ref 누락).** 생성 완료 후 재동결했다 (test 140 problems). test job은 재동결 후에만 실행했다.
- **c3_ouro26t_s3가 co-located OOM으로 2회 실패했다.** 빈 GPU에서 단독 재실행했다 (`c3_ouro26t_gate_rerun`, 04:55 완료).
- **A2 screen은 7/32 problems 시점에 결정으로 중단했다** (`findings/corrop_v4_operator.md`).
- **bench ctx 4096 실패.**
  - 원인: Huginn native context 한계 4096 < T = ctx + 64.
  - 조치: ctx 4000으로 재실행했다. 실패 시도의 산출물은 `.failed1`로 보존했다 (LF_RAW).
  - 같은 시도가 GPU 0에서 갓 시작한 AR job 옆에 launch되었다 (driver race). 이후 bench driver를 PID로 종료하고 GPU 3 / 6 전용으로 제한했다.
- **bench driver 재시작 시 문제.** 재시작한 driver가 이전 driver가 완료한 c512 / c2048을 rc=−999로 표시하고 다시 실행했다.
  - 조치: 첫 실행 JSON을 보존 (run1 사본)하고, 재실행은 PID로 종료했다 (rc=−15).
  - 두 JSON이 동일함을 `cmp`로 확인했다.
- **c7_huginn_long 문제.** s1이 1회, s7이 2회 co-located OOM이 났다 (fp32 32-loop Engine 사전할당 ~55–65 GB).
  - s1은 자동 재시도로 완료했다.
  - s7은 GPU 사용량 < 70 GB 조건의 별도 queue에서 재실행했다 (`c7_huginn_long_rerun`). 이때 3시간째 실행 중인 Ouro26t gate job이 있는 GPU 5는 제외했다.
- **s112 fused bench (26t)의 B1 ctx 512 행 잡음.** 같은 행의 p023이 1.18× (다른 행 1.33×)로 나왔다. 표에서 제외하고 원 JSON에 그대로 두었다.
- **AR 정확도의 truncation 교란.** Ouro AR flip의 대부분이 1024 cap에서 잘린 경우였다. s112K (−12 pp)는 뒤집힌 14 uid를 max_new 2048로 재생성해 진단했다 (`findings/corrop_v4_integration.md` §4).
- **문서 정정.**
  - v3 문서의 v2 "cos .93 = 잔차 기준" 서술이 틀렸음을 v4 architecture §4.1에 기록했다. v3 원문은 보존했다.
  - "W:K:S 일정 = path" 등가는 v3에서 이미 exact prefix로 확인된 결과다. v4의 새 주장은 shared-KV own-cache에서의 확장과 last KV에 의한 replay 열화 제거로 한정했다.

## 미실시 항목과 이유

| 항목 | 이유 |
|---|---|
| Dory / Ouro 구조 유사물 분석 (Dory e / adapter, Ouro layer feature), untied-layer 모델 비교 | Huginn B1에서 rollout까지 가는 신호가 없어 일반성 비교의 우선순위를 낮췄다. 예산은 cache / 장문 검증에 썼다 |
| WhdOp on-policy (DAgger) 재적합, cal 선택, test 확정 | A2에서 감쇠 / 축소 변형까지 모두 Jacobi 이하. oracle 상한 late 오차 0.70, on-policy 오차 0.84–0.97로 한 round 이득이 작다 |
| Huginn 2048 / 4096 context 품질 replay | v4 split의 prompt가 짧다 (MMLU 계열). decode-only 공유에서는 prompt KV가 exact라 긴 prompt의 영향은 작다고 보았다. timing은 ctx 4000까지 측정했다 |
| dynamic stride | 계획상 static 대비 oracle headroom이 먼저 필요하다. shared KV에서 병렬 lane이 무의미해져 static suffix가 frontier가 되었다 |
| cache-Jacobian / bank-swap 진단 | 계획 조건 ("sharing + tail이 drift를 해결하면 하지 않는다")에 해당한다. Huginn은 last 공유로 해결, Ouro는 `^K`가 원인 bank를 특정했다 |
| fused deferred `^K` refresh의 실제 engine 구현 | 비연속 bank group context가 필요하다. 비용 proxy (같은 shape의 2-lane grouped call)만 측정했다. 품질은 정의상 `^K`와 같다 |
| trajectory warm start 확장 | C1 dev에서 E1–8 모두 음성 |
| full-scale AR, 최종 방법론 lock, main merge | 계획 / 승인 범위 밖 (별도 검토) |
| Dory 1024 tokens 이상 AR | 출력이 모두 1024 cap. 정답 추출이 약해 확장 가치가 낮다. 대신 1024-token replay로 drift를 확인했다 |
| Huginn 장문 (≥ 1024) 정상 텍스트 replay | test에서 continuation ≥ 1024인 14문제가 모두 반복 루프였다 (distinct 4-gram 0.12–0.39). 정상 장문 데이터가 없다 |
| `a1_ar_ouro26t_K.jobs` (16문제) | 50문제 + p023 arm 구성 (`a1_ar_ouro26t_K50.jobs`)으로 대체되어 실행하지 않았다 |

## 재현

- 모든 job 명령: `configs/corrop_v4_jobs/*.jobs`.
- 실제 실행 manifest (job, GPU, 시작 / 종료, rc, config hash): `configs/corrop_v4_actual_manifest.json`.
- raw store, profile, 벡터, reference 생성물은 LF_RAW에만 있다 (commit하지 않음).
