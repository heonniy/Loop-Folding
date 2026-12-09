# RUN_STATUS_POLICY_V1

Plan: `docs/POLICY_V1_PPL_RECOVERY_STRIDE_H200.md` (commit 427cb4b7, base 50a3e9bf).

- Branch: `exp/cat1f-error-profiling-h200`. Main merge, final method lock, full-scale AR는 하지 않았다.
- 결과 요약: `RESULTS_POLICY_V1.md`.

## 1. 할당과 실제 사용량

- **실제 할당:** H200 × 8 (pod 1개)이다. nvidia-smi로 확인했다.
- **사용 window:** 2026-12-10 00:02 (server time)에 시작했다.
- **ledger:** `results/policy_v1/ledger.json` (`analysis/policy_v1_ledger.py`)이다. Queue state의 job 시작/종료 시각과 격리 timing log에서 계산했다.

| 항목 | 값 |
|---|---|
| window | 2026-12-10 00:02–08:21 (8.32 h). 08:21에 이 run의 모든 process를 정지했다. |
| allocation GPU-h (8 × window) | **66.6 GPU-h** |
| queue 점유 GPU-h (GPU별 job 구간 합집합) | 51.6 GPU-h (GPU 7은 01:55부터 timing 전용이라 queue 점유에서 빠진다) |
| job wall-h 합 (GPU당 최대 4 job 공유) | 128.8 h (최종 attempt 기준. orphan/재시작 전 시도 시간은 포함하지 않는다) |
| 격리 timing (GPU 7) | 02:19 첫 시도 (출력 버퍼링을 멈춤으로 오인해 중단), 재실행 02:51–04:42 (static grid), 보충 04:4x–05:24 (finalist policy, `bench2_*`) |

예산 대비 사용은 다음과 같다.

- 계획 상한은 ≤80 allocation GPU-h, ≤10 h였다.
- 실제 allocation GPU-h는 66.6 (≤80)이고, window는 8.3 h (≤10 h)다.
- Job wall-h는 GPU를 최대 4 job이 공유했기 때문에 allocation보다 크다. P1 own-cache가 job wall-h의 절반을 차지했다 (method별 store 재생성과 long-context replay).

**Stage별 job wall-h (GPU 공유 포함)**

| stage | 계획 GPU-h | job wall-h | 상태 |
|---|---:|---:|---|
| P0 metric/data/cache audit | 5 | 0.3 | 완료. v5 replay 수치를 재집계했다 (`results/policy_v1/P0/v5_audit.json`). Native reference 생성 (4 models). |
| P1 true PPL, corrector × KV | 14 | 72.9 (own 65.8 + exact screen 7.1) | 부분 완료. Huginn per-method own-cache는 8 docs/panel이고, Ouro/Dory는 축소/부분 (§3). |
| P2 W/K/S interaction | 14 | (P4a에 포함) | P4a static × method grid로 대체했다. |
| P3 recovery, reachable oracle | 14 | 33.7 | 완료. 범위를 축소했다 (§2). |
| P4 tolerance tournament | 16 | 3.8 | 완료 (dev). |
| P5 cal/test, timing, AR pilot | 13 | 18.0 (cal 5.8, test 8.6, AR 3.6) + GPU 7 timing ~3 h | 완료. |

## 2. 실패와 수정 (숨기지 않음)

1. **UidStore collision.** Huginn own-cache 6 methods가 같은 store tag `own`을 공유했다.
   - UidStore는 uid로만 row와 done marker를 관리한다. 그래서 method끼리 서로 덮어쓰고 재계산이 반복됐다.
   - 조치: 해당 process를 모두 PID로 정지했다. 오염된 store는 `p1_own_mix`로 보존하고 분석에서 제외했다. Method별 tag로 다시 생성했다.
   - Job 조립 단계에 config–store collision 검사를 추가했다.
2. **P3a가 너무 느렸다.** Per-candidate driver continuation이 doc당 17분을 넘었다.
   - 조치: `policy_v1.run_static_batch` (lock-step 배치)를 추가하고 unit test로 동일성을 확인했다.
   - 그래도 느려서 범위를 12 docs × 2 positions (P3a2)로 줄였다. 기존 P3a는 PID로 정지하고 state를 `cancelled/`로 옮겼다.
3. **Timing 오판.** 첫 timing이 멈춘 것처럼 보였는데, 실제로는 `| tail` 출력 버퍼링이었다. 불필요하게 한 번 중단하고 다시 실행했다.
4. **Huginn P5 replay KeyError 'full'.** Replay의 native reference row에는 full bank map이 필요했다.
   - 기술 수정: `--policies full,last --item_policies last`로 바꿨다. Item, policy, threshold는 바꾸지 않았다.
   - Manifest에 `technical_fix`로 기록했다. 실패한 시도는 문서 하나도 처리하기 전에 끝났다.
5. **Queue driver 재시작 시 orphan 처리.** 재시작할 때 orphan으로 남은 job이 rc=−999로 표시되고 attempts를 소진한 경우가 있었다 (2건). Worker가 idempotent하므로 state를 `cancelled/*.retry*.json`으로 옮기고 다시 실행했다.
6. **AR pilot 1차 (Ouro14t, max_new 256).** 모든 arm이 thinking 도중 잘려 정확도를 측정할 수 없었다. 같은 arm으로 max_new 2048을 추가 실행했다 (p5a2).
7. **원격 셸 자기 종료.** pgrep 패턴이 자기 셸에 매치되어 원격 셸 1개가 종료됐다. 다른 영향은 없었다. 이후에는 bracket 패턴과 PID 확인을 사용했다.
8. **동결 시각 표기.** Manifest의 `frozen_at_server_time` 필드 (03:45, 03:56)는 수기 기록이다. 기준은 git commit 시각이다: 452c5db 03:31, cc0c013 03:51. Cal/test job은 모두 이 commit 이후에 시작했다 (Huginn 04:00, Ouro/Dory 03:52 이후).

## 3. 축소 / 미실시 실험

- **WikiText / C4:** 신뢰 가능한 로컬 사본이 없어 받지 않았다. 계획의 fallback을 썼다: nat = HotpotQA 문맥, gsm/m500 풀이 text.
- **P1 exact screen (p1x, 모든 동결 corrector × KV의 exact-prefix screen):** 시간 때문에 큐 끝으로 보냈다. 07:5x–08:21에 일부만 돌았다: Ouro14t 8/8 shard 완료 (`results/policy_v1/P1/ouro14t_exact_screen.json`), Huginn 5/16 완료, Ouro26t / Dory는 미완료로 08:21에 정지했다. 미완료분은 분석하지 않았다. P4a static × 3–4 methods grid와 own-cache P1/P5가 주요 비교를 대신한다.
- **P1 own-cache 범위:**
  - Huginn: jac / bro / rw / w5it1 / w5it2(on) × full/last × w4K2/w8K4/E1. nat·gsm_sol 8 docs, gsm_gen 6 docs (rw 일부 6 docs)까지 진행하고 08:21에 정지했다.
  - Ouro / Dory: method를 jac / ret / rw / bro (Dory jac / rw / ret_lin), 8 docs/panel로 줄였다. 종료 시점까지 완료된 것만 보고한다 (`results/policy_v1/P1/`).
- **P3:** 계획 대비 다음을 축소하거나 하지 않았다.
  - O-reachable은 one-step 분기만 했다. Multi-step reachable oracle은 하지 않았다.
  - Future 4/16/64-token 영향의 probe 단위 측정은 하지 않았다.
  - 상태 vs cache path oracle swap ablation은 하지 않았다.
- **P4:**
  - Randomized mixture hull은 exact-prefix에서 계산했다. 실제 own-cache per-token mixture 실행은 하지 않았다. Test의 hull 비교는 KL 선형 보간 근사다.
  - Within-window corrector switch와 batch-heterogeneous action은 하지 않았다.
- **P5:**
  - Policy timing은 eager 구현만 측정했다. Per-round CUDA graph policy runtime은 구현하지 않았다. 관련 수치는 추정치이고 판정에 쓰지 않았다.
  - Huginn B16 ctx4032은 측정 엔진 OOM으로 생략했다.
- **AR pilot:**
  - Huginn: 16 문제, max_new 256.
  - Ouro14t: 16 문제, max_new 2048.
  - Ouro26t / Dory: 실행하지 않았다. Full-scale AR은 계획대로 하지 않았다.
- **Dory scalar 0.5 corrector:** P3에서 발산이 확인되어 P4b부터 제외했다 (driver end KL 3.3–4.7).

## 4. 동결 provenance

| 항목 | 파일 | 시점 |
|---|---|---|
| 문서 split | `configs/policy_v1_splits/docs.json` (roles sha 21296e24) | commit e10b345 (00:29) |
| Risk / depth fit (Huginn, Ouro14t) | `configs/policy_v1_fitted/*_frozen0150.json` (fit role만, 01:50 시점 부분 데이터) | 01:50 |
| Risk / depth fit (Ouro26t, Dory) | `*_frozen0305.json` | 03:05 |
| P4b 정책 계수 | `*_p4b_<method>_{coef,dep}.json` | 위 frozen 파일에서 생성 |
| Finalist + 선택 규칙 | `configs/policy_v1_finalists_huginn.json`, `..._ouro_dory.json` | commit 452c5db (03:31), cc0c013 (03:51) |
| Cal 선택 | `results/policy_v1/P5/*_cal_selection.json` | commit 0c6ca11 (test 분석 전) |
| Final P3 rerun (전체 fit 데이터) | `configs/policy_v1_fitted/{model}_{riskfits,dep}.json` | 배포 정책에는 쓰지 않았다 (보고용) |

Corrector profile은 CORROP-v3/v4/v5의 기존 profile을 그대로 썼다. 새로 fitting하지 않았다.

## 5. 종료 처리

- 이 run에서 시작한 process (queue driver, worker, timing)만 PID와 bracket 패턴으로 정지했다.
