# RUN_STATUS_CORROP_V5

**최종 상태 (2026-12-09 20:45 KST, henn 시계).** 계획 범위 안의 실험을 종료했다. 결과 요약은 `RESULTS_CORROP_V5.md`, 결정은 `findings/corrop_v5_corrector_decision.md`, 인계는 `docs/CORROP_V5_POLICY_HANDOFF.md`에 있다. Policy 실험은 시작하지 않았다. main merge와 최종 method lock은 하지 않았다.

## 할당과 시간

- Base: 5826a31 (계획 commit). 코드 commit: abde806 (구현 · unit test), bd0e55d (AR report · benchmark damped replica · ledger stage 매핑). config commit: 521ee0e (split · job · finalist). 결과 commit: ff62468.
- 실제 할당: H200 × 8 (henn-0 pod). 할당 시작 2026-12-09T13:59:39+09:00 (첫 v5 queue job 시작).
- 상한: 80 allocation GPU-h AND 10 h → hard stop 2026-12-09T23:59+09:00.

## 실제 비용 (`analysis/corrop_v5_ledger.py` → `results/corrop_v5/ledger.json`)

| Stage | 계획 cap GPU-h | occupied GPU-h | job GPU-h |
|---|---:|---:|---:|
| V0 | 4 | 2.11 | 2.93 |
| O1 | 12 | 3.91 | 12.29 |
| O2 | 12 | 4.12 | 13.68 |
| H1 | 12 | 1.18 | 3.22 |
| H2 | 20 | 5.88 | 17.40 |
| V5 (test / AR / Dory) | 16 | 14.87 | 34.25 |
| **합계 (queue job)** | **80** | **32.06** | **83.77** |
| timing benchmark (queue 밖, 격리 GPU 6/7) | — | ≈2.4 | ≈2.4 |

- **allocation GPU-h = 52.26** (8 GPU × 6.53 h; 첫 job 13:59:39 → 마지막 job 종료 20:31:34). 상한 80 GPU-h와 10 h 안이다. reserve 4 GPU-h는 쓰지 않았다.
- queue job 205개 (ledger 기준). `failed` 17개는 모두 OOM 또는 위 race / 설정 오류이고, 재시도나 재구성으로 해당 데이터를 채웠다. 예외는 o2_pilot_ouro26t_s3 (재실행 안 함, 26t O2 10 문제) 와 26t O1 일부 group (drop, 아래).
- Stage별로 보면 V5 job GPU-h (34.3) 가 계획 cap (16) 을 넘었다. Ouro AR (2048 token × 5 arm × 100 문제) 이 길었기 때문이다. H1/O1/O2는 계획보다 적게 들었다.

- allocation GPU-h = 8 × (첫 job 시작 → 마지막 job 종료). 상한 (80)과 비교하는 값이다.
- occupied GPU-h = queue job이 하나라도 있던 GPU 시간의 합이다.
- job GPU-h = co-located job을 각각 센 값이다. 같은 GPU에 2–3개 job을 올렸으므로 occupied보다 크다.
- ledger의 `status=running` / `failed` 항목 일부는 driver를 교체하면서 남은 옛 state 파일이다 (§실패 기록). 실제 완료 여부는 store의 `done/` 개수로 확인했다 (§완료 확인).
- timing benchmark (`bench5`)는 queue 밖에서 GPU 6 (Ouro)과 GPU 7 (Huginn)을 단독으로 썼다. 같은 시간 동안 다른 queue는 GPU 0–5로 제한했다. 이 시간은 allocation GPU-h에 포함된다.

## 단계별 진행

| Stage | 계획 GPU-h | 상태 |
|---|---:|---|
| V0 fresh split / native refs | 4 | 완료. 새 family-group split (gsm8ktr + mmluprox, fit/cal/test/ar/dev 역할 동결, roles sha 91e10282…). 4 모델 refs (`results/corrop_v5/V0/refs_summary.json`) |
| O1 Ouro first/last cache screen | 12 | 완료 (dev). 14t: 6 정책 × 6 schedule, 8 문제. 26t: full/fl 8 문제, f2l/fpl/ptd 2 문제 (OOM으로 분할 · 축소) |
| O2 terminal KV 근사 | 12 | 완료. 해석적 4종 (sel/l0/sec/rid), 학습형 lkv (r16/32/64) → 모두 기각, stale 유지 |
| H1 Huginn on-policy 진단 | 12 | 완료. collect1 (37.6k pair/method), it1 재적합, DAgger it2 수집 (collect2) · 재적합 |
| H2 안정화 · rollout tournament | 20 | 완료. rs1 screen (44 변형), cal tournament (16 method × 12 window × 32×4), finalist 동결 → test 100×4 (64 + 남는 GPU 시간에 36 추가) |
| V5 독립 test / AR / timing | 16 | 완료. Ouro test 24×256, Huginn test 100×4, Dory test, Ouro AR 50 (×2 모델), Huginn AR 20, 격리 BF16 timing |
| Reserve | 4 | 사용 안 함 |

## 완료 확인 (store `done/` 개수)

| 실험 | store (`$LF_RAW/corrop/v5/…`) | done |
|---|---|---|
| O1 Ouro bank map (dev) | v5_splits_dev/ouro14t/o1_pilot, ouro26t/o1_pilot | 8, 8 (26t f2l/fpl/ptd 2) |
| O2 해석적 terminal 보정 (dev) | v5_splits_dev/ouro14t/o2_pilot, ouro26t/o2_pilot | 16, 10 |
| O2 oracle dump (lkv fit) | v5_splits_fit/ouro{14t,26t}/o2_dump | 32, 32 |
| O2 lkv 평가 (dev) | v5_splits_dev/ouro{14t,26t}/o2_lkv | 8, 8 |
| Ouro test replay | v5_splits_test/ouro{14t,26t}/v5_otest | 24, 24 |
| Ouro AR | v5_splits_ar/ouro{14t,26t}/ar_st1 + ar_st2 | 20+30, 20+30 |
| H1 collect1 / collect2 | v5_splits_fit/huginn/h1_collect1, h1_collect2 | 32, 32 |
| H2 rs1 screen | v5_splits_fit/huginn/h2_rs1 | 16 |
| H2d cal tournament | v5_splits_cal/huginn/h2d_cal1 | 32 |
| Huginn test | v5_splits_test/huginn/h2_test + h2_test2 | 64 + 36 |
| Huginn AR | v5_splits_ar/huginn/ar_hug1 | 20 |
| Dory test | v5_splits_test/dory/d1_sched, d1_replay | 64, 32 |

## 실패 기록

- **k8s apiserver 장애 (~14:16–14:20).** `kubectl exec`가 502를 반환했다. job은 계속 돌았고, 재시도 loop로 대기했다.
- **Ouro26t O1 OOM.** 6 정책 × row를 batch replay하면 K/V buffer 하나가 63 GB였다. 정책 group으로 분할했지만, `full`이 없는 group은 `KeyError: 'full'`로 실패했다 (replay가 모든 job에 `full` 정책을 요구한다). full+{f2l,fpl}, full+{ptd,last} 두 group (8 문제)으로 다시 띄웠다.
- **`--free_mb` 의미 오해.** c1f_queue의 `--free_mb`는 GPU의 "사용 중 메모리 상한"이다. 처음에 여유 메모리로 해석해 과밀 배치에 따른 OOM 폭주와 launch 정체가 생겼다. 이어서 여러 driver가 3초 안에 같은 GPU에 동시 launch하는 race가 났다.
  - 조치: driver만 kill하고 (자식 job 유지) 같은 state dir로 재시작했다.
  - 최종적으로 단일 driver `main1`로 통합했다 (settle 45 s, 상한 100000 MB, per_gpu 3, retries 4). 이후 driver는 settle 30–60 s.
  - 이 과정에서 OOM 실패가 반복됐다: h2_rs1_s10, h2d_cal1 일부 shard, h1_collect2 일부 shard, ar_st1_ouro26t, d1_dory. 모두 재시도로 완료했다.
- **h2d ValueError.** `bro_good_jac_m4`는 유효하지 않은 method 이름이었다. `bro_msec_0_m4`로 교체 후 재시작했다 (cal tournament는 교체 후 결과만 사용).
- **Replay report 이중 suffix 버그.** `+tc` suffix가 두 번 붙었다. report에서 strip하도록 고쳤다 (raw store는 영향 없음).
- **Ledger stage 오분류.** main1 job이 "other"로 분류됐다. job 이름 prefix로 stage를 매핑하도록 고쳤다 (commit bd0e55d).
- **o2_pilot_ouro26t_s3** 2회 실패 (OOM). 재실행하지 않았다. 26t O2는 10 문제로 보고한다.
- **it2 재적합 결과 출력 누락.** 첫 실행은 정상 종료했지만 stdout이 비어 있었다. 산출물 (`fit_whd_it2.json`, profile)은 정상이었다. 확인용으로 같은 명령을 한 번 더 실행해 덮어썼다 (최종 profile sha256 97ee9472…).

## 결정에 따른 중단 (stopped by decision)

- `o1_pilot_ouro26t_s1` (all-policy, 2회): 분할 group과 중복이고 OOM 위험이 있어 중단했다.
- `o2_pilot_ouro26t_s1`: 14t에서 해석적 terminal 보정이 무효로 나와 중단했다 (26t는 s0만 사용, 10 문제).
- O1 shard 조기 종료: watcher가 shard당 2 문제 후 종료했다 (14t s1/s3, 26t g0 s0/s1/s3). 8 문제로 결론이 충분했다.
- 26t O1 G1 s1–3 / G2 drop: 14t에서 비-full 정책이 모두 열위였기 때문이다. g0 full/fl과 G1 s0 f2l은 유지했다.
- Huginn H2 test는 계획 최소 100×4까지만 했다 (먼저 64 문제, 마지막 AR shard를 기다리는 동안 남는 GPU로 36 문제 추가; 같은 frozen finalist). 200×8 목표는 미실행이다.
- Ouro AR은 50 문제 (20 → 50)까지만 했다. 100 문제 단계는 미실행이다.
- Huginn timing의 ctx 4096은 native RoPE table 상한 (ctx + 64 decode slot > 4096) 때문에 실패했다. ctx 4032로 다시 쟀다 (`bench_huginn_ctx4032.json`). B16 ctx4032는 full per-loop KV engine에서 OOM이었다 (기록됨).
- Huginn AR은 20 문제, w8K4 3 arm만 했다 (pilot).

## 미실행 / 범위 밖

- Huginn full-cache subset, JVP/FD 진단, low-rank sketch (rank 16–128), secant online 보정은 실행하지 않았다. on-policy 재적합 + spectral cap / damping / gate / 제한 전파 / rollout screen (H2a–c)까지만 했다.
- Broyden의 batched BF16 benchmark replica가 없다 (`BMethod`는 AFormV3 계열만 지원). Broyden 비용은 operator call 수로만 보고한다.
- 물리 압축 KV 할당은 구현되지 않았다. 공유는 full tensor 위 copy다.
- `^R`, FP64 KL spot audit, context 4096 Huginn replay는 하지 않았다.
- Policy 실험은 지시대로 시작하지 않았다.
