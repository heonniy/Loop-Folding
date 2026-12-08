# RUN_STATUS_CORROP_V4

**중간 상태 (2026-12-09 02:30 KST). 실험 진행 중이며 최종 결과가 아니다.**

- Base: 114271f (계획 commit). 코드 commit: b179f39.
- 실제 할당: H200 × 8.
  - 할당 시작: 2026-12-09T00:51:11+09:00 (첫 queue job 시작 시각).
  - 상한: 80 allocation GPU-h AND 10 h → hard stop 2026-12-09T10:51+09:00.
  - 연구자 지정 cutoff: 2026-12-09T12:00:00+09:00 (Asia/Seoul). 10 h 상한이 먼저 걸린다.
  - 긴 job은 09:15 이후 새로 띄우지 않는다.

## 진행 표 (02:30 기준)

| Stage | 계획 GPU-h | 상태 |
|---|---:|---|
| V0 validation / fresh split / refs | 4 | 완료 |
| C1–C2 cache 정책 · protected tail pilot (dev) | 16 | 완료 (Huginn / Ouro / Dory, warm seed 포함) |
| B1–B2 Huginn 관측 방향 · 국소 메커니즘 | 18 | 완료 (dev pilot + v4 fit 재현) |
| B3/A2 operator 적합 · exact-prefix screen | 20 | 완료 (조기 중단: WhdOp 전 schedule 열위 → Jacobi fallback) |
| C3 gate (Ouro 512 tok, Dory 256 tok) / C4 Huginn test | 14 | 진행 중 |
| A1 bounded AR pilot | 6 | Huginn 진행 중 (dev C3 gate 통과). Ouro / Dory는 test gate 판정 후 결정 |
| reserve | 2 | 미사용 |

## 중간 비용 (`analysis/corrop_v4_ledger.py`, 02:29)

| 측정 | 값 |
|---|---:|
| occupied GPU-h | 12.65 |
| job GPU-h (co-located job 중복 계산) | 36.12 |
| queue job 수 | 82 |

## 지금까지의 실패 / 정정

- C4 Huginn test 첫 launch가 rc=1로 실패했다.
  - 원인: fp32 12 rows × T ≈ 1400 Engine 할당이 co-located job 옆에서 OOM.
  - 조치: state와 store를 삭제하고 4 group (≤ 6 rows), ntok 320, max_prompt 640으로 재구성해 재실행했다.
- Ouro26t test 위치를 s0 생성이 끝나기 전에 동결했다 (12 uid ref 누락). 생성 완료 후 재동결했다 (test 140 problems). test job은 재동결 후에만 실행했다.
- c3_ouro26t_s3가 co-located OOM으로 2회 실패했다. 빈 GPU에서 단독 재실행 중이다 (`c3_ouro26t_gate_rerun`).
- A2 screen은 7/32 problems 시점에 결정으로 중단했다 (`findings/corrop_v4_operator.md`).

## 최종 보고에 포함할 항목

미실시 항목과 이유, 최종 비용, gate 판정은 실험 종료 후 이 파일에 기록한다.
