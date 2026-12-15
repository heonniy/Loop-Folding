#!/usr/bin/env bash
# csr-v1: rebuild every committed aggregate from the raw stores ($LF_RAW/csr_v1, not committed).
# usage: LF_RAW=... PY=$LF_PY_KVP bash analysis/csr_v1_aggregate.sh [allocation_end_iso]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
# CSR1 fits (test diagnostics refresh). Profiles go to a scratch dir: the frozen profiles used by stage 2 are never
# rewritten; their hashes are in configs/csr_v1/finalists.json and the refit is compared against them.
REFIT=${TMPDIR:-/tmp}/csr_v1_profiles_refit
$PY analysis/csr_v1_fit.py --profiles "$REFIT"
for f in "$REFIT"/*.pt; do echo "refit $(basename "$f") $(sha256sum "$f" | cut -c1-16) frozen $(sha256sum "$LF_RAW/csr_v1/profiles/$(basename "$f")" | cut -c1-16)"; done
$PY analysis/csr_v1_report.py csr2               # CSR2 surface / safe stride / paired / lane / skip validation
$PY analysis/csr_v1_report.py csr3               # CSR3 recovery
$PY analysis/csr_v1_report.py kv --kv_tags kv_jac,kv_v5a,kv_reta,kv_w4k2,kv_s1312,kv_csr
$PY analysis/csr_v1_report.py csr4 --r4_tags r4_main,r4_ret,r4_damp
python3 analysis/csr_v1_ledger.py --start 2026-12-15T13:52 ${1:+--end $1}
python3 analysis/csr_v1_tables.py
# figures need matplotlib (any env): python analysis/csr_v1_figs.py
