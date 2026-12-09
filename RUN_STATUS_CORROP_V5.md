# RUN_STATUS_CORROP_V5

Plan only, 2026-12-09. Base 6343913007669e5b877e0c32a2c0e170485cf20c. No implementation or GPU experiments performed by planning agent. Proposed H200×8, 80 allocation GPU-h and 10h cap, subject to actual allocation.

| Stage | Planned GPU-h | Status |
|---|---:|---|
| V0 validation / fresh split | 4 | pending |
| O1 Ouro first/last cache screen | 12 | pending |
| O2 cheap terminal KV approximation | 12 | pending |
| H1 Huginn actual on-policy diagnosis | 12 | pending |
| H2 stable fit / rollout tournament | 20 | pending |
| V5 independent replay / timing / authorized AR | 16 | pending |
| Reserve | 4 | unspent |

Mandatory actual on-policy and rollout-aware pilots before Huginn fallback. No extra full refresh on primary Ouro path. No policy optimization in this phase. Track all costs, failures, hashes, gates, unrun items and final recommendation; researcher review before policy launch.
