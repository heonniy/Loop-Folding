#!/bin/bash
# scripts/lf_v11_submit.sh <wave>.. : hand configs/lf_v11/<wave>.jobs to the scheduler (started if absent). Roll waves are generated from configs/lf_v11/waves/<wave>.json first.
for W in "$@"; do S=$LF_RAW/lf_v11/queue/$W; mkdir -p $S/s; grep -l "\"failed\"" $S/s/*.json 2>/dev/null | while read -r f; do mv "$f" "$f.old"; done; [ -f configs/lf_v11/waves/$W.json ] && { $LF_PY_KVP scripts/lf_v11_jobs.py $W || exit 1; }; rm -f $S/driver.log; cp configs/lf_v11/$W.jobs $S/go.tmp && mv $S/go.tmp $S/go; done
pgrep -f "[p]ython scripts/lf_v11_sched.py" > /dev/null || { nohup $LF_PY_KVP scripts/lf_v11_sched.py >> $LF_RAW/lf_v11/queue/sched.log 2>&1 < /dev/null & sleep 1; echo scheduler started; }
