#!/bin/bash
# lf_v2_pipeline.sh: run queue waves back to back. usage: lf_v2_pipeline.sh "wave[:per_gpu[:free_mb[:pre-command]]]" ...
# waits for an already running driver of the same wave; 'pre-command' (e.g. fits) runs before the wave starts.
cd "$(dirname "$0")/.."
export LF_RAW=${LF_RAW:-$HOME/lf_raw} LF_PY_KVP=${LF_PY_KVP:-/home/irteam/ddn/envs/kvp/bin/python} LF_PY_LF=${LF_PY_LF:-/home/irteam/ddn/envs/lf/bin/python}
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
Q=$LF_RAW/lf_v2/queue
for x in "$@"; do
  IFS=: read -r w n fm pre <<< "$x"
  while pgrep -f "queue.py --jobs configs/lf_v2/jobs/" > /dev/null; do sleep 5; done
  [ -n "$pre" ] && { echo "$(date +%T) pre $pre"; bash -c "$pre"; }
  echo "$(date +%T) start $w"
  $LF_PY_KVP scripts/c1f_queue.py --jobs configs/lf_v2/jobs/$w.jobs --state $Q/$w --settle 3 --poll 4 --per_gpu ${n:-1} --free_mb ${fm:-1000} --retries 1 >> $Q/$w.driver.log 2>&1
  echo "$(date +%T) end $w"
done
