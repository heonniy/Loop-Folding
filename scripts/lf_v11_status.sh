#!/bin/bash
# one line per queue that is not finished, plus the last scheduler errors
cd $LF_RAW/lf_v11/queue; for g in */go */hold; do [ -f $g ] || continue; q=${g%/*}; echo "$q done $(grep -l '"done"' $q/s/*.json 2>/dev/null | wc -l)/$(wc -l < $g) running $(grep -l '"running"' $q/s/*.json 2>/dev/null | wc -l) failed $(grep -l '"failed"' $q/s/*.json 2>/dev/null | wc -l)"; done; tail -n 2 after.log sched.log 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | head -6 | tr "\n" ";"; echo
