#!/bin/bash
# scripts/lf_v11_wait.sh <seconds> <queue>.. : returns when every queue driver has finished or the time is over; prints the not-done jobs
T=$1; shift; e=$((SECONDS+T))
for q in "$@"; do until tail -n 1 $LF_RAW/lf_v11/queue/$q/driver.log | grep -q "queue finished" || [ $SECONDS -ge $e ]; do sleep 2; done; tail -n 1 $LF_RAW/lf_v11/queue/$q/driver.log | cut -c1-600 | sed "s/^/$q: /"; done
