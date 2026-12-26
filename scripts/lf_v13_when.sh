#!/bin/bash
# lf_v13_when.sh <wave> <priority hh:mm> <file or .fin wave>.. : submit a prepared wave once every file exists / every wave finished
w=$1; pr=$2; shift 2; Q=$LF_RAW/lf_v13/queue
[ -e $Q/$w/go ] && mv $Q/$w/go $Q/$w/hold
while :; do n=0; for f in "$@"; do case $f in */*|*.pt) [ -e "$f" ] || n=1;; *) [ -e $Q/$f/go.fin ] && [ ! -e $Q/$f/go ] || n=1;; esac; done; [ $n = 0 ] && break; sleep 3; done
bash scripts/lf_v13_submit.sh $w; touch -d "2026-12-27 $pr" $Q/$w/go
