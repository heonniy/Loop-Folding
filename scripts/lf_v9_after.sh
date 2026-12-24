#!/bin/bash
# lf_v9_after.sh <file> <command...>: run the command once CHAINDONE is written to the file
f=$1; shift; until grep -q CHAINDONE $f; do sleep 5; done; exec "$@"
