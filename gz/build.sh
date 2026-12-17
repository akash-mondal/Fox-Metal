#!/bin/zsh
# build.sh: the game build at low priority and 4 jobs (all 10 cores on a 16 GB Mac starved it).
pgrep -x mgsv_gz >/dev/null && { echo "game running: not building"; exit 1; }
exec nice -n 10 ninja -j4 -C "$(dirname "$0")/out/build/mac-arm64" "$@"
