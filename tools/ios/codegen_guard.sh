#!/bin/sh
# The codegen step of the iOS build (gz/CMakeLists.txt, MGSV_IOS). The recompiled code is generated
# by the Mac build (gz/build.sh); the phone build only checks it is not older than its inputs.
# Called as: codegen_guard.sh codegen <manifest>, from gz/.
G=$(pwd)/generated/default
S=$G/codegen.build.stamp
[ -f "$S" ] || { echo "codegen_guard: no generated code; run gz/build.sh (the Mac build) first"; exit 1; }
for f in "${2:-mgsv_gz_manifest.toml}" overrides.toml; do
  if [ -f "$f" ] && [ "$f" -nt "$S" ]; then
    echo "codegen_guard: $f is newer than the generated code; run gz/build.sh (the Mac build) first"
    exit 1
  fi
done
exit 0
