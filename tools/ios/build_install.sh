#!/bin/bash
# MGSV Ground Zeroes for iPhone: build, sign and install the native Metal port on the paired phone,
# and copy the game data, SPIR-V and metallibs into the app's Documents.
# PRIVATE SIDELOAD ONLY: the app contains the recompiled game code; never share the .app.
#
#   tools/ios/build_install.sh [steps...]     default: sdk game app install data
#     sdk      rexglue SDK for iOS (rexglue-sdk/out/build/ios-rel -> out/install/ios-rel)
#     game     mgsv_gz for iOS (gz/out/build/ios-arm64); needs the Mac build's generated code
#              (gz/build.sh) and its SPIRV-Cross checkout
#     app      assemble and sign MGSV.app (gz/out/build/ios-arm64/package/MGSV.app)
#     install  install it on the phone (keeps the app's Documents)
#     data     metallibs (gz/out/build/ios-arm64/metallib) + copy to Documents: game/ (extracted/),
#              spirv_metal/ (the Mac build's spirv/), metallib/. Skips game/ if GAME=0. The game
#              copy needs USB and resumes: only files missing on the phone (or of another size).
#     launch   start the app once (no console, no logging)
#
# Env: DEVICE (required: your iPhone's id, `xcrun devicectl list devices`), BUNDLE_ID (com.example.foxmetal),
#      TEAM_ID (required: your Apple development team id),
#      MOLTENVK (an iOS arm64 libMoltenVK.dylib), JOBS (3), MINFREE (25: % free memory to start a
#      heavy step; waits otherwise).
#
# Signing: a development profile for $TEAM_ID.$BUNDLE_ID must be in Xcode's Provisioning Profiles.
# A free Apple ID's profile lasts 7 days; renew it with tools/ios/mint (see renew_profile below).
set -euo pipefail
M="$(cd "$(dirname "$0")/../.." && pwd)"   # the repo
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
DEVICE=${DEVICE:?set DEVICE to your iPhone id (xcrun devicectl list devices)}
BUNDLE_ID=${BUNDLE_ID:-com.example.foxmetal}
TEAM_ID=${TEAM_ID:?set TEAM_ID to your Apple development team id}
J=${JOBS:-3}
MINFREE=${MINFREE:-25}
MOLTENVK=${MOLTENVK:-"$M/thirdparty/moltenvk-ios/libMoltenVK.dylib"}
SDKSRC=$M/rexglue-sdk
ISDK=$SDKSRC/out/install/ios-rel
G=$M/gz
B=$G/out/build/ios-arm64
MACB=$G/out/build/mac-arm64
APP=$B/package/MGSV.app

STEPS=("$@"); [ ${#STEPS[@]} -gt 0 ] || STEPS=(sdk game app install data)
has() { local s; for s in "${STEPS[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

# One heavy job at a time, and only with enough free memory (the 16 GB Mac has panicked before).
wait_for_memory() {
  while :; do
    if pgrep -x mgsv_gz >/dev/null || pgrep -x ninja >/dev/null; then
      echo "waiting: a game or another build is running"; sleep 30; continue
    fi
    local f; f=$(memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print int($2)}')
    if [ -n "$f" ] && [ "$f" -lt "$MINFREE" ]; then echo "waiting: only ${f}% memory free"; sleep 30; continue; fi
    return 0
  done
}

IOS=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos -DCMAKE_OSX_ARCHITECTURES=arm64
     -DCMAKE_OSX_DEPLOYMENT_TARGET=17.0 -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++)
FI="-mcpu=apple-a14"

if has sdk; then
  wait_for_memory
  (cd "$SDKSRC" &&
    nice -n 10 cmake -S . -B out/build/ios-rel -G Ninja "${IOS[@]}" "-DCMAKE_C_FLAGS=$FI" "-DCMAKE_CXX_FLAGS=$FI" \
      -DCMAKE_CXX_STANDARD=23 -DREXGLUE_ENABLE_TRACY=OFF -DREXGLUE_BUILD_TESTS=OFF -DCMAKE_INSTALL_PREFIX="$ISDK" >/dev/null &&
    nice -n 10 cmake --build out/build/ios-rel -j "$J" &&
    cmake --install out/build/ios-rel >/dev/null)
  # The install registers itself as a CMake package: a Mac configure could pick up the iOS SDK.
  grep -l "ios-rel" "$HOME"/.cmake/packages/rexglue/* 2>/dev/null | xargs rm -f
  echo "sdk: $ISDK"
fi

if has game; then
  [ -f "$G/generated/default/codegen.build.stamp" ] || { echo "no generated code: run gz/build.sh first"; exit 1; }
  wait_for_memory
  nice -n 10 cmake -S "$G" -B "$B" -G Ninja "${IOS[@]}" "-DCMAKE_CXX_FLAGS=$FI" "-DCMAKE_OBJCXX_FLAGS=$FI" \
    -DCMAKE_PREFIX_PATH="$ISDK" -DCMAKE_FIND_ROOT_PATH="$ISDK" \
    -DMGSV_SPIRV_CROSS_DIR="$MACB/_deps/spirv_cross-src" >/dev/null
  grep -l "ios-rel" "$HOME"/.cmake/packages/rexglue/* 2>/dev/null | xargs rm -f
  nice -n 10 ninja -j "$J" -C "$B"
fi

find_profile() {
  local p appid
  for p in "$HOME/Library/Developer/Xcode/UserData/Provisioning Profiles/"*.mobileprovision; do
    appid=$(security cms -D -i "$p" 2>/dev/null | plutil -extract Entitlements.application-identifier raw - 2>/dev/null) || continue
    [ "$appid" = "$TEAM_ID.$BUNDLE_ID" ] || continue
    local exp; exp=$(security cms -D -i "$p" 2>/dev/null | plutil -extract ExpirationDate raw - 2>/dev/null)
    [[ "$exp" > "$(date -u +%Y-%m-%dT%H:%M:%SZ)" ]] && { echo "$p"; return 0; }
  done
  return 1
}
renew_profile() {
  # A free Apple ID's profile lasts 7 days: building this tiny app with automatic signing makes Xcode
  # fetch a new one (its link step may fail; the profile still lands). Needs Xcode signed in.
  local W; W=$(mktemp -d)
  (cd "$M/tools/ios/mint" && xcodebuild -project Mint.xcodeproj -target Mint -sdk iphoneos -allowProvisioningUpdates \
    -allowProvisioningDeviceRegistration SYMROOT="$W" \
    PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" DEVELOPMENT_TEAM="$TEAM_ID" build >/dev/null 2>&1) || true
  rm -rf "$W"
}

if has app; then
  EXE=$B/mgsv_gz.app/mgsv_gz
  [ -x "$EXE" ] || { echo "no iOS mgsv_gz at $EXE (run the game step)"; exit 1; }
  [ -f "$MOLTENVK" ] || { echo "MOLTENVK: no iOS libMoltenVK.dylib at $MOLTENVK"; exit 1; }
  rm -rf "$APP"; mkdir -p "$APP"
  cp "$EXE" "$APP/mgsv_gz"
  strip -S "$APP/mgsv_gz"   # debug info only; symbols stay for crash logs
  cp "$ISDK/lib/librexruntime.dylib" "$ISDK/lib/librexgpu-xenos.dylib" "$APP/"
  cp "$MOLTENVK" "$APP/libMoltenVK.dylib"
  chmod u+w "$APP"/*.dylib "$APP/mgsv_gz"
  install_name_tool -id @rpath/libMoltenVK.dylib "$APP/libMoltenVK.dylib" 2>/dev/null
  install_name_tool -add_rpath @executable_path "$APP/mgsv_gz" 2>/dev/null || true
  sed -e "s/@BUNDLE_ID@/$BUNDLE_ID/" -e "s/@BUILD@/$(date +%Y%m%d%H%M)/" "$M/tools/ios/Info.plist" > "$APP/Info.plist"
  # App icon (optional: your own tools/ios/AppIcon-1024.png, not in the repo): an asset catalog compiled by actool (Assets.car +
  # AppIcon60x60@2x / 76x76 PNGs), its CFBundleIcons keys merged into Info.plist.
  ICON=$M/tools/ios/AppIcon-1024.png
  if [ -f "$ICON" ]; then
    IW=$(mktemp -d)
    mkdir -p "$IW/Assets.xcassets/AppIcon.appiconset"
    cp "$ICON" "$IW/Assets.xcassets/AppIcon.appiconset/icon.png"
    echo '{"images":[{"filename":"icon.png","idiom":"universal","platform":"ios","size":"1024x1024"}],"info":{"author":"xcode","version":1}}' \
      > "$IW/Assets.xcassets/AppIcon.appiconset/Contents.json"
    xcrun actool "$IW/Assets.xcassets" --compile "$APP" --platform iphoneos --minimum-deployment-target 17.0 \
      --app-icon AppIcon --target-device iphone --target-device ipad --output-partial-info-plist "$IW/partial.plist" >/dev/null
    /usr/libexec/PlistBuddy -c "Merge $IW/partial.plist" "$APP/Info.plist" >/dev/null
    rm -rf "$IW"
  else
    echo "no $ICON: the app has no icon"
  fi
  plutil -convert binary1 "$APP/Info.plist"
  printf 'APPL????' > "$APP/PkgInfo"
  cp "$M/tools/ios/args.txt" "$APP/args.txt"   # defaults; Documents/args.txt (optional) wins
  PROFILE=$(find_profile) || { renew_profile; PROFILE=$(find_profile) || {
    echo "SIGNING: no valid provisioning profile for $TEAM_ID.$BUNDLE_ID."
    echo "  Open Xcode > Settings > Accounts, sign in with the Apple ID of team $TEAM_ID, then rerun."; exit 3; }; }
  cp "$PROFILE" "$APP/embedded.mobileprovision"
  W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
  security cms -D -i "$PROFILE" > "$W/profile.plist" 2>/dev/null
  plutil -extract Entitlements xml1 -o "$W/ent.plist" "$W/profile.plist"
  /usr/libexec/PlistBuddy -c "Delete :com.apple.developer.kernel.increased-memory-limit" "$W/ent.plist" 2>/dev/null || true
  /usr/libexec/PlistBuddy -c "Delete :com.apple.developer.kernel.extended-virtual-addressing" "$W/ent.plist" 2>/dev/null || true
  IDENTITY=$(security find-identity -v -p codesigning | awk '/Apple Development/ {print $2; exit}')
  [ -n "$IDENTITY" ] || { echo "SIGNING: no Apple Development certificate in the keychain (sign in to Xcode)"; exit 3; }
  for d in "$APP"/*.dylib; do codesign --force --sign "$IDENTITY" --timestamp=none "$d"; done
  codesign --force --sign "$IDENTITY" --entitlements "$W/ent.plist" --timestamp=none --generate-entitlement-der "$APP"
  codesign --verify "$APP"
  echo "app: $APP ($(du -sh "$APP" | cut -f1)), profile expires $(security cms -D -i "$PROFILE" 2>/dev/null | plutil -extract ExpirationDate raw -)"
fi

if has install; then
  xcrun devicectl device install app --device "$DEVICE" "$APP" 2>&1 | grep -E "installed|bundleID|rror" || true
  xcrun devicectl device info apps --device "$DEVICE" --bundle-id "$BUNDLE_ID" 2>/dev/null | grep -q "$BUNDLE_ID" ||
    { echo "install failed (expired profile: rerun after Xcode refreshes it; Wi-Fi error 4016: plug in USB)"; exit 4; }
  echo "installed $BUNDLE_ID on $DEVICE"
fi

copy_to_docs() {  # source, destination under the app container
  xcrun devicectl device copy to --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --source "$1" --destination "$2" >/dev/null
}

copy_retry() {
  local i; for i in 1 2 3; do copy_to_docs "$1" "$2" && return 0; echo "  retry $i: $2"; sleep 5; done; return 1
}
copy_missing() {  # source dir, destination dir: only files missing on the phone or of another size (resumes)
  local W; W=$(mktemp -d)
  xcrun devicectl device info files --device "$DEVICE" --domain-type appDataContainer --domain-identifier "$BUNDLE_ID" \
    --subdirectory "$2" --json-output "$W/files.json" >/dev/null 2>&1 || echo '{"result":{"files":[]}}' > "$W/files.json"
  python3 -I - "$1" "$W/files.json" > "$W/missing.txt" <<'PY'
import json, os, sys
root, listing = sys.argv[1], sys.argv[2]
files = json.load(open(listing)).get("result", {}).get("files", [])
phone = {f["relativePath"]: f["metadata"]["size"] for f in files if not f["resources"]["isDirectory"]}
for d, _, names in os.walk(root):
    for n in sorted(names):
        p = os.path.join(d, n); r = os.path.relpath(p, root)
        if phone.get(r) != os.path.getsize(p): print(r)
PY
  echo "  $(wc -l < "$W/missing.txt" | tr -d ' ') files to copy"
  local r
  while IFS= read -r r; do copy_retry "$1/$r" "$2/$r" || { rm -rf "$W"; return 1; }; done < "$W/missing.txt"
  rm -rf "$W"
}
wired() { xcrun devicectl device info details --device "$DEVICE" 2>/dev/null | grep -q "Transport Type: wired"; }

if has data; then
  MLIB=$B/metallib
  wait_for_memory
  "$M/tools/metal/make_metallibs.sh" ios "$MACB/spirv" "$MLIB" "$J"
  copy_retry "$MACB/spirv" Documents/spirv_metal && echo "spirv_metal copied" || exit 5
  copy_retry "$MLIB" Documents/metallib && echo "metallib copied" || exit 5
  if [ "${GAME:-1}" = 1 ]; then
    echo "copying the game data ($(du -sh "$M/extracted" | cut -f1)) to Documents/game ..."
    # Item by item with retries: a Wi-Fi connection drop (CoreDevice 7000/4016) loses one item, not all.
    wired || { echo "the phone is not on USB: plug it in (Wi-Fi drops large copies), or FORCE_WIFI=1"; [ "${FORCE_WIFI:-0}" = 1 ] || exit 5; }
    copy_missing "$M/extracted" Documents/game || {
      echo "game data copy failed; plug the phone in with USB and rerun: tools/ios/build_install.sh data"; exit 5; }
    echo "game data copied"
  fi
fi

if has launch; then
  xcrun devicectl device process launch --device "$DEVICE" --terminate-existing "$BUNDLE_ID" 2>&1 | tail -2
fi
