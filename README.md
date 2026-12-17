# Fox-Metal

A native Metal port of the Xbox 360 version of *Metal Gear Solid V: Ground Zeroes* for Apple silicon Macs and iPhones. It is built on static recompilation with [ReXGlue](https://github.com/rexglue/rexglue-sdk).

**No game content is included.** You need your own legally obtained copy of the game. This repository holds only build files, source changes, patches and tools. The recompiled game code, its shaders and the game data are made on your machine from your own disc and are never committed.

## What it does

- **Native Metal renderer.** The game's Direct3D frames are captured and replayed on Metal, and the game's Xbox shaders are translated on your Mac while you play.
- **Upscaling and anti-aliasing:** GSR 2 and MetalFX upscaling, TAA and CMAA2.
- **Frame cap:** 60 fps on the Mac and 30 fps on the iPhone by default. You can switch between 30, 60 and unlimited in the settings menu.
- **Widescreen** on the phone.
- **iPhone touch controls:** an Xbox 360 style on-screen pad that hides when a controller is connected. With a controller connected, tap the screen three times quickly to open the settings menu.
- **Settings menu** with all of the above, saved to `mgsv_settings.ini`.

## Build it

There is no prebuilt download; build from source on an Apple silicon Mac.

**You need**
- **Your own Ground Zeroes for Xbox 360** (USA/Europe disc), extracted to a folder named `extracted/` at the repo root (with `default.xex` and the rest of the disc).
- An Apple silicon Mac on **macOS 15** or newer, Xcode, CMake 3.25+, Ninja and Python 3.
- For the phone: an iPhone on iOS 17+, an Apple ID to sign with, and Developer Mode.

**1. Get the sources.** Clone this repo, then the three upstream trees at the commits this port was built with, each with its patch applied. They go inside the repo folder, which git ignores:

| Tree | Commit | Patch in this repo |
|---|---|---|
| [ReXGlue SDK](https://github.com/rexglue/rexglue-sdk) | `f5337cd` (v0.10.0) | `rexglue-sdk-mgsv.patch` |
| FFmpeg (the SDK's submodule) | as the SDK pins it | `ffmpeg-mgsv.patch` |
| [XenosRecomp](https://github.com/hedge-dev/XenosRecomp) | `990d03b` | `xenosrecomp-mgsv.patch` |
| [plume](https://github.com/renderbag/plume) | `230c502` | `plume-mgsv.patch` |

```sh
git clone https://github.com/akash-mondal/Fox-Metal.git && cd Fox-Metal
get() {  # get URL DIR COMMIT PATCH
  git clone "$1" "$2" && git -C "$2" checkout -q "$3" &&
  git -C "$2" submodule update --init --recursive && git -C "$2" apply "$PWD/$4"
}
get https://github.com/rexglue/rexglue-sdk.git   rexglue-sdk      f5337cd rexglue-sdk-mgsv.patch
git -C rexglue-sdk/thirdparty/FFmpeg apply "$PWD/ffmpeg-mgsv.patch"
get https://github.com/hedge-dev/XenosRecomp.git XenosRecomp      990d03b xenosrecomp-mgsv.patch
get https://github.com/renderbag/plume.git       thirdparty/plume 230c502 plume-mgsv.patch
```

**2. Build for the Mac.**

```sh
SDK=$PWD/rexglue-sdk/out/install/mac-rel
# the ReXGlue SDK: runtime, codegen tool, SDL3, FFmpeg
(cd rexglue-sdk && cmake --preset mac-arm64 -B out/build/mac-rel -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
   -DCMAKE_INSTALL_PREFIX=$SDK -DREXGLUE_BUILD_TESTS=OFF &&
 cmake --build out/build/mac-rel --config Release && cmake --install out/build/mac-rel --config Release)
# XenosRecomp: translates the game's shaders while you play
cmake -S XenosRecomp -B XenosRecomp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
cmake --build XenosRecomp/build --target XenosRecomp
# the game: recompiles default.xex from extracted/, then builds the runtime and the Metal renderer
cmake -S gz -B gz/out/build/mac-arm64 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$SDK \
  -Drexglue_DIR=$SDK/lib/cmake/rexglue -DSDL3_DIR=$SDK/lib/cmake/SDL3
gz/build.sh
```

On a 16 GB Mac, keep other heavy apps closed while building; `gz/build.sh` runs at low priority with 4 jobs.

**3. Play on the Mac.**

```sh
./play_mac.sh extracted
```

Open the settings menu with F1, or with RB + View on a controller.

**4. iPhone (optional).** `tools/ios/build_install.sh` builds the SDK and the game for iOS, signs the app with your own development profile and installs it with the game data over USB. It needs `DEVICE` (your iPhone's id, from `xcrun devicectl list devices`), `TEAM_ID` (your Apple development team), and an iOS arm64 `libMoltenVK.dylib` at `thirdparty/moltenvk-ios/` (or set `MOLTENVK`). The installed app contains code recompiled from your disc: keep it on your own devices and never share it.

```sh
DEVICE=<your iPhone id> TEAM_ID=<your team id> tools/ios/build_install.sh
```

## Credits

- [MYusufY/mgsv-gz-switch-research](https://github.com/MYusufY/mgsv-gz-switch-research) (GPL-3.0): the Ground Zeroes recompilation project and the Fox Engine findings this port started from.
- [ReXGlue](https://github.com/rexglue/rexglue-sdk), [XenosRecomp](https://github.com/hedge-dev/XenosRecomp), [plume](https://github.com/renderbag/plume), [SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross), [MoltenVK](https://github.com/KhronosGroup/MoltenVK) and [FFmpeg](https://ffmpeg.org).
- Intel's [CMAA2](https://github.com/GameTechDev/CMAA2) anti-aliasing.

## License and legal

GPL-3.0 (see `LICENSE`), the same as the project this port grew from. This is an unofficial fan project, not affiliated with or endorsed by Konami. *Metal Gear Solid* and *Ground Zeroes* are trademarks of Konami Digital Entertainment. No game code, shaders, data or art are distributed here.
