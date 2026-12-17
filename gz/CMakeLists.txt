# mgsv_gz - ReXGlue Recompiled Project
#
# SDK boilerplate lives in generated/rexglue.cmake.

cmake_minimum_required(VERSION 3.25)
project(mgsv_gz LANGUAGES CXX)

if(APPLE)
    # src/present_probe.mm is Objective-C++ (Metal/CAMetalLayer diagnostics).
    enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 23)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

# iOS (private sideload, tools/ios/build_install.sh): the SDK's iOS install has runtime libraries
# only, no codegen tool. A phone build never regenerates the recompiled code: the codegen step runs
# a guard that fails when generated/ is older than its inputs (run gz/build.sh on the Mac first).
if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    set(MGSV_IOS TRUE)
    find_package(rexglue 0.10.0 REQUIRED CONFIG)
    if(NOT TARGET rex::rexglue)
        set(MGSV_HOST_REXGLUE "${CMAKE_CURRENT_SOURCE_DIR}/../tools/ios/codegen_guard.sh"
            CACHE FILEPATH "Codegen step of the iOS build (a guard: codegen runs in the Mac build)")
        add_executable(rex::rexglue IMPORTED)
        set_target_properties(rex::rexglue PROPERTIES IMPORTED_LOCATION "${MGSV_HOST_REXGLUE}")
    endif()
endif()

include(generated/rexglue.cmake)

# generated/default/mgsv_gz_register.cpp is post-processed by
# tools/split_register.py right after codegen: ReXGlue emits one function with
# ~68 k SetFunction calls, which trips Apple clang's quadratic Localizer pass
# (>12 min per build). Split into 2 k-call chunks it compiles in seconds, so no
# special-casing is needed here.
#
# Re-run it if you regenerate:
#   python3 ../tools/split_register.py generated/default/mgsv_gz_register.cpp


# Sources
set(MGSVGZ_SOURCES
    src/main.cpp
    src/bug_report.cpp
    src/gpu_fence_wait.cpp
    src/frame_limit.cpp
    src/native/stats.cpp
    src/native/capture.cpp
    src/native/d3d_hooks.cpp
    src/native/renderer.cpp
    src/native/shaders.cpp
    src/native/menu.cpp
    src/native/controls.cpp
    src/native/backend.cpp
    src/native/deferred_list.cpp
    src/native/textures.cpp
    src/native/write_watch.cpp
    src/native/draw_guard.cpp
    src/native/shader_compiler.cpp
    src/native/metal_shaders.cpp
    src/native/touch_controls.cpp
    src/native/hud.cpp
)

if(APPLE AND NOT MGSV_IOS)
    list(APPEND MGSVGZ_SOURCES src/present_probe.mm)
endif()
if(MGSV_IOS)
    # Platform glue for the native renderer and the app (thermal state, battery, BC support,
    # touch input; no-op stand-ins for the macOS window probes).
    list(APPEND MGSVGZ_SOURCES src/ios_setup.mm)
endif()

if(WIN32)
    add_executable(mgsv_gz WIN32 ${MGSVGZ_SOURCES})
else()
    add_executable(mgsv_gz ${MGSVGZ_SOURCES})
endif()

rexglue_setup_target(mgsv_gz)
# The guest's mfmsr/mtmsrd interrupt sections are all single lwarx/stwcx. interlocked operations
# (399 sections audited 12-17: one reservation each, no other memory access, every early exit
# clears its reservation on the same address), so they need no process-wide lock: with it, every
# interlocked increment of every game thread queued on one mutex (~25% of the job threads' time).
option(MGSV_GUEST_IRQ_LOCK "Hold the global lock in guest interrupt-off sections" OFF)
if(NOT MGSV_GUEST_IRQ_LOCK)
    target_compile_definitions(mgsv_gz PRIVATE REX_GUEST_IRQ_LOCK=0)
    if(TARGET mgsv_gz_recomp)
        target_compile_definitions(mgsv_gz_recomp PRIVATE REX_GUEST_IRQ_LOCK=0)
    endif()
endif()

# The generated registration function: unoptimized (it runs once at startup).
set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/generated/default/mgsv_gz_register.cpp
                            PROPERTIES COMPILE_OPTIONS "-O0;-fno-global-isel" SKIP_PRECOMPILE_HEADERS ON)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
target_include_directories(mgsv_gz PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)

# ---- Native Metal renderer (src/native) ----
# Native renderer: Plume (Vulkan, SDL3 surface). SDL3 itself comes from librexruntime, which
# exports it, so only the headers are needed here.
find_package(SDL3 REQUIRED CONFIG COMPONENTS Headers)
set(PLUME_SDL3_VULKAN_ENABLED ON CACHE BOOL "" FORCE)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/plume ${CMAKE_BINARY_DIR}/plume EXCLUDE_FROM_ALL)
set_target_properties(plume PROPERTIES POSITION_INDEPENDENT_CODE ON)
option(MGSV_NATIVE_VALIDATION "Enable the Vulkan validation layer on the native renderer's instance" OFF)
if(MGSV_NATIVE_VALIDATION)
    target_compile_definitions(plume PRIVATE VULKAN_VALIDATION_LAYER_ENABLED)
endif()
target_link_libraries(mgsv_gz PRIVATE plume)

# Apple: the native renderer can run on Plume's Metal backend (--mgsv_native_api=metal). Its
# shaders are the SPIR-V ones translated to MSL by SPIRV-Cross when they load (metal_shaders.cpp).
# MGSV_SPIRV_CROSS_DIR: a local SPIRV-Cross checkout; otherwise the tag Plume uses is fetched.
if(APPLE)
    set(MGSV_SPIRV_CROSS_DIR "" CACHE PATH "SPIRV-Cross source tree (empty: fetch it)")
    set(SPIRV_CROSS_STATIC ON CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_SHARED OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_CLI OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_GLSL ON CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_MSL ON CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_HLSL OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_CPP OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_REFLECT OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_UTIL OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_SKIP_INSTALL ON CACHE BOOL "" FORCE)
    if(MGSV_SPIRV_CROSS_DIR)
        add_subdirectory(${MGSV_SPIRV_CROSS_DIR} ${CMAKE_BINARY_DIR}/spirv-cross EXCLUDE_FROM_ALL)
    else()
        include(FetchContent)
        FetchContent_Declare(spirv_cross GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Cross.git
                             GIT_TAG vulkan-sdk-1.4.335.0 GIT_SHALLOW TRUE)
        FetchContent_MakeAvailable(spirv_cross)
    endif()
    foreach(t spirv-cross-core spirv-cross-glsl spirv-cross-msl)
        set_target_properties(${t} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    endforeach()
    target_link_libraries(mgsv_gz PRIVATE spirv-cross-msl spirv-cross-glsl spirv-cross-core)
    # MetalFX (metalfx.mm), Objective-C++ against the SDK's own headers.
    enable_language(OBJCXX)
    target_sources(mgsv_gz PRIVATE src/native/metalfx.mm src/native/display_hdr.mm src/native/raytrace.mm src/native/hud_apple.mm)
    set_source_files_properties(src/native/metalfx.mm src/native/display_hdr.mm src/native/raytrace.mm src/native/hud_apple.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(mgsv_gz PRIVATE "-framework Metal" "-framework MetalFX" "-framework Foundation"
                          "-framework QuartzCore")
    # mgsv_msl / mgsv_msl_ios (macOS builds): the same translation on the command line, for the
    # precompiled metallibs (tools/metal/make_metallibs.sh).
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
        foreach(tool mgsv_msl mgsv_msl_ios)
            add_executable(${tool} EXCLUDE_FROM_ALL ${CMAKE_CURRENT_SOURCE_DIR}/tools/mgsv_msl.cpp src/native/metal_shaders.cpp)
            target_compile_definitions(${tool} PRIVATE MGSV_MSL_TOOL)
            target_include_directories(${tool} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/plume)
            target_link_libraries(${tool} PRIVATE spirv-cross-msl spirv-cross-glsl spirv-cross-core)
        endforeach()
        target_compile_definitions(mgsv_msl_ios PRIVATE MGSV_MSL_IOS)
    endif()
endif()

# The texture decoder uses the SDK's Xenos texture helpers (TextureInfo, tiling), which live in
# the xenos GPU plugin library.
find_library(REXGPU_XENOS rexgpu-xenos PATHS ${rexglue_DIR}/../.. NO_DEFAULT_PATH REQUIRED)
target_link_libraries(mgsv_gz PRIVATE ${REXGPU_XENOS})

# Native renderer's own shaders (present blit), compiled to SPIR-V headers with XenosRecomp's DXC.
set(MGSV_DXC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../XenosRecomp/thirdparty/dxc-bin)
set(MGSV_DXC ${CMAKE_COMMAND} -E env DYLD_LIBRARY_PATH=${MGSV_DXC_DIR}/lib/arm64 ${MGSV_DXC_DIR}/bin/arm64/dxc-macos)
set(MGSV_NATIVE_SHADER_DIR ${CMAKE_BINARY_DIR}/native_shaders)
set(MGSV_BLIT_HLSL ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/native_blit.hlsl)
set(MGSV_RECTLIST_HLSL ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/native_rectlist.hlsl)
set(MGSV_MEMORY_HLSL ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/native_memory.hlsl)
set(MGSV_MENU_HLSL ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/native_menu.hlsl)
set(MGSV_TAA_HLSL ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/native_taa.hlsl)
set(MGSV_GSR2_HLSL ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/native_gsr2.hlsl)
set(MGSV_CMAA2_HLSL ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/native_cmaa2.hlsl)
set(MGSV_DEPTHUP_HLSL ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/native_depthup.hlsl)
# Optional: copy prebuilt headers from MGSV_PREBUILT_NATIVE_SHADERS instead of running dxc.
set(MGSV_PREBUILT_NATIVE_SHADERS "" CACHE PATH "Directory of prebuilt native shader headers (skips dxc)")
if(MGSV_PREBUILT_NATIVE_SHADERS)
    file(GLOB _mgsv_prebuilt ${MGSV_PREBUILT_NATIVE_SHADERS}/*.h)
    file(COPY ${_mgsv_prebuilt} DESTINATION ${MGSV_NATIVE_SHADER_DIR})
else()
add_custom_command(
    OUTPUT ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E make_directory ${MGSV_NATIVE_SHADER_DIR}
    COMMAND ${MGSV_DXC}
            -T vs_6_0 -E VSMain -spirv -fspv-target-env=vulkan1.1 -Vn g_native_blit_vs
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_blit_vs.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSMain -spirv -fspv-target-env=vulkan1.1 -Vn g_native_blit_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_blit_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSDepth -spirv -fspv-target-env=vulkan1.1 -Vn g_native_depth_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_depth_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSResolve -spirv -fspv-target-env=vulkan1.1 -Vn g_native_resolve_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_resolve_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSDepthPack -spirv -fspv-target-env=vulkan1.1 -Vn g_native_depth_pack_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_depth_pack_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSGammaDecode -spirv -fspv-target-env=vulkan1.1 -Vn g_native_gamma_decode_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_gamma_decode_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T gs_6_0 -E main -spirv -fspv-target-env=vulkan1.1 -Vn g_native_rectlist_gs
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_rectlist_gs.h ${MGSV_RECTLIST_HLSL}
    COMMAND ${MGSV_DXC}
            -T cs_6_0 -E CSResolveToMemory -spirv -fspv-target-env=vulkan1.1 -Vn g_native_resolve_memory_cs
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_resolve_memory_cs.h ${MGSV_MEMORY_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSDigits -spirv -fspv-target-env=vulkan1.1 -Vn g_native_digits_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_digits_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSAlpha -spirv -fspv-target-env=vulkan1.1 -Vn g_native_alpha_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_alpha_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSAmbientShrink -spirv -fspv-target-env=vulkan1.1 -Vn g_native_ambient_shrink_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_ambient_shrink_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSAmbientFill -spirv -fspv-target-env=vulkan1.1 -Vn g_native_ambient_fill_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_ambient_fill_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T vs_6_0 -E VSMenu -HV 2021 -spirv -Vn g_native_menu_vs
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_menu_vs.h ${MGSV_MENU_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSMenu -HV 2021 -spirv -Vn g_native_menu_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_menu_ps.h ${MGSV_MENU_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSDiagFlat -spirv -fspv-target-env=vulkan1.1 -Vn g_native_diag_flat_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_diag_flat_ps.h ${MGSV_BLIT_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSMotion -spirv -fspv-target-env=vulkan1.1 -Vn g_native_taa_motion_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_taa_motion_ps.h ${MGSV_TAA_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSGsr2Convert -spirv -fspv-target-env=vulkan1.1 -Vn g_native_gsr2_convert_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_gsr2_convert_ps.h ${MGSV_GSR2_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSGsr2Upscale -spirv -fspv-target-env=vulkan1.1 -Vn g_native_gsr2_upscale_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_gsr2_upscale_ps.h ${MGSV_GSR2_HLSL}
    COMMAND ${MGSV_DXC}
            -T cs_6_0 -E EdgesColor2x2CS -spirv -fspv-target-env=vulkan1.1 -Vn g_native_cmaa2_edges_cs
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_cmaa2_edges_cs.h ${MGSV_CMAA2_HLSL}
    COMMAND ${MGSV_DXC}
            -T cs_6_0 -E ComputeDispatchArgsCS -spirv -fspv-target-env=vulkan1.1 -Vn g_native_cmaa2_args_cs
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_cmaa2_args_cs.h ${MGSV_CMAA2_HLSL}
    COMMAND ${MGSV_DXC}
            -T cs_6_0 -E ProcessCandidatesCS -spirv -fspv-target-env=vulkan1.1 -Vn g_native_cmaa2_process_cs
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_cmaa2_process_cs.h ${MGSV_CMAA2_HLSL}
    COMMAND ${MGSV_DXC}
            -T cs_6_0 -E DeferredColorApply2x2CS -spirv -fspv-target-env=vulkan1.1 -Vn g_native_cmaa2_apply_cs
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_cmaa2_apply_cs.h ${MGSV_CMAA2_HLSL}
    COMMAND ${MGSV_DXC}
            -T ps_6_0 -E PSDepthUp -spirv -fspv-target-env=vulkan1.1 -Vn g_native_depthup_ps
            -Fh ${MGSV_NATIVE_SHADER_DIR}/native_depthup_ps.h ${MGSV_DEPTHUP_HLSL}
    COMMAND ${CMAKE_COMMAND} -E echo "#pragma once" > ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_depthup_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_digits_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_diag_flat_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_alpha_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_ambient_shrink_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_ambient_fill_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_taa_motion_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_gsr2_convert_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_gsr2_upscale_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_cmaa2_edges_cs.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_cmaa2_args_cs.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_cmaa2_process_cs.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_cmaa2_apply_cs.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_resolve_memory_cs.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_rectlist_gs.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_depth_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_resolve_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_depth_pack_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_gamma_decode_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_blit_vs.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_blit_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_menu_vs.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    COMMAND ${CMAKE_COMMAND} -E echo "#include \"native_menu_ps.h\"" >> ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h
    DEPENDS ${MGSV_BLIT_HLSL} ${MGSV_RECTLIST_HLSL} ${MGSV_MEMORY_HLSL} ${MGSV_MENU_HLSL} ${MGSV_TAA_HLSL} ${MGSV_GSR2_HLSL}
            ${MGSV_CMAA2_HLSL} ${CMAKE_CURRENT_SOURCE_DIR}/src/native/shaders/cmaa2.hlsli ${MGSV_DEPTHUP_HLSL}
    VERBATIM)
add_custom_target(mgsv_native_shaders DEPENDS ${MGSV_NATIVE_SHADER_DIR}/native_blit_shaders.h)
add_dependencies(mgsv_gz mgsv_native_shaders)
endif()
target_include_directories(mgsv_gz PRIVATE ${MGSV_NATIVE_SHADER_DIR})

# Background shader compiler tools (shader_compiler.cpp):
# <exe>/tools/XenosRecomp, dxc (a wrapper that sets the library path) and shader_common.h.
if(NOT MGSV_IOS)
    # macOS: tools/XenosRecomp and tools/dxc (dxc-macos) find tools/lib/libdxcompiler.dylib through
    # an @executable_path/lib rpath (re-signed ad hoc after install_name_tool).
    set(MGSV_XR_BIN ${CMAKE_CURRENT_SOURCE_DIR}/../XenosRecomp/build/XenosRecomp/XenosRecomp CACHE FILEPATH
        "XenosRecomp binary for the background shader compiler")
    set(MGSV_TOOLS_DIR $<TARGET_FILE_DIR:mgsv_gz>/tools)
    add_custom_command(TARGET mgsv_gz POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory ${MGSV_TOOLS_DIR}/lib
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${MGSV_DXC_DIR}/lib/arm64/libdxcompiler.dylib ${MGSV_TOOLS_DIR}/lib/libdxcompiler.dylib
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${CMAKE_CURRENT_SOURCE_DIR}/src/native/xenos/shader_common.h ${MGSV_TOOLS_DIR}/shader_common.h
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/macho_tool.py
                ${MGSV_XR_BIN} ${MGSV_TOOLS_DIR}/XenosRecomp
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../tools/macho_tool.py
                ${MGSV_DXC_DIR}/bin/arm64/dxc-macos ${MGSV_TOOLS_DIR}/dxc
        VERBATIM)
endif()


if(MGSV_IOS)
    target_link_libraries(mgsv_gz PRIVATE "-framework UIKit" "-framework Metal" "-framework QuartzCore" objc)
    set_source_files_properties(src/ios_setup.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
elseif(APPLE)
    find_library(APPKIT_FRAMEWORK AppKit REQUIRED)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(QUARTZCORE_FRAMEWORK QuartzCore REQUIRED)
    target_link_libraries(mgsv_gz PRIVATE
        ${APPKIT_FRAMEWORK}
        ${METAL_FRAMEWORK}
        ${QUARTZCORE_FRAMEWORK})
    set_source_files_properties(src/present_probe.mm PROPERTIES
        COMPILE_OPTIONS "-fobjc-arc")
endif()

# Bisect aid: -DMGSV_HOOK_MASK=0x... enables only those D3D hooks (bit order in d3d_hooks.cpp).
set(MGSV_HOOK_MASK "" CACHE STRING "D3D hook bisect mask (empty: all)")
if(MGSV_HOOK_MASK)
    set_source_files_properties(src/native/d3d_hooks.cpp PROPERTIES COMPILE_DEFINITIONS "MGSV_HOOK_MASK=${MGSV_HOOK_MASK}ull")
endif()
