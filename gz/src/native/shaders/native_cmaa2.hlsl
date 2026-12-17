// mgsv - native renderer: CMAA2 (Intel's Conservative Morphological Anti-Aliasing, cmaa2.hlsli) on
// the scene before the MetalFX spatial upscaler (--mgsv_native_metalfx_aa 5-7), which keeps
// jagged edges as they are. HDR scene colour (before exposure) in, a copy of it written in place.
#define CMAA2_SUPPORT_HDR_COLOR_RANGE       1
#define CMAA2_EDGE_DETECTION_LUMA_PATH      1
#define CMAA2_UAV_STORE_TYPED               1
#define CMAA2_UAV_STORE_TYPED_UNORM_FLOAT   0
#define CMAA2_UAV_STORE_CONVERT_TO_SRGB     0
#define CMAA2_STATIC_QUALITY_PRESET         2
#include "cmaa2.hlsli"
