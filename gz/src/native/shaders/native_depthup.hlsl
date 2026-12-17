// mgsv - native renderer: the scene's depth into the post phase's (full-size) depth target after the
// MetalFX / GSR upscale, so what the game draws after it (mission markers, glows) is still hidden
// behind the scene. Nearest texel: the depth is compared, not shown.

struct DepthUpPush {
    uint Depth;    // the scene depth's descriptor
    float2 Scale;  // scene pixels per output pixel
    uint Pad;
};

[[vk::push_constant]] ConstantBuffer<DepthUpPush> g_Up;
Texture2D<float4> g_Textures[] : register(t0, space0);

float PSDepthUp(float4 position : SV_Position) : SV_Depth {
    Texture2D<float4> t = g_Textures[g_Up.Depth];
    uint w, h;
    t.GetDimensions(w, h);
    const int2 p = min(int2(position.xy * g_Up.Scale), int2(w, h) - 1);
    return t.Load(int3(p, 0)).r;
}
