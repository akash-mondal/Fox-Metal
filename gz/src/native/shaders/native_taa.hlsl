// mgsv - native renderer: inputs of MetalFX's temporal scaler (Backend TemporalAA).
// Uses the backend's texture heap (set 0) with a pipeline layout of its own (larger push constants).

struct TaaPush {
    uint DepthIndex;    // the scene depth target's texture descriptor
    uint StencilIndex;  // the G-buffer's stencil: the scene's first depth resolve (RGBA8, stencil in b), 0: none
    float2 Size;        // the scene's size in pixels
    float4 Reproject[4];  // this frame's clip space to the previous frame's (rows, row vectors as another title's shaders)
    uint StillBits;     // G-buffer stencil bits of what moves with the camera (the player): no motion on screen
    uint Debug;         // 1: the motion target's x is the stencil value / 255 (frame dumps)
    uint ObjectTable;   // moved vehicles and peds (Backend UploadObjects), 0: none
    uint ObjectCount;
};

[[vk::push_constant]] ConstantBuffer<TaaPush> g_Taa;
Texture2D<float4> g_Textures[] : register(t0, space0);

struct MotionOut {
    float2 Motion : SV_Target0;  // pixels from this frame's position to the previous frame's
    float Depth : SV_Depth;      // the scene depth, in the Depth32Float target MetalFX reads
};

// Camera motion of every pixel: its depth reprojected with the previous frame's camera. The player
// (and the car they drive) stays where it is on screen as the camera follows it: no motion there.
// Vehicle and ped pixels (G-buffer stencil class 2, 1 or 5) take the motion of the nearest moved
// object of their class instead: through its own transform from the previous frame (the object
// table: per object 4 rows of this clip space to the previous one, then its world position and
// class; the last column the inverse view-projection).
MotionOut PSMotion(float4 position : SV_Position) {
    int2 p = int2(position.xy);
    float d = g_Taa.DepthIndex ? g_Textures[g_Taa.DepthIndex].Load(int3(p, 0)).r : 1.0;
    float2 uv = (float2(p) + 0.5) / g_Taa.Size;
    float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);  // D3D clip space (y up)
    float4 prev = clip.x * g_Taa.Reproject[0] + clip.y * g_Taa.Reproject[1] + clip.z * g_Taa.Reproject[2] +
                  clip.w * g_Taa.Reproject[3];
    uint stencil = g_Taa.StencilIndex ? uint(g_Textures[g_Taa.StencilIndex].Load(int3(p, 0)).b * 255.0 + 0.5) : 0;
    uint cls = stencil & 0x7F;
    if (g_Taa.ObjectCount && !(stencil & g_Taa.StillBits) && (cls == 1 || cls == 2 || cls == 5)) {
        Texture2D<float4> table = g_Textures[g_Taa.ObjectTable];
        int last = int(g_Taa.ObjectCount);
        int ivp = 64;  // TemporalAA::kMaxObjects
        float4 world = clip.x * table.Load(int3(ivp, 0, 0)) + clip.y * table.Load(int3(ivp, 1, 0)) +
                       clip.z * table.Load(int3(ivp, 2, 0)) + clip.w * table.Load(int3(ivp, 3, 0));
        world.xyz /= world.w;
        int best = -1;
        float best_d2 = cls == 2 ? 36.0 : 4.0;  // within 6 m of a vehicle's origin, 2 m of a ped's
        for (int i = 0; i < last; i++) {
            float4 c = table.Load(int3(i, 4, 0));
            if (uint(c.w + 0.5) != cls) continue;
            float3 v = world.xyz - c.xyz;
            float d2 = dot(v, v);
            if (d2 < best_d2) best_d2 = d2, best = i;
        }
        if (best >= 0)
            prev = clip.x * table.Load(int3(best, 0, 0)) + clip.y * table.Load(int3(best, 1, 0)) +
                   clip.z * table.Load(int3(best, 2, 0)) + clip.w * table.Load(int3(best, 3, 0));
    }
    float2 prev_uv = prev.w > 1e-6 ? float2(prev.x / prev.w * 0.5 + 0.5, 0.5 - prev.y / prev.w * 0.5) : uv;
    MotionOut o;
    o.Motion = (prev_uv - uv) * g_Taa.Size;
    if (stencil & g_Taa.StillBits) o.Motion = float2(0.0, 0.0);
    if (g_Taa.Debug) o.Motion = float2(float(stencil) / 255.0, 0.0);
    o.Depth = d;
    return o;
}
