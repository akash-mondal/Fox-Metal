// mgsv - native renderer: Snapdragon Game Super Resolution 2 (SGSR 2, 2-pass fragment variant), the
// cheap temporal alternative to MetalFX's temporal scaler (Backend RunTemporalAA, presets 10-14).
// Ported from github.com/SnapdragonGameStudios/snapdragon-gsr, sgsr/v2/include/glsl_2_pass_fs:
//   Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
//   SPDX-License-Identifier: BSD-3-Clause
// Changes: camera motion only, from the depth through ClipToPrevClip as in the original (no motion
// pass: the cheapest temporal mode, for phones); another title's reversed depth (near = 1) is flipped; the 3x3 depth gathers are loads (the scene depth has no sampler of its own); HDR
// colour is clamped in a tone-mapped space (the box clamp's 0.075 margin assumes 0-1 colour).
// Uses the backend's layout shape: texture heap in set 0, samplers in set 3.

struct Gsr2Push {  // (HLSL packing: no member across a 16-byte boundary; Backend RunGsr2 matches it)
    float4 ClipToPrevClip[4];  // this frame's D3D clip space (y up, another title's reversed depth) to the previous frame's (rows)
    float2 RenderSize;
    float2 OutputSize;
    float2 Jitter;          // this frame's jitter in render pixels ([-0.5, 0.5])
    float2 ScaleRatio;      // x: output / render width; y: min(20, (area ratio)^3)
    float CameraFovAngleHor;  // tan(fov_y / 2) * aspect
    float MinLerpContribution;
    float Reset;            // 1: no history (a camera cut)
    uint DepthIndex;        // the scene depth (reversed: near = 1)
    uint MdaIndex;          // pass 1's output: motion (GSR units), depth clip
    uint HistoryIndex;      // the previous output
    uint ColorIndex;        // this frame's jittered scene colour
    uint SamplerIndex;      // bilinear, clamp
};

[[vk::push_constant]] ConstantBuffer<Gsr2Push> g_Gsr;
Texture2D<float4> g_Textures[] : register(t0, space0);
SamplerState g_Samplers[] : register(s0, space3);

float Depth(int2 p) {  // standard depth (far = 1) from another title's reversed one, edge-clamped
    p = clamp(p, int2(0, 0), int2(g_Gsr.RenderSize) - 1);
    return 1.0 - g_Textures[g_Gsr.DepthIndex].Load(int3(p, 0)).r;
}

float Min4(float a, float b, float c, float d) { return min(min(a, b), min(c, d)); }

// Pass 1 (convert): motion in GSR's units (uv delta x -2) and the depth-discontinuity clip.
float4 PSGsr2Convert(float4 position : SV_Position) : SV_Target0 {
    int2 p = int2(position.xy);
    // The 4x4 block around the pixel (the original's four gathers): rows a..d, e..h, i..l, m..p.
    float d[4][4];
    [unroll] for (int y = 0; y < 4; y++)
        [unroll] for (int x = 0; x < 4; x++) d[y][x] = Depth(p + int2(x - 1, y - 1));
    float maxC = Min4(d[1][1], d[1][2], d[2][1], d[2][2]);  // the nearest of the centre 2x2
    float depthclip = 0.0;
    if (maxC < 1.0 - 1.0e-05) {
        float tl = Min4(d[0][0], d[0][1], d[1][0], d[1][1]);
        float tr = Min4(d[0][2], d[0][3], d[1][2], d[1][3]);
        float bl = Min4(d[2][0], d[2][1], d[3][0], d[3][1]);
        float br = Min4(d[2][2], d[2][3], d[3][2], d[3][3]);
        float Ksep_Kfov_diagonal = 1.37e-05 * g_Gsr.CameraFovAngleHor * length(g_Gsr.RenderSize);
        float Depthsep = Ksep_Kfov_diagonal * (1.0 - maxC);
        const float EPSILON = 1.19e-07;
        float Wdepth = saturate(Depthsep / (abs(maxC - tl) + EPSILON)) + saturate(Depthsep / (abs(maxC - tr) + EPSILON)) +
                       saturate(Depthsep / (abs(maxC - bl) + EPSILON)) + saturate(Depthsep / (abs(maxC - br) + EPSILON));
        depthclip = saturate(1.0 - Wdepth * 0.25);
    }
    // Camera motion of the nearest depth of the 3x3 around the pixel (dilated: edges of near objects
    // carry their own motion), reprojected with the previous frame's camera. GSR: previous uv =
    // uv - 0.5 * motion.
    float nearest = min(min(Min4(d[0][0], d[0][1], d[0][2], d[1][0]), Min4(d[1][2], d[2][0], d[2][1], d[2][2])), d[1][1]);
    float2 uv = (float2(p) + 0.5) / g_Gsr.RenderSize;
    float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0 - nearest, 1.0);
    float4 prev = clip.x * g_Gsr.ClipToPrevClip[0] + clip.y * g_Gsr.ClipToPrevClip[1] + clip.z * g_Gsr.ClipToPrevClip[2] +
                  clip.w * g_Gsr.ClipToPrevClip[3];
    float2 prev_uv = prev.w > 1e-6 ? float2(prev.x / prev.w * 0.5 + 0.5, 0.5 - prev.y / prev.w * 0.5) : uv;
    return float4(2.0 * (uv - prev_uv), depthclip, 0.0);
}

float FastLanczos(float base) {
    float y = base - 1.0;
    float y2 = y * y;
    return (0.75 * y + y2) * y2;
}

// HDR scene colour into 0-1 for the box clamps and the blend, and back (Reinhard).
float3 Tonemap(float3 c) { return c / (1.0 + max(max(c.r, c.g), c.b)); }
float3 Untonemap(float3 c) {  // (the box clamp's margin and the kernel's negative lobes can leave 0-1)
    c = clamp(c, 0.0, 0.995);
    return c / (1.0 - max(max(c.r, c.g), c.b));
}

float3 Color(int2 p) {
    p = clamp(p, int2(0, 0), int2(g_Gsr.RenderSize) - 1);
    return Tonemap(max(g_Textures[g_Gsr.ColorIndex].Load(int3(p, 0)).rgb, 0.0));
}

// Pass 2 (upscale): Lanczos-weighted 5-tap upsample, history reprojected, clamped and blended.
float4 PSGsr2Upscale(float4 position : SV_Position, float2 texCoord : TEXCOORD0) : SV_Target0 {
    SamplerState s = g_Samplers[g_Gsr.SamplerIndex];
    float2 renderSizeRcp = 1.0 / g_Gsr.RenderSize;
    float Biasmax_viewportXScale = g_Gsr.ScaleRatio.x;
    float scalefactor = g_Gsr.ScaleRatio.y;
    float2 Hruv = texCoord;
    float2 Jitteruv = saturate(Hruv + g_Gsr.Jitter * renderSizeRcp);
    int2 InputPos = int2(Jitteruv * g_Gsr.RenderSize);

    float3 mda = g_Textures[g_Gsr.MdaIndex].SampleLevel(s, Jitteruv, 0).xyz;
    float2 Motion = mda.xy;
    float2 PrevUV = saturate(-0.5 * Motion + Hruv);
    float depthfactor = mda.z;
    float3 HistoryColor = Tonemap(max(g_Textures[g_Gsr.HistoryIndex].SampleLevel(s, PrevUV, 0).rgb, 0.0));

    float4 Upsampledcw = 0.0;
    float biasmax = Biasmax_viewportXScale;
    float biasmin = max(1.0, 0.3 + 0.3 * biasmax);
    float biasfactor = 0.25 * depthfactor;
    float kernelbias = lerp(biasmax, biasmin, biasfactor);
    float motion_viewport_len = length(Motion * g_Gsr.OutputSize);
    float curvebias = lerp(-2.0, -3.0, saturate(motion_viewport_len * 0.02));

    float3 rectboxcenter = 0.0, rectboxvar = 0.0;
    float rectboxweight = 0.0;
    float2 srcpos = float2(InputPos) + 0.5 - g_Gsr.Jitter;
    kernelbias *= 0.5;
    float kernelbias2 = kernelbias * kernelbias;
    float2 srcpos_srcOutputPos = srcpos - Hruv * g_Gsr.RenderSize;
    float3 rectboxmin = 1e9, rectboxmax = -1e9;
    const int2 kTaps[5] = {int2(0, 1), int2(1, 0), int2(-1, 0), int2(0, 0), int2(0, -1)};
    [unroll] for (int i = 0; i < 5; i++) {
        float3 samplecolor = Color(InputPos + kTaps[i]);
        float2 baseoffset = srcpos_srcOutputPos + float2(kTaps[i]);
        float baseoffset_dot = dot(baseoffset, baseoffset);
        float weight = FastLanczos(saturate(baseoffset_dot * kernelbias2));
        Upsampledcw += float4(samplecolor * weight, weight);
        float boxweight = exp(baseoffset_dot * curvebias);
        rectboxmin = min(rectboxmin, samplecolor);
        rectboxmax = max(rectboxmax, samplecolor);
        float3 wsample = samplecolor * boxweight;
        rectboxcenter += wsample;
        rectboxvar += samplecolor * wsample;
        rectboxweight += boxweight;
    }
    rectboxweight = 1.0 / rectboxweight;
    rectboxcenter *= rectboxweight;
    rectboxvar *= rectboxweight;
    rectboxvar = sqrt(abs(rectboxvar - rectboxcenter * rectboxcenter));

    Upsampledcw.xyz = clamp(Upsampledcw.xyz / Upsampledcw.w, rectboxmin - 0.075, rectboxmax + 0.075);
    Upsampledcw.w = Upsampledcw.w * (1.0 / 3.0);

    float baseupdate = 1.0 - depthfactor;
    baseupdate = min(baseupdate, lerp(baseupdate, Upsampledcw.w * 10.0, saturate(10.0 * motion_viewport_len)));
    baseupdate = min(baseupdate, lerp(baseupdate, Upsampledcw.w, saturate(motion_viewport_len * 0.05)));
    float basealpha = baseupdate;

    const float EPSILON = 1.192e-07;
    float boxscale = max(depthfactor, saturate(motion_viewport_len * 0.05));
    float boxsize = lerp(scalefactor, 1.0, boxscale);
    float3 sboxvar = rectboxvar * boxsize;
    rectboxmax = min(rectboxmax, rectboxcenter + sboxvar);
    rectboxmin = max(rectboxmin, rectboxcenter - sboxvar);

    float3 clampedcolor = clamp(HistoryColor, rectboxmin, rectboxmax);
    float startLerpValue = g_Gsr.MinLerpContribution;
    if ((abs(mda.x) + abs(mda.y)) > 0.000001) startLerpValue = 0.0;
    float lerpcontribution = (any(rectboxmin > HistoryColor) || any(HistoryColor > rectboxmax)) ? startLerpValue : 1.0;
    HistoryColor = lerp(clampedcolor, HistoryColor, saturate(lerpcontribution));
    float basemin = min(basealpha, 0.1);
    basealpha = lerp(basemin, basealpha, saturate(lerpcontribution));

    float alphasum = max(EPSILON, basealpha + Upsampledcw.w);
    float alpha = saturate(Upsampledcw.w / alphasum + g_Gsr.Reset);
    Upsampledcw.xyz = lerp(HistoryColor, Upsampledcw.xyz, alpha);
    return float4(Untonemap(Upsampledcw.xyz), 1.0);
}
