// mgsv - hardware ray-traced sun shadows on Metal (see raytrace.h). Built with ARC.
#include "raytrace.h"

#import <Metal/Metal.h>

#include <unistd.h>

#include <rex/cvar.h>
#include <rex/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

REXCVAR_DEFINE_BOOL(mgsv_rt_shadows, false, "MGSV",
                    "Ray-traced sun shadows (Metal, devices with hardware ray tracing): soft shadows that sharpen "
                    "towards the contact, from the world's geometry in place of the shadow cascades. Live");
REXCVAR_DEFINE_BOOL(mgsv_rt_shadow_half, true, "MGSV",
                    "Ray-traced sun shadows at half resolution (faster, softer edges)");
REXCVAR_DEFINE_INT32(mgsv_rt_shadow_rays, 6, "MGSV", "Ray-traced sun shadows: rays per pixel and frame (1-16)");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_sun_radius, 0.5, "MGSV",
                      "Ray-traced sun shadows: the sun disc's angular radius in degrees (the real sun: 0.27); larger "
                      "makes the shadows softer away from the contact");
REXCVAR_DEFINE_BOOL(mgsv_rt_hybrid, false, "MGSV",
                    "Ray-traced sun shadows: keep the game's shadow cascades for what the ray tracing does not hold "
                    "(peds, vehicles, foliage). Live");
REXCVAR_DEFINE_BOOL(mgsv_rt_light_shadows, false, "MGSV",
                    "Ray-traced shadows from local lights (street lights, lamps, neon, headlights): soft, from the "
                    "size of the lamp. Live");
REXCVAR_DEFINE_INT32(mgsv_rt_light_rays, 8, "MGSV", "Ray-traced local light shadows: rays per pixel (1-32)");
REXCVAR_DEFINE_INT32(mgsv_rt_headlight_rays, 6, "MGSV",
                     "Native Metal: rays a pixel toward a vehicle's headlamps (alternating lamps; filtered after)");
REXCVAR_DEFINE_INT32(mgsv_rt_max_lights, 8, "MGSV",
                     "Ray-traced local light shadows: at most this many lights a frame get them (first come)");
REXCVAR_DEFINE_BOOL(mgsv_rt_headlight_shadows, true, "MGSV",
                    "Ray-traced shadows from vehicles' headlights (up to 4 vehicles), also with the other local "
                    "lights' off");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_light_min_strength, 2.0, "MGSV",
                      "Ray-traced local light shadows: the faintest light (colour brightness x intensity) shadowed");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_light_area_budget, 1.0, "MGSV",
                      "Ray-traced local light shadows: the shadowed lights' screen areas together, in screens");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_lamp_size, 0.15, "MGSV",
                      "Ray-traced local light shadows: the lamp's radius in metres (at least; larger lights larger), "
                      "bigger is softer");
REXCVAR_DEFINE_BOOL(mgsv_rt_ao, false, "MGSV", "Ray-traced ambient occlusion in place of the game's SSAO");
REXCVAR_DEFINE_INT32(mgsv_rt_ao_rays, 2, "MGSV", "Ray-traced ambient occlusion: rays per pixel and frame (1-16)");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_ao_radius, 1.5, "MGSV", "Ray-traced ambient occlusion: the rays' reach (metres)");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_ao_strength, 1.0, "MGSV", "Ray-traced ambient occlusion: strength (0-1)");
REXCVAR_DEFINE_BOOL(mgsv_rt_gi, false, "MGSV", "Ray-traced indirect light (one diffuse bounce)");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_gi_strength, 0.6, "MGSV", "Ray-traced indirect light: strength");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_gi_reach, 25.0, "MGSV", "Ray-traced indirect light: the rays' reach (metres)");
REXCVAR_DEFINE_BOOL(mgsv_rt_reflections, false, "MGSV", "Ray-traced reflections (on the G-buffer's specular)");
REXCVAR_DEFINE_DOUBLE(mgsv_rt_reflection_strength, 1.0, "MGSV", "Ray-traced reflections: strength");
REXCVAR_DEFINE_INT32(mgsv_rt_self_skip, 1, "MGSV",
                     "Ray tracing: a ped's or vehicle's own surface near a ray's start is skipped: 0 always, 1 from "
                     "inside (back faces), 2 front faces (at startup)");
REXCVAR_DEFINE_BOOL(mgsv_rt_cutout_solid, false, "MGSV", "Ray tracing (diagnostic): cut-outs without their alpha test");
REXCVAR_DEFINE_INT32(mgsv_rt_debug, 0, "MGSV",
                     "Ray-traced sun shadows (diagnostic): 2 all shadowed, 3 a world-space checker, 4 the cascades "
                     "alone, 5 the ray-traced visibility alone (hybrid), 6 the distance to the sun's occluder, "
                     "8 the ray-traced local lights off");

namespace mgsv::native::raytrace {
namespace {

constexpr uint32_t kSlots = 3;               // frames in flight (instance buffers, scene structures)
constexpr uint32_t kBuildsPerFrame = 160;    // new meshes' structures a frame (the rest wait)
constexpr uint64_t kBuildTrisPerFrame = 600000;
constexpr uint32_t kMaxInstances = 32768;
constexpr uint64_t kKeepFrames = 900;  // an unseen instance out of view stays this long (static world)

const char* kShaderSource = R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Params {
  float4x4 inv_vp;      // clip -> world (row vectors: world = clip * inv_vp)
  float4x4 prev_vp;     // world -> previous clip
  float4 sun;           // xyz towards the sun, w: tan of the disc's angular radius
  float4 eye;           // xyz the camera
  uint2 size;           // the visibility's (half the scene's)
  uint frame;
  uint rays;
  uint history;
  uint debug;
  uint2 full;           // the scene's (depth)
  uint phase;           // which pixel of its 2x2 a visibility texel traces this frame (half resolution)
  uint scale;           // the depth's pixels per visibility texel (1 full resolution, 2 half)
};

float3 WorldAt(depth2d<float> depth, constant Params& p, int2 q) {
  q = clamp(q, int2(0), int2(p.full) - 1);
  float d = depth.read(uint2(q));
  float2 uv = (float2(q) + 0.5) / float2(p.full);
  float4 clip = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
  float4 w = clip * p.inv_vp;
  return w.xyz / w.w;
}

// Interleaved gradient noise (Jimenez): cheap, well spread per pixel; R2 offsets per sample/frame.
float Ign(float2 px) { return fract(52.9829189 * fract(dot(px, float2(0.06711056, 0.00583715)))); }

// A cut-out instance's alpha: its mesh's indices and texture coordinates, the texture, the reference.
struct Material {
  device const uint* idx;
  device const float2* uv;
  device const packed_float3* vtx;
  texture2d<float> tex;
  float ref;
  uint flags;  // 1: cut-out (alpha tested), 2: moving (its own surface: hits right at the start skipped),
               // 4: textured (idx, uv, vtx, tex set: what a ray hits is shaded with them),
               // 8: glass (see-through: shadow rays dimmed and tinted by its alpha and colour)
};

// A moving mesh's (ped's, vehicle's) own surface right at the ray's start (the skinned copy is near,
// not exactly, where the game drew it): skipped when the ray leaves it from inside. A ray from the
// ground beside it enters it from outside: a hit (the contact shadow).
constant uint kSelfSkip = SELF_SKIP_MODE;  // (mgsv_rt_self_skip, set when the shaders are compiled)
bool SelfHit(device const Material& m, float t, bool front) {
  if (!(m.flags & 2) || t >= 0.3) return false;
  return kSelfSkip == 0 ? true : kSelfSkip == 1 ? !front : front;
}

// Any hit along the ray: opaque triangles at once, cut-out ones where their texture's alpha is at
// least the reference.
bool Occluded(ray r, instance_acceleration_structure scene, device const Material* mats, uint mask = 0xFF) {
  intersection_params params;
  params.accept_any_intersection(true);
  params.assume_geometry_type(geometry_type::triangle);
  intersection_query<triangle_data, instancing> q;
  q.reset(r, scene, mask, params);
  constexpr sampler s(address::repeat, filter::linear, mip_filter::linear);
  while (q.next()) {
    device const Material& m = mats[q.get_candidate_instance_id()];
    // (a ped's or vehicle's rays start on its skinned surface, which is near but not exactly where
    // the game drew it)
    if (SelfHit(m, q.get_candidate_triangle_distance(), q.is_candidate_triangle_front_facing())) continue;
    if (m.flags & 8) continue;  // (glass: these rays pass it; Transmit dims the shadow rays)
    bool solid = true;
    if (m.flags & 1) {
      const uint prim = q.get_candidate_primitive_id();
      const float2 b = q.get_candidate_triangle_barycentric_coord();
      const float2 uv = m.uv[m.idx[prim * 3]] * (1.0 - b.x - b.y) + m.uv[m.idx[prim * 3 + 1]] * b.x +
                        m.uv[m.idx[prim * 3 + 2]] * b.y;
      solid = m.tex.sample(s, uv, level(1.0)).a >= m.ref;
    }
    if (solid) {
      q.commit_triangle_intersection();
      q.abort();
    }
  }
  return q.get_committed_intersection_type() != intersection_type::none;
}

// Any solid hit (cut-outs and glass left out): the hardware's opaque traversal, no shader calls
// per candidate (ambient occlusion: a leaf card's holes do not matter there).
bool OccludedSolid(ray r, instance_acceleration_structure scene) {
  intersector<triangle_data, instancing> isect;
  isect.accept_any_intersection(true);
  isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);
  return isect.intersect(r, scene, 0x02).type != intersection_type::none;
}

// The light a shadow ray carries: 0 at an opaque hit, else the product of the glass it passes
// (its texture's alpha dims it, its colour tints it: tint, luminance kept at 1).
float Transmit(ray r, instance_acceleration_structure scene, device const Material* mats, thread float3& tint,
               thread float& blocker) {
  intersection_params params;
  params.accept_any_intersection(true);
  params.assume_geometry_type(geometry_type::triangle);
  intersection_query<triangle_data, instancing> q;
  q.reset(r, scene, 0x01, params);  // (casters only)
  constexpr sampler s(address::repeat, filter::linear, mip_filter::linear);
  float trans = 1.0;
  tint = float3(1.0);
  while (q.next()) {
    device const Material& m = mats[q.get_candidate_instance_id()];
    if (SelfHit(m, q.get_candidate_triangle_distance(), q.is_candidate_triangle_front_facing())) continue;
    const uint prim = q.get_candidate_primitive_id();
    const float2 b = q.get_candidate_triangle_barycentric_coord();
    float4 texel = float4(1.0);
    if (m.flags & 5) {  // (textured or a cut-out)
      const float2 uv = m.uv[m.idx[prim * 3]] * (1.0 - b.x - b.y) + m.uv[m.idx[prim * 3 + 1]] * b.x +
                        m.uv[m.idx[prim * 3 + 2]] * b.y;
      texel = m.tex.sample(s, uv, level(1.0));
    }
    if (m.flags & 8) {
      const float a = saturate(texel.a);
      trans *= 1.0 - a * 0.6;  // (glass lets most light through: a light, tinted shadow)
      float3 col = texel.rgb * texel.rgb;
      col = clamp(col / max(dot(col, float3(0.2126, 0.7152, 0.0722)), 0.05), 0.0, 3.0);
      tint *= mix(float3(1.0), col, a);
      if (trans < 0.03) { q.commit_triangle_intersection(); q.abort(); }
      continue;
    }
    if ((m.flags & 1) && texel.a < m.ref) continue;
    blocker = q.get_candidate_triangle_distance();
    q.commit_triangle_intersection();
    q.abort();
  }
  if (q.get_committed_intersection_type() != intersection_type::none) return 0.0;
  float l = dot(tint, float3(0.2126, 0.7152, 0.0722));
  tint = l > 1e-4 ? tint / l : float3(1.0);
  return trans;
}

float Transmit(ray r, instance_acceleration_structure scene, device const Material* mats, thread float3& tint) {
  float blocker;
  return Transmit(r, scene, mats, tint, blocker);
}

// The nearest hit along the ray with what is needed to shade it; false: none.
struct Hit {
  float t;
  uint inst, prim;
  float2 bary;
  float4x3 o2w;
};
bool NearestHit(ray r, instance_acceleration_structure scene, device const Material* mats, thread Hit& hit) {
  intersection_params params;
  params.assume_geometry_type(geometry_type::triangle);
  intersection_query<triangle_data, instancing> q;
  q.reset(r, scene, 0xFF, params);
  constexpr sampler s(address::repeat, filter::linear, mip_filter::linear);
  while (q.next()) {
    device const Material& m = mats[q.get_candidate_instance_id()];
    if (SelfHit(m, q.get_candidate_triangle_distance(), q.is_candidate_triangle_front_facing())) continue;
    if (m.flags & 8) continue;  // (glass: these rays pass it; Transmit dims the shadow rays)
    bool solid = true;
    if (m.flags & 1) {
      const uint prim = q.get_candidate_primitive_id();
      const float2 b = q.get_candidate_triangle_barycentric_coord();
      const float2 uv = m.uv[m.idx[prim * 3]] * (1.0 - b.x - b.y) + m.uv[m.idx[prim * 3 + 1]] * b.x +
                        m.uv[m.idx[prim * 3 + 2]] * b.y;
      solid = m.tex.sample(s, uv, level(1.0)).a >= m.ref;
    }
    if (solid) q.commit_triangle_intersection();
  }
  if (q.get_committed_intersection_type() == intersection_type::none) return false;
  hit.t = q.get_committed_distance();
  hit.inst = q.get_committed_instance_id();
  hit.prim = q.get_committed_primitive_id();
  hit.bary = q.get_committed_triangle_barycentric_coord();
  hit.o2w = q.get_committed_object_to_world_transform();
  return true;
}

// The nearest hit along the ray (cut-outs alpha tested, a moving mesh's own surface skipped at the
// start): its distance, or -1.
float Nearest(ray r, instance_acceleration_structure scene, device const Material* mats) {
  intersection_params params;
  params.assume_geometry_type(geometry_type::triangle);
  intersection_query<triangle_data, instancing> q;
  q.reset(r, scene, 0xFF, params);
  constexpr sampler s(address::repeat, filter::linear, mip_filter::linear);
  while (q.next()) {
    device const Material& m = mats[q.get_candidate_instance_id()];
    if (SelfHit(m, q.get_candidate_triangle_distance(), q.is_candidate_triangle_front_facing())) continue;
    if (m.flags & 8) continue;  // (glass: these rays pass it; Transmit dims the shadow rays)
    bool solid = true;
    if (m.flags & 1) {
      const uint prim = q.get_candidate_primitive_id();
      const float2 b = q.get_candidate_triangle_barycentric_coord();
      const float2 uv = m.uv[m.idx[prim * 3]] * (1.0 - b.x - b.y) + m.uv[m.idx[prim * 3 + 1]] * b.x +
                        m.uv[m.idx[prim * 3 + 2]] * b.y;
      solid = m.tex.sample(s, uv, level(1.0)).a >= m.ref;
    }
    if (solid) q.commit_triangle_intersection();
  }
  return q.get_committed_intersection_type() != intersection_type::none ? q.get_committed_distance() : -1.0;
}

kernel void SunVisibility(depth2d<float> depth [[texture(0)]],
                          texture2d<float, access::write> tint_out [[texture(1)]],
                          texture2d<float, access::write> out [[texture(2)]],
                          instance_acceleration_structure scene [[buffer(0)]],
                          constant Params& p [[buffer(1)]],
                          device const Material* mats [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.size.x || gid.y >= p.size.y) return;
  // (half resolution: one of the 2x2 pixels, a different one each frame)
  int2 q = min(int2(gid) * int(p.scale) + int2(p.phase & 1, p.phase >> 1), int2(p.full) - 1);
  float d = depth.read(uint2(q));
  if (d <= 0.0) {  // the sky (reversed depth: 0 is far)
    out.write(float4(1.0, 1e6, 0.0, 1.0), gid);
    tint_out.write(float4(1.0), gid);
    return;
  }
  float3 P = WorldAt(depth, p, q);
  float dist = length(P - p.eye.xyz);
  // The surface's normal from its neighbours, each axis from the side nearer in depth (edges).
  float3 px1 = WorldAt(depth, p, q + int2(1, 0)), px0 = WorldAt(depth, p, q - int2(1, 0));
  float3 py1 = WorldAt(depth, p, q + int2(0, 1)), py0 = WorldAt(depth, p, q - int2(0, 1));
  float3 dx = length(px1 - P) < length(P - px0) ? px1 - P : P - px0;
  float3 dy = length(py1 - P) < length(P - py0) ? py1 - P : P - py0;
  float3 N = normalize(cross(dy, dx));
  float footprint = max(length(dx), 1e-4) * float(p.scale);  // world size of a visibility texel here
  float3 V = normalize(p.eye.xyz - P);
  if (dot(N, V) < 0.0) N = -N;
  float3 L = normalize(p.sun.xyz);
  float vis = 0.0;
  if (dot(N, L) > 0.0) {
    float3 t = normalize(abs(L.z) < 0.99 ? cross(L, float3(0, 0, 1)) : cross(L, float3(1, 0, 0)));
    float3 b = cross(L, t);
    // Off the surface by its own scale (depth precision grows with distance).
    float3 origin = P + N * (0.015 + 0.0015 * dist) + L * (0.01 + 0.0005 * dist);
    float noise = Ign(float2(gid) + float(p.frame % 64) * 5.588238);
    float3 tsum = 0.0;
    for (uint i = 0; i < p.rays; i++) {
      // A point on the sun's disc (R2 sequence rotated per pixel): the area light that makes
      // penumbras grow with the distance to the occluder.
      float2 u = fract(float2(0.7548777, 0.5698403) * float(i + (p.frame % 64) * p.rays) + noise);
      float r = sqrt(u.x) * p.sun.w, a = 6.2831853 * u.y;
      float3 dir = normalize(L + t * (r * cos(a)) + b * (r * sin(a)));
      float3 tint;
      float tr = Transmit(ray(origin, dir, 0.0, 4000.0), scene, mats, tint);
      vis += tr;
      tsum += tint * tr;
    }
    vis /= float(p.rays);
    // (the colour glass gave the sunlight here: applied to the lit scene with the indirect pass)
    tint_out.write(float4(vis > 1e-3 ? tsum / (vis * float(p.rays)) : float3(1.0), 1.0), gid);
  } else {
    tint_out.write(float4(1.0), gid);
  }
  if (p.debug == 6) {  // the distance to what the ray straight to the sun hits (/ 40 m), unaccumulated
    float3 origin = P + N * (0.015 + 0.0015 * dist) + L * (0.01 + 0.0005 * dist);
    intersector<triangle_data, instancing> isect;
    isect.force_opacity(forced_opacity::opaque);
    intersection_result<triangle_data, instancing> res = isect.intersect(ray(origin, L, 0.0, 4000.0), scene, 0xFF);
    float v = res.type != intersection_type::none ? res.distance / 40.0 : 1.0;
    out.write(float4(v, dist, 1.0, footprint), gid);
    return;
  }
  if (p.debug == 2) vis = 0.0;
  if (p.debug == 3) vis = (int(floor(P.x)) + int(floor(P.y))) & 1 ? 0.2 : 1.0;
  // (w < 0: facing away from the sun, dark without a shadow: not a shadow around for the hybrid)
  out.write(float4(vis, dist, 1.0, dot(N, L) > 0.0 ? footprint : -footprint), gid);
}

// Accumulated over frames where this point was seen at the same distance (reprojected), the
// history held to the range of this frame's neighbours on the same surface (moving shadows leave
// no trail).
kernel void SunTemporal(depth2d<float> depth [[texture(0)]],
                        texture2d<float, access::read> raw [[texture(1)]],
                        texture2d<float, access::read> history [[texture(2)]],
                        texture2d<float, access::write> out [[texture(3)]],
                        constant Params& p [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.size.x || gid.y >= p.size.y) return;
  float4 c = raw.read(gid);
  if (c.y > 1e5 || p.debug == 6) { out.write(c, gid); return; }
  float lo = c.x, hi = c.x;
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
      float4 n = raw.read(uint2(clamp(int2(gid) + int2(x, y), int2(0), int2(p.size) - 1)));
      if (abs(n.y - c.y) < 0.05 * c.y + 0.1) lo = min(lo, n.x), hi = max(hi, n.x);
    }
  float result = c.x, count = 1.0;
  if (p.history != 0) {
    int2 q = min(int2(gid) * int(p.scale) + int2(p.phase & 1, p.phase >> 1), int2(p.full) - 1);
    float3 P = WorldAt(depth, p, q);
    float4 pc = float4(P, 1.0) * p.prev_vp;
    if (pc.w > 1e-4) {
      float2 puv = float2(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
      int2 pq = int2(puv * float2(p.size));
      if (all(pq >= int2(0)) && all(pq < int2(p.size))) {
        float4 h = history.read(uint2(pq));
        if (abs(h.y - c.y) < 0.03 * c.y + 0.05) {
          count = min(h.z + 1.0, 16.0);
          result = mix(clamp(h.x, lo - 0.1, hi + 0.1), c.x, 1.0 / count);
        }
      }
    }
  }
  out.write(float4(result, c.y, count, c.w), gid);
}

// Edge-aware spatial filter: neighbours at a similar distance (and not across a normal break),
// weighted less where the history is long already.
kernel void SunFilter(texture2d<float, access::read> in [[texture(0)]],
                      texture2d<float, access::write> out [[texture(1)]],
                      constant Params& p [[buffer(1)]],
                      uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.size.x || gid.y >= p.size.y) return;
  float4 c = in.read(gid);
  if (c.y > 1e5) { out.write(float4(1.0, 1.0, 6e4, 1.0), gid); return; }
  // The darkest accumulated visibility around on the same surface (about half a metre): where the
  // world's own shadow is, the cascades' (blurrier) one gives way to it.
  float around = c.w > 0.0 ? c.x : 1.0;
  float reach = clamp(0.5 / abs(c.w), 2.0, 16.0);
  for (int k = 0; k < 16; k++) {
    float a = float(k) * 0.3926991 + (k & 1 ? 0.0 : 0.19);
    float rr = reach * (k & 1 ? 1.0 : 0.5);
    int2 q = clamp(int2(gid) + int2(round(float2(cos(a), sin(a)) * rr)), int2(0), int2(p.size) - 1);
    float4 s = in.read(uint2(q));
    if (s.w > 0.0 && abs(s.y - c.y) < 0.1 * c.y + 0.3) around = min(around, s.x);
  }
  float radius = c.z >= 16.0 ? 1.0 : c.z >= 6.0 ? 2.0 : 3.0;
  float sum = 0.0, wsum = 0.0;
  for (int y = -3; y <= 3; y++)
    for (int x = -3; x <= 3; x++) {
      if (abs(float(x)) > radius || abs(float(y)) > radius) continue;
      int2 q = clamp(int2(gid) + int2(x, y), int2(0), int2(p.size) - 1);
      float4 s = in.read(uint2(q));
      float wd = exp(-abs(s.y - c.y) / (0.02 * c.y + 0.05));
      float ws = exp(-float(x * x + y * y) / (2.0 * radius * radius));
      float w = wd * ws;
      sum += s.x * w;
      wsum += w;
    }
  out.write(float4(sum / max(wsum, 1e-5), around, c.y, 1.0), gid);
}

// Local lights (point and spot): soft visibility towards a sphere around the light, the size of
// the lamp, over the light's screen rectangle.
struct LightParams {
  float4x4 inv_vp;
  float4 light;   // xyz the light, w its range
  float4 eye;     // xyz the camera, w the lamp's radius
  uint2 size, origin, extent;
  uint rays;
  float stop;     // the rays stop this far short of the lamp (its fitting; an uplight's ground)
  float4 lamp_a;  // a vehicle's pair of headlamps (w: 1 when set): the rays go to each in turn
  float4 lamp_b;
  float4 spot;    // xyz a spot's direction, w the cosine past which it lights nothing (< -1: none)
};

float3 LightWorldAt(depth2d<float> depth, constant LightParams& p, int2 q) {
  q = clamp(q, int2(0), int2(p.size) - 1);
  float2 uv = (float2(q) + 0.5) / float2(p.size);
  float4 w = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth.read(uint2(q)), 1.0) * p.inv_vp;
  return w.xyz / w.w;
}

kernel void LightVisibility(depth2d<float> depth [[texture(0)]],
                            texture2d<float, access::write> out [[texture(1)]],
                            instance_acceleration_structure scene [[buffer(0)]],
                            constant LightParams& p [[buffer(1)]],
                            device const Material* mats [[buffer(2)]],
                            uint2 tid [[thread_position_in_grid]]) {
  // (half resolution: the lights' shadows are soft, LightAlphaPS filters them up)
  if (any(tid * 2 >= p.extent)) return;
  uint2 gid = min(tid * 2 + p.origin, p.size - 1), wq = p.origin / 2 + tid;
  float d = depth.read(gid);
  if (d <= 0.0) { out.write(float4(1.0, 1e6, 0.0, 0.0), wq); return; }
  int2 q = int2(gid);
  float3 P = LightWorldAt(depth, p, q);
  float dist = length(P - p.eye.xyz);
  float3 to = p.light.xyz - P;
  float len = length(to);
  if (len > p.light.w || len < 1e-3) { out.write(float4(1.0, dist, 0.0, 0.0), wq); return; }
  float3 px1 = LightWorldAt(depth, p, q + int2(1, 0)), px0 = LightWorldAt(depth, p, q - int2(1, 0));
  float3 py1 = LightWorldAt(depth, p, q + int2(0, 1)), py0 = LightWorldAt(depth, p, q - int2(0, 1));
  float3 dx = length(px1 - P) < length(P - px0) ? px1 - P : P - px0;
  float3 dy = length(py1 - P) < length(P - py0) ? py1 - P : P - py0;
  float3 N = normalize(cross(dy, dx));
  if (dot(N, p.eye.xyz - P) < 0.0) N = -N;
  float3 L = to / len;
  if (dot(N, L) <= 0.0) { out.write(float4(1.0, dist, 0.0, 0.0), wq); return; }  // (unlit by it anyway)
  if (p.spot.w > -1.5 && dot(-L, p.spot.xyz) < p.spot.w) { out.write(float4(1.0, dist, 0.0, 0.0), wq); return; }  // (outside its cone)
  float3 origin = P + N * (0.01 + 0.0015 * dist) + L * 0.01;
  // (stable per pixel: no frame-to-frame shimmer)
  float noise = fract(52.9829189 * fract(dot(float2(gid), float2(0.06711056, 0.00583715))));
  float lamp = p.eye.w;
  float open = 0.0, blocked = 0.0, nblocked = 0.0;
  for (uint i = 0; i < p.rays; i++) {
    float3 u = fract(float3(0.8191725, 0.6710436, 0.5497005) * float(i + 1) + noise);
    float z = u.x * 2.0 - 1.0, a = 6.2831853 * u.y, r = sqrt(max(1.0 - z * z, 0.0));
    const float3 centre = p.lamp_a.w > 0.0 ? ((i & 1) ? p.lamp_b.xyz : p.lamp_a.xyz) : p.light.xyz;
    float3 target = centre + float3(r * cos(a), r * sin(a), z) * lamp * sqrt(u.z);
    float3 v = target - origin;
    float l = length(v);
    // (stops short of the lamp: its own fitting, or the ground an uplight is set in, holds it)
    float tmax = l - p.stop;
    if (tmax <= 0.0) {  // (the surface is right at the lamp: lit)
      open += 1.0;
      continue;
    }
    float3 tint;
    float blocker = -1.0;
    const float tr = Transmit(ray(origin, v / l, 0.0, tmax), scene, mats, tint, blocker);
    open += tr;
    if (blocker > 0.0) blocked += blocker, nblocked += 1.0;
  }
  float v = open / float(p.rays);
  // The penumbra's width here, in the depth's pixels: the lamp's size seen past the blocker
  // (receiver-blocker distance over blocker-lamp distance), over a pixel's size on this surface.
  float penumbra = 0.0;
  if (nblocked > 0.0) {
    const float t = blocked / nblocked;
    const float world = 2.0 * lamp * t / max(len - t, 0.05);
    penumbra = clamp(world / max(length(dx), 1e-4), 0.0, 64.0);
  }
  out.write(float4(isfinite(v) ? v : 1.0, isfinite(dist) ? dist : 1e6, isfinite(penumbra) ? penumbra : 0.0,
                   nblocked > 0.0 ? 1.0 : 0.0), wq);
}

// The light's shadow per 16x16 visibility texels (the most shadow in each): LightAlphaPS skips its
// filter wherever no shadow is near.
kernel void LightTiles(texture2d<float> vis [[texture(0)]], texture2d<float, access::write> tiles [[texture(1)]],
                       constant uint4& rect [[buffer(0)]], uint2 tid [[thread_position_in_grid]]) {
  const uint2 lo = rect.xy / 2 + tid * 16;
  if (any(tid >= uint2(tiles.get_width(), tiles.get_height()))) return;
  float shadow = 0.0;
  const uint2 hi = min(lo + 16, min((rect.xy + rect.zw + 1) / 2, uint2(vis.get_width(), vis.get_height())));
  for (uint y = lo.y; y < hi.y; y++)
    for (uint x = lo.x; x < hi.x; x++) {
      const float4 s = vis.read(uint2(x, y));
      shadow = max(shadow, isfinite(s.x) ? 1.0 - s.x : 1.0);
    }
  tiles.write(float4(shadow), tid);
}

// Ambient occlusion (in place of the game's SSAO): cosine-weighted rays over the hemisphere, up to a
// radius, at the SSAO target's resolution; accumulated over frames and filtered like the sun's.
struct AoParams {
  float4x4 inv_vp;
  float4x4 prev_vp;
  float4 eye;     // xyz the camera, w the rays' reach
  uint2 size;     // the occlusion's (the SSAO target's)
  uint2 full;     // the scene depth's
  uint frame;
  uint rays;
  uint history;
  float strength;
};

float3 AoWorld(depth2d<float> depth, constant AoParams& p, int2 q) {
  q = clamp(q, int2(0), int2(p.full) - 1);
  float2 uv = (float2(q) + 0.5) / float2(p.full);
  float4 w = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth.read(uint2(q)), 1.0) * p.inv_vp;
  return w.xyz / w.w;
}
int2 AoPixel(constant AoParams& p, uint2 gid) {
  return min(int2((float2(gid) + 0.5) * float2(p.full) / float2(p.size)), int2(p.full) - 1);
}

kernel void AoTrace(depth2d<float> depth [[texture(0)]],
                    texture2d<float, access::write> out [[texture(1)]],
                    instance_acceleration_structure scene [[buffer(0)]],
                    constant AoParams& p [[buffer(1)]],
                    device const Material* mats [[buffer(2)]],
                    uint2 gid [[thread_position_in_grid]]) {
  if (any(gid >= p.size)) return;
  int2 q = AoPixel(p, gid);
  if (depth.read(uint2(q)) <= 0.0) { out.write(float4(1.0, 1e6, 0.0, 0.0), gid); return; }
  float3 P = AoWorld(depth, p, q);
  float dist = length(P - p.eye.xyz);
  float3 px1 = AoWorld(depth, p, q + int2(1, 0)), px0 = AoWorld(depth, p, q - int2(1, 0));
  float3 py1 = AoWorld(depth, p, q + int2(0, 1)), py0 = AoWorld(depth, p, q - int2(0, 1));
  float3 dx = length(px1 - P) < length(P - px0) ? px1 - P : P - px0;
  float3 dy = length(py1 - P) < length(P - py0) ? py1 - P : P - py0;
  float3 N = normalize(cross(dy, dx));
  if (dot(N, p.eye.xyz - P) < 0.0) N = -N;
  float3 t = normalize(abs(N.z) < 0.99 ? cross(N, float3(0, 0, 1)) : cross(N, float3(1, 0, 0)));
  float3 b = cross(N, t);
  float3 origin = P + N * (0.02 + 0.002 * dist);
  float noise = Ign(float2(gid) + float(p.frame % 64) * 5.588238);
  float open = 0.0;
  for (uint i = 0; i < p.rays; i++) {
    float2 u = fract(float2(0.7548777, 0.5698403) * float(i + (p.frame % 64) * p.rays) + noise);
    float r = sqrt(u.x), a = 6.2831853 * u.y;
    float3 dir = t * (r * cos(a)) + b * (r * sin(a)) + N * sqrt(max(1.0 - u.x, 0.0));
    open += OccludedSolid(ray(origin, dir, 0.0, p.eye.w), scene) ? 0.0 : 1.0;
  }
  out.write(float4(open / float(p.rays), dist, 0.0, 0.0), gid);
}

kernel void AoTemporal(depth2d<float> depth [[texture(0)]],
                       texture2d<float, access::read> raw [[texture(1)]],
                       texture2d<float, access::read> history [[texture(2)]],
                       texture2d<float, access::write> out [[texture(3)]],
                       constant AoParams& p [[buffer(1)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if (any(gid >= p.size)) return;
  float4 c = raw.read(gid);
  if (c.y > 1e5) { out.write(c, gid); return; }
  float lo = c.x, hi = c.x;
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
      float4 n = raw.read(uint2(clamp(int2(gid) + int2(x, y), int2(0), int2(p.size) - 1)));
      if (abs(n.y - c.y) < 0.05 * c.y + 0.1) lo = min(lo, n.x), hi = max(hi, n.x);
    }
  float result = c.x, count = 1.0;
  if (p.history != 0) {
    float4 pc = float4(AoWorld(depth, p, AoPixel(p, gid)), 1.0) * p.prev_vp;
    if (pc.w > 1e-4) {
      int2 pq = int2(float2(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5) * float2(p.size));
      if (all(pq >= int2(0)) && all(pq < int2(p.size))) {
        float4 h = history.read(uint2(pq));
        if (abs(h.y - c.y) < 0.03 * c.y + 0.05) {
          count = min(h.z + 1.0, 24.0);
          result = mix(clamp(h.x, lo - 0.15, hi + 0.15), c.x, 1.0 / count);
        }
      }
    }
  }
  out.write(float4(result, c.y, count, 0.0), gid);
}

kernel void AoFilter(texture2d<float, access::read> in [[texture(0)]],
                     texture2d<float, access::write> out [[texture(1)]],
                     constant AoParams& p [[buffer(1)]],
                     uint2 gid [[thread_position_in_grid]]) {
  if (any(gid >= p.size)) return;
  float4 c = in.read(gid);
  if (c.y > 1e5) { out.write(float4(1.0), gid); return; }
  float sum = 0.0, wsum = 0.0;
  for (int y = -2; y <= 2; y++)
    for (int x = -2; x <= 2; x++) {
      float4 s = in.read(uint2(clamp(int2(gid) + int2(x, y), int2(0), int2(p.size) - 1)));
      float w = exp(-abs(s.y - c.y) / (0.02 * c.y + 0.05)) * exp(-float(x * x + y * y) / 4.5);
      sum += s.x * w;
      wsum += w;
    }
  float ao = sum / max(wsum, 1e-5);
  out.write(float4(mix(1.0, ao, p.strength)), gid);
}

// Indirect light (one diffuse bounce) and reflections, after the scene is lit: rays from each
// half-resolution pixel; what a ray hits is lit as the scene shows it there (the hit projected
// into the frame; off screen or hidden: nothing, the game's own ambient and reflections stay).
struct IndirectParams {
  float4x4 inv_vp;
  float4x4 vp;        // world -> this frame's clip (row vectors)
  float4x4 prev_vp;
  float4 eye;         // xyz the camera, w the diffuse rays' reach
  uint2 size;         // half the depth's
  uint2 full;         // the depth's
  uint2 out;          // the lit scene's (its own resolution)
  uint frame;
  uint history;
  float gi;           // strengths
  float reflections;
  uint debug;         // 10: the bounce light alone, 11: the reflections alone (and their weight in alpha)
  float4 sun;         // xyz towards the sun, w the tangent of its disc's radius
  float4 sun_color;   // the game's sun (c226) and natural ambient above (c37) and below (c38)
  float4 amb_up;
  float4 amb_down;
  uint lights;        // this frame's lights (GpuLight, buffer 4)
  uint tinted;        // the sun's glass tint is this frame's
  uint pad2[2];
};

struct GpuLight {
  float4 pos;    // xyz, w range
  float4 color;  // rgb colour x intensity, w the kind (2 spot)
  float4 dir;    // a spot's direction
  float4 cone;   // x the cosine of its edge
};

// What a ray hit, lit as the game lights the world (its texture's colour, the sun with a shadow
// ray, the ambient by the normal's height), in the game's light units (Calibrate scales them).
float3 ShadeHit(thread const Hit& h, float3 X, float3 dir, instance_acceleration_structure accel,
                device const Material* mats, constant IndirectParams& p, device const GpuLight* lights) {
  device const Material& m = mats[h.inst];
  float3 albedo = float3(0.35);
  float3 N = -dir;
  if (m.flags & 4) {
    uint i0 = m.idx[h.prim * 3], i1 = m.idx[h.prim * 3 + 1], i2 = m.idx[h.prim * 3 + 2];
    float2 uv = m.uv[i0] * (1.0 - h.bary.x - h.bary.y) + m.uv[i1] * h.bary.x + m.uv[i2] * h.bary.y;
    constexpr sampler s(address::repeat, filter::linear, mip_filter::linear);
    float3 a = m.tex.sample(s, uv, level(3.0)).rgb;
    albedo = a * a;  // (stored gamma encoded)
    float3 v0 = float3(m.vtx[i0]), v1 = float3(m.vtx[i1]), v2 = float3(m.vtx[i2]);
    float3 n = cross(v1 - v0, v2 - v0);
    float3 nw = float3x3(h.o2w[0], h.o2w[1], h.o2w[2]) * n;  // (columns: the instance's rotation and scale)
    if (length(nw) > 1e-8) N = normalize(nw);
    if (dot(N, dir) > 0.0) N = -N;
  }
  float3 L = p.sun.xyz;
  float ndl = saturate(dot(N, L));
  float sun = 0.0;
  if (ndl > 0.0) sun = Occluded(ray(X + N * 0.03, L, 0.0, 2000.0), accel, mats, 0x01) ? 0.0 : ndl;
  float3 ambient = mix(p.amb_down.rgb, p.amb_up.rgb, saturate(N.z * 0.5 + 0.5));
  // The frame's lights (streetlights, neon, headlights): another title's falloff (1 - d^2/r^2)^2, a spot's
  // cone; unshadowed (one ray each would cost too much here).
  float3 local = 0.0, top = 0.0;
  float top_l = 0.0;
  float3 top_pos = 0.0;
  for (uint i = 0; i < p.lights; i++) {
    device const GpuLight& l = lights[i];
    float3 v = l.pos.xyz - X;
    float d2 = dot(v, v), r2 = l.pos.w * l.pos.w;
    if (d2 >= r2) continue;
    float3 Ld = v * rsqrt(max(d2, 1e-6));
    float a = 1.0 - d2 / r2;
    a *= a * saturate(dot(N, Ld));
    if (l.color.w == 2.0) {
      float c = dot(-Ld, l.dir.xyz);
      a *= saturate((c - l.cone.x) / max(1.0 - l.cone.x, 1e-3) * 3.0);
    }
    float3 c = l.color.rgb * a;
    local += c;
    float lc = dot(c, float3(0.2126, 0.7152, 0.0722));
    if (lc > top_l) top_l = lc, top = c, top_pos = l.pos.xyz;
  }
  // The strongest one shadowed (one ray: a neon behind a wall lights nothing here)
  if (top_l > 0.0) {
    float3 v = top_pos - (X + N * 0.03);
    float len = length(v);
    if (len > 0.35 && Occluded(ray(X + N * 0.03, v / len, 0.0, len - 0.3), accel, mats, 0x01)) local -= top;
  }
  return albedo * (p.sun_color.rgb * sun + ambient + local);
}

float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// The game's light units to the lit scene's (exposure, encoding): the ratio over this frame's hits
// that are also on screen, eased over frames. c[0] the scale, c[1] c[2] the sums.
kernel void Calibrate(device atomic_float* c [[buffer(3)]], uint id [[thread_position_in_grid]]) {
  if (id != 0) return;
  // The sky's average colour (c[3..5] sums over c[6] samples) into c[7..9].
  float n = atomic_load_explicit(&c[6], memory_order_relaxed);
  if (n > 0.0) {
    for (int k = 0; k < 3; k++) {
      float avg = atomic_load_explicit(&c[3 + k], memory_order_relaxed) / n;
      float old_sky = atomic_load_explicit(&c[7 + k], memory_order_relaxed);
      atomic_store_explicit(&c[7 + k], old_sky > 0.0 ? mix(old_sky, avg, 0.2) : avg, memory_order_relaxed);
      atomic_store_explicit(&c[3 + k], 0.0, memory_order_relaxed);
    }
    atomic_store_explicit(&c[6], 0.0, memory_order_relaxed);
  }
  float seen = atomic_load_explicit(&c[1], memory_order_relaxed);
  float count = atomic_load_explicit(&c[11], memory_order_relaxed);
  if (count > 0.0) {  // (the seen hits' average brightness: c[12])
    float avg = seen / count, old_avg = atomic_load_explicit(&c[12], memory_order_relaxed);
    atomic_store_explicit(&c[12], old_avg > 0.0 ? mix(old_avg, avg, 0.1) : avg, memory_order_relaxed);
  }
  atomic_store_explicit(&c[11], 0.0, memory_order_relaxed);
  float shaded = atomic_load_explicit(&c[2], memory_order_relaxed);
  float old = atomic_load_explicit(&c[0], memory_order_relaxed);
  if (shaded > 1e-3 && seen > 0.0) {
    float r = clamp(seen / shaded, 1e-5, 1e3);
    atomic_store_explicit(&c[0], old > 0.0 ? mix(old, r, 0.1) : r, memory_order_relaxed);
  }
  atomic_store_explicit(&c[1], 0.0, memory_order_relaxed);
  atomic_store_explicit(&c[2], 0.0, memory_order_relaxed);
}

float3 IndWorld(depth2d<float> depth, constant IndirectParams& p, int2 q) {
  q = clamp(q, int2(0), int2(p.full) - 1);
  float2 uv = (float2(q) + 0.5) / float2(p.full);
  float4 w = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth.read(uint2(q)), 1.0) * p.inv_vp;
  return w.xyz / w.w;
}

// A texture of another resolution (the specular, the albedo) at a pixel of the depth.
float4 AtDepthPixel(texture2d<float> t, constant IndirectParams& p, float2 dpos) {
  int2 size = int2(t.get_width(), t.get_height());
  return t.read(uint2(clamp(int2(dpos * float2(size) / float2(p.full)), int2(0), size - 1)));
}

// The scene's colour where a hit point is seen, or w = 0.
float4 SeenAt(float3 X, texture2d<float> scene, depth2d<float> depth, constant IndirectParams& p) {
  float4 c = float4(X, 1.0) * p.vp;
  if (c.w < 0.05) return float4(0.0);
  float2 uv = float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
  if (any(uv < 0.0) || any(uv >= 1.0)) return float4(0.0);
  int2 q = int2(uv * float2(p.full));
  float3 S = IndWorld(depth, p, q);
  float dx = length(X - p.eye.xyz), ds = length(S - p.eye.xyz);
  if (abs(dx - ds) > 0.04 * dx + 0.3) return float4(0.0);  // (something else in front of it there)
  return float4(scene.read(uint2(min(int2(uv * float2(p.out)), int2(p.out) - 1))).rgb, 1.0);
}

// The sky in a direction: the frame's sky pixel there when it is on screen (and sky), else the
// sky's average colour this frame (Calibrate).
float3 SkyToward(float3 dir, texture2d<float> scene, depth2d<float> depth, constant IndirectParams& p,
                 device atomic_float* calib) {
  float4 c = float4(dir, 0.0) * p.vp;
  if (c.w > 1e-3) {
    float2 uv = float2(c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5);
    if (all(uv >= 0.0) && all(uv < 1.0)) {
      int2 q = int2(uv * float2(p.full));
      if (depth.read(uint2(q)) <= 0.0) return scene.read(uint2(min(int2(uv * float2(p.out)), int2(p.out) - 1))).rgb;
    }
  }
  return float3(atomic_load_explicit(&calib[7], memory_order_relaxed), atomic_load_explicit(&calib[8], memory_order_relaxed),
                atomic_load_explicit(&calib[9], memory_order_relaxed));
}

// A hit's light: as the frame shows it where it is on screen (everything the game lit it with),
// else shaded here (calibrated by the hits that are both, a sample of pixels adding to the sums).
float3 Radiance(thread const Hit& h, float3 X, float3 dir, texture2d<float> scene, depth2d<float> depth,
                instance_acceleration_structure accel, device const Material* mats, constant IndirectParams& p,
                device atomic_float* calib, float scale, bool sample_calib, device const GpuLight* lights) {
  float4 seen = SeenAt(X, scene, depth, p);
  if (seen.w > 0.0 && !sample_calib && p.debug != 13) return seen.rgb;
  float3 shaded = ShadeHit(h, X, dir, accel, mats, p, lights);
  if (seen.w > 0.0 && sample_calib) {
    atomic_fetch_add_explicit(&calib[11], 1.0, memory_order_relaxed);
    atomic_fetch_add_explicit(&calib[1], min(Luma(seen.rgb), 4.0), memory_order_relaxed);
    atomic_fetch_add_explicit(&calib[2], min(Luma(shaded), 4.0 / max(scale, 1e-4)), memory_order_relaxed);
  }
  // (diagnostic 13: always shaded here, to compare with what the frame shows)
  // (the scene's range: its pixels never pass 1; a hit shaded next to a bright lamp can, and one such
  // sample spreads into a glow through the upsampling)
  // (held to a few times the brightness the frame's own hits show: a hit shaded beside a bright
  // neon or lamp is one sample, and one too-bright sample blooms into a coloured glow)
  float3 lit = shaded * scale;
  float cap = max(atomic_load_explicit(&calib[12], memory_order_relaxed) * 6.0, 0.004);
  float lm = max(max(lit.r, lit.g), lit.b);
  if (!(lm < 1e6)) lit = 0.0;
  else if (lm > cap) lit *= cap / lm;
  return seen.w > 0.0 && p.debug != 13 ? seen.rgb : lit;
}

kernel void IndirectTrace(depth2d<float> depth [[texture(0)]],
                          texture2d<float> scene [[texture(1)]],
                          texture2d<float> spec [[texture(2)]],
                          texture2d<float, access::write> gi_out [[texture(3)]],
                          texture2d<float, access::write> refl_out [[texture(4)]],
                          instance_acceleration_structure accel [[buffer(0)]],
                          constant IndirectParams& p [[buffer(1)]],
                          device const Material* mats [[buffer(2)]],
                          device atomic_float* calib [[buffer(3)]],
                          device const GpuLight* lights [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
  if (any(gid >= p.size)) return;
  const float scale = atomic_load_explicit(&calib[0], memory_order_relaxed);
  const bool sample_calib = ((gid.x ^ gid.y) & 3) == 0;
  int2 q = min(int2(gid) * 2 + int2(p.frame & 1, (p.frame >> 1) & 1), int2(p.full) - 1);
  if (depth.read(uint2(q)) <= 0.0) {
    if (((gid.x | gid.y) & 7) == 0) {  // (the sky's average colour: a sample of its pixels)
      float3 sky = scene.read(uint2(min(int2((float2(q) + 0.5) * float2(p.out) / float2(p.full)), int2(p.out) - 1))).rgb;
      for (int k = 0; k < 3; k++) atomic_fetch_add_explicit(&calib[3 + k], sky[k], memory_order_relaxed);
      atomic_fetch_add_explicit(&calib[6], 1.0, memory_order_relaxed);
    }
    gi_out.write(float4(0.0, 0.0, 0.0, 1e6), gid);
    refl_out.write(float4(0.0), gid);
    return;
  }
  float3 P = IndWorld(depth, p, q);
  float dist = length(P - p.eye.xyz);
  float3 px1 = IndWorld(depth, p, q + int2(1, 0)), px0 = IndWorld(depth, p, q - int2(1, 0));
  float3 py1 = IndWorld(depth, p, q + int2(0, 1)), py0 = IndWorld(depth, p, q - int2(0, 1));
  float3 dx = length(px1 - P) < length(P - px0) ? px1 - P : P - px0;
  float3 dy = length(py1 - P) < length(P - py0) ? py1 - P : P - py0;
  float3 N = normalize(cross(dy, dx));
  float3 V = normalize(p.eye.xyz - P);
  if (dot(N, V) < 0.0) N = -N;
  float3 t = normalize(abs(N.z) < 0.99 ? cross(N, float3(0, 0, 1)) : cross(N, float3(1, 0, 0)));
  float3 b = cross(N, t);
  float3 origin = P + N * (0.02 + 0.002 * dist);
  float noise = Ign(float2(gid) + float(p.frame % 64) * 5.588238);
  // Diffuse: two cosine-weighted rays.
  float3 gi = 0.0;
  for (uint i = 0; i < (p.gi > 0.0 ? 2u : 0u); i++) {
    float2 u = fract(float2(0.7548777, 0.5698403) * float(i + (p.frame % 64) * 2) + noise);
    float r = sqrt(u.x), a = 6.2831853 * u.y;
    float3 dir = t * (r * cos(a)) + b * (r * sin(a)) + N * sqrt(max(1.0 - u.x, 0.0));
    Hit hh;
    if (NearestHit(ray(origin, dir, 0.0, p.eye.w), accel, mats, hh)) gi += Radiance(hh, origin + dir * hh.t, dir, scene, depth, accel, mats, p, calib, scale, sample_calib, lights);
  }
  gi_out.write(float4(gi * 0.5, dist), gid);
  // Reflection: the mirror direction spread by the surface's roughness (specular gloss, G).
  float4 sp = AtDepthPixel(spec, p, float2(q) + 0.5);
  float rough = clamp(1.0 - sp.g, 0.02, 1.0);
  float3 R = reflect(-V, N);
  float2 u = fract(float2(0.7548777, 0.5698403) * float(p.frame % 64) + float2(noise) * float2(1.0, 1.618));
  float spread = rough * rough * 0.5;
  float3 rt = normalize(abs(R.z) < 0.99 ? cross(R, float3(0, 0, 1)) : cross(R, float3(1, 0, 0)));
  float3 rb = cross(R, rt);
  float3 rdir = normalize(R + (rt * cos(6.2831853 * u.y) + rb * sin(6.2831853 * u.y)) * sqrt(u.x) * spread);
  if (dot(rdir, N) < 0.0) rdir = R;
  float4 refl = 0.0;
  if (sp.r > 0.02 && p.reflections > 0.0) {  // (no ray where the surface reflects next to nothing)
    Hit hh;
    if (NearestHit(ray(origin, rdir, 0.0, 1500.0), accel, mats, hh))
      refl = float4(Radiance(hh, origin + rdir * hh.t, rdir, scene, depth, accel, mats, p, calib, scale, sample_calib, lights), 1.0);
    else  // the sky: where the frame shows it in that direction, else its average colour
      refl = float4(SkyToward(rdir, scene, depth, p, calib), 1.0);
  }
  refl_out.write(refl, gid);
}

// The sun's visibility on the surfaces drawn after its pass (water, glass: nearer in the live depth
// than in the one kept from the sun's pass), 1 elsewhere; soft by the sun's disc, stable per pixel.
kernel void ForwardShadow(depth2d<float> kept [[texture(0)]],
                          depth2d<float> live [[texture(1)]],
                          texture2d<float, access::write> out [[texture(2)]],
                          instance_acceleration_structure accel [[buffer(0)]],
                          constant IndirectParams& p [[buffer(1)]],
                          device const Material* mats [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
  if (any(gid >= p.full)) return;
  float dl = live.read(gid), dk = kept.read(gid);
  if (dl <= 0.0 || dl <= dk + 1e-6) { out.write(float4(1.0), gid); return; }
  float2 uv = (float2(gid) + 0.5) / float2(p.full);
  float4 wp = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, dl, 1.0) * p.inv_vp;
  float3 P = wp.xyz / wp.w;
  float dist = length(P - p.eye.xyz);
  float3 L = p.sun.xyz;
  float3 t = normalize(abs(L.z) < 0.99 ? cross(L, float3(0, 0, 1)) : cross(L, float3(1, 0, 0)));
  float3 b = cross(L, t);
  float3 origin = P + L * (0.05 + 0.001 * dist) + float3(0, 0, 0.02);
  float noise = Ign(float2(gid) + float(p.frame % 16) * 5.588238);
  float open = 0.0;
  for (uint i = 0; i < 4; i++) {
    float2 u = fract(float2(0.7548777, 0.5698403) * float(i + (p.frame % 16) * 4) + noise);
    float r = sqrt(u.x) * p.sun.w, a = 6.2831853 * u.y;
    float3 dir = normalize(L + t * (r * cos(a)) + b * (r * sin(a)));
    open += Occluded(ray(origin, dir, 0.0, 4000.0), accel, mats, 0x01) ? 0.0 : 1.0;
  }
  out.write(float4(open * 0.25), gid);
}

// Accumulated over frames (reprojected, same view distance); w: the history length.
kernel void IndirectTemporal(depth2d<float> depth [[texture(0)]],
                             texture2d<float, access::read> gi_raw [[texture(1)]],
                             texture2d<float, access::read> refl_raw [[texture(2)]],
                             texture2d<float, access::read> gi_prev [[texture(3)]],
                             texture2d<float, access::read> refl_prev [[texture(4)]],
                             texture2d<float, access::write> gi_next [[texture(5)]],
                             texture2d<float, access::write> refl_next [[texture(6)]],
                             constant IndirectParams& p [[buffer(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
  if (any(gid >= p.size)) return;
  float4 g = gi_raw.read(gid), r = refl_raw.read(gid);
  if (g.w > 1e5) { gi_next.write(g, gid); refl_next.write(float4(0.0), gid); return; }
  if (!all(isfinite(g.rgb))) g.rgb = 0.0;  // (a NaN kept in the history spreads for good)
  if (!all(isfinite(r))) r = 0.0;
  {  // (an outlier, a hit beside a bright lamp: held to a few times its neighbours' brightness)
    float sl = 0.0, sn = 0.0, gl = 0.0;
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) {
        if (x == 0 && y == 0) continue;
        uint2 q = uint2(clamp(int2(gid) + int2(x, y), int2(0), int2(p.size) - 1));
        float4 n = refl_raw.read(q);
        if (n.w > 0.0) sl += Luma(n.rgb), sn += 1.0;
        gl += Luma(gi_raw.read(q).rgb);
      }
    float lim = (sn > 0.0 ? sl / sn : 0.0) * 4.0 + 0.02;
    float rl = Luma(r.rgb);
    if (r.w > 0.0 && rl > lim) r.rgb *= lim / rl;
    float glim = gl / 8.0 * 4.0 + 0.02, gll = Luma(g.rgb);
    if (gll > glim) g.rgb *= glim / gll;
  }
  float4 go = g, ro = r;
  // This frame's reflections around (3x3): the history is held within their mean +- 1.25 sigma
  // (a moved reflection leaves no trail; noise is not mistaken for change).
  float3 m1 = 0.0, m2 = 0.0;
  float mn = 0.0;
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
      float4 n = refl_raw.read(uint2(clamp(int2(gid) + int2(x, y), int2(0), int2(p.size) - 1)));
      if (n.w > 0.0) m1 += n.rgb, m2 += n.rgb * n.rgb, mn += 1.0;
    }
  float3 mean = mn > 0.0 ? m1 / mn : 0.0;
  float3 sigma = mn > 0.0 ? sqrt(max(m2 / mn - mean * mean, 0.0)) : 0.0;
  if (p.history != 0) {
    int2 q = min(int2(gid) * 2 + int2(p.frame & 1, (p.frame >> 1) & 1), int2(p.full) - 1);
    float4 pc = float4(IndWorld(depth, p, q), 1.0) * p.prev_vp;
    if (pc.w > 1e-4) {
      int2 pq = int2(float2(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5) * float2(p.size));
      if (all(pq >= int2(0)) && all(pq < int2(p.size))) {
        float4 hg = gi_prev.read(uint2(pq)), hr = refl_prev.read(uint2(pq));
        if (!all(isfinite(hg.rgb))) hg.rgb = g.rgb;
        if (!all(isfinite(hr))) hr = r;
        float hd = abs(hg.w) , n = floor(hd / 1e5);  // (w: distance + 1e5 x history length)
        float hdist = hd - n * 1e5;
        if (abs(hdist - g.w) < 0.03 * g.w + 0.05) {
          float count = min(n + 1.0, 16.0);
          go.rgb = mix(hg.rgb, g.rgb, 1.0 / count);
          // reflections: the history held to this frame's neighbourhood
          float rc = min(count, 16.0);
          float3 hc = mn > 0.0 ? clamp(hr.rgb, mean - 1.25 * sigma - 0.01, mean + 1.25 * sigma + 0.01) : hr.rgb;
          if (hr.w <= 0.001) hc = r.rgb;
          ro.rgb = r.w > 0.0 ? mix(hc, r.rgb, 1.0 / rc) : hc;
          ro.w = mix(hr.w, r.w, 1.0 / rc);
          go.w = g.w + count * 1e5;
          gi_next.write(go, gid);
          refl_next.write(ro, gid);
          return;
        }
      }
    }
  }
  go.w = g.w + 1e5;
  gi_next.write(go, gid);
  refl_next.write(ro, gid);
}

// Edge-aware blur of the accumulated bounce light and reflections (5x5 at a step: run at 1 then 2):
// neighbours at a similar view distance; the reflections' kernel narrow on smooth surfaces (sharp
// mirror images on wet roads, glass) and wider on rough ones.
kernel void IndirectFilter(texture2d<float, access::read> gi_in [[texture(0)]],
                           texture2d<float, access::read> refl_in [[texture(1)]],
                           texture2d<float> spec [[texture(2)]],
                           texture2d<float, access::write> gi_out [[texture(3)]],
                           texture2d<float, access::write> refl_out [[texture(4)]],
                           constant IndirectParams& p [[buffer(1)]],
                           constant int& step [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
  if (any(gid >= p.size)) return;
  float4 cg = gi_in.read(gid), cr = refl_in.read(gid);
  float cd = cg.w - floor(cg.w / 1e5) * 1e5;
  if (cg.w > 9e5) { gi_out.write(cg, gid); refl_out.write(cr, gid); return; }
  float rough = clamp(1.0 - AtDepthPixel(spec, p, float2(gid) * 2.0 + 1.0).g, 0.0, 1.0);
  float rs = 0.35 + 1.65 * rough;  // (the reflections' kernel width, in steps)
  float3 g = 0.0, r = 0.0;
  float gw = 0.0, rw = 0.0, rv = 0.0;
  for (int y = -2; y <= 2; y++)
    for (int x = -2; x <= 2; x++) {
      int2 q = clamp(int2(gid) + int2(x, y) * step, int2(0), int2(p.size) - 1);
      float4 sg = gi_in.read(uint2(q)), sr = refl_in.read(uint2(q));
      float sd = sg.w - floor(sg.w / 1e5) * 1e5;
      float wd = exp(-abs(sd - cd) / (0.015 * cd + 0.04));
      float d2 = float(x * x + y * y);
      float wg = exp(-d2 / 4.5) * wd;
      g += sg.rgb * wg, gw += wg;
      float wr = exp(-d2 / (2.0 * rs * rs)) * wd;
      r += sr.rgb * wr * sr.w, rw += wr * sr.w, rv += wr;
    }
  gi_out.write(float4(g / max(gw, 1e-6), cg.w), gid);
  refl_out.write(rw > 1e-5 ? float4(r / rw, rw / max(rv, 1e-6)) : float4(0.0), gid);
}

struct VOut { float4 pos [[position]]; float2 uv; };
vertex VOut FullscreenVS(uint id [[vertex_id]]) {
  VOut o;
  float2 uv = float2((id << 1) & 2, id & 2);
  o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
  o.uv = uv;
  return o;
}
// The half-resolution visibility at a scene pixel: its four nearest texels, weighted by how close
// their view distance is to the pixel's (x: visibility, y: the darkest around).
float2 Upsample(texture2d<float> vis, depth2d<float> depth, constant Params& p, float2 pos) {
  int2 q = int2(pos);
  float d = depth.read(uint2(clamp(q, int2(0), int2(p.full) - 1)));
  if (d <= 0.0) return float2(1.0);
  float dist = length(WorldAt(depth, p, q) - p.eye.xyz);
  float2 h = pos / float(p.scale) - 0.5;
  int2 b = int2(floor(h));
  float2 f = h - floor(h);
  float2 sum = 0.0;
  float wsum = 0.0;
  for (int k = 0; k < 4; k++) {
    int2 o = int2(k & 1, k >> 1);
    float4 s = vis.read(uint2(clamp(b + o, int2(0), int2(p.size) - 1)));
    float w = (o.x ? f.x : 1.0 - f.x) * (o.y ? f.y : 1.0 - f.y);
    w = w * exp(-abs(s.z - dist) / (0.02 * dist + 0.05)) + 1e-5;
    sum += s.xy * w;
    wsum += w;
  }
  return sum / wsum;
}
fragment float4 MultiplyPS(VOut i [[stage_in]], texture2d<float> vis [[texture(0)]], depth2d<float> depth [[texture(3)]],
                           constant Params& p [[buffer(1)]]) {
  float v = Upsample(vis, depth, p, i.pos.xy).x;
  v = isfinite(v) ? saturate(v) : 1.0;
  return float4(v, v, v, v);
}
// A light's visibility (bilateral 5x5 on the view distance) into the target's alpha, which the
// light's own draw then multiplies its contribution by (blend: src * dst alpha + dst).
fragment float4 LightAlphaPS(VOut i [[stage_in]], texture2d<float> vis [[texture(0)]],
                             constant uint& debug [[buffer(1)]], texture2d<float> tiles [[texture(1)]],
                             constant uint4& rect [[buffer(2)]]) {
  if (debug == 8 || debug == 9) return float4(0.0);  // (diagnostic: the shadowed lights off)
  {  // (no shadow within a tile of here: lit, no filter)
    const int2 t = (int2(i.pos.xy * 0.5) - int2(rect.xy / 2)) / 16, tn = int2(((rect.zw + 1) / 2 + 15) / 16);
    float near = 0.0;
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) near = max(near, tiles.read(uint2(clamp(t + int2(x, y), int2(0), tn - 1))).x);
    if (near <= 0.0) return float4(0.0, 0.0, 0.0, 1.0);
  }
  // The visibility is at half resolution, with each texel's penumbra width (full-resolution pixels).
  // The filter follows it: tight where the blocker touches the surface, as wide as the penumbra
  // further out (contact-hardening soft shadows), across the same surface only (view distance).
  const int2 size = int2(vis.get_width(), vis.get_height());
  const float2 hp = i.pos.xy * 0.5;
  const int2 q = clamp(int2(hp), int2(0), size - 1);
  const float4 c = vis.read(uint2(q));
  float pen = c.z;
  for (int y = -2; y <= 2; y++)  // (lit texels next to a shadow take its penumbra)
    for (int x = -2; x <= 2; x++) {
      const float4 s = vis.read(uint2(clamp(q + int2(x, y) * 2, int2(0), size - 1)));
      if (abs(s.y - c.y) < 0.05 * c.y + 0.2) pen = max(pen, s.z * 0.8);
    }
  const float radius = clamp(pen * 0.25, 0.75, 10.0);  // (half-res texels: a penumbra's half width)
  float sum = 0.0, wsum = 0.0;
  for (int k = 0; k < 24; k++) {  // a spiral disc (golden angle), radius-scaled
    const float rr = radius * sqrt((float(k) + 0.5) / 24.0), a = float(k) * 2.39996323;
    const float2 o = float2(cos(a), sin(a)) * rr;
    const int2 sq = clamp(int2(hp + o), int2(0), size - 1);
    const float4 s = vis.read(uint2(sq));
    const float w = exp(-abs(s.y - c.y) / (0.02 * c.y + 0.05));
    sum += s.x * w;
    wsum += w;
  }
  const float a = (sum + c.x) / (wsum + 1.0);
  return float4(0.0, 0.0, 0.0, isfinite(a) ? saturate(a) : 1.0);  // (a NaN would blow up the light: a bloom blob)
}
// The scene with the bounce light (on the surface's albedo) and reflections (on its specular
// intensity, by Fresnel) added: the indirect terms bilateral-upsampled from half resolution.
fragment float4 IndirectPS(VOut i [[stage_in]], texture2d<float> scene [[texture(0)]], texture2d<float> albedo [[texture(1)]],
                           texture2d<float> spec [[texture(2)]], texture2d<float> gi [[texture(3)]],
                           texture2d<float> refl [[texture(4)]], depth2d<float> depth [[texture(5)]],
                           texture2d<float> forward [[texture(6)]], texture2d<float> tint [[texture(7)]],
                           constant IndirectParams& p [[buffer(1)]]) {
  float4 c = scene.read(uint2(i.pos.xy));
  if (p.tinted != 0) {  // sunlight through glass takes its colour (the sun pass dimmed it already)
    int2 tsz = int2(tint.get_width(), tint.get_height());
    int2 tq = min(int2(i.pos.xy * float2(tsz) / float2(p.out)), tsz - 1);
    // (a gentle tint: glass colours what passes, it does not multiply a lamp's light threefold)
    float3 t = tint.read(uint2(tq)).rgb;
    if (all(isfinite(t))) c.rgb *= clamp(mix(float3(1.0), t, 0.5), 0.6, 1.25);
  }
  {  // water and glass: the sun's ray-traced shadow (3x3 average of the stable per-pixel rays)
    int2 fq = min(int2(i.pos.xy * float2(p.full) / float2(p.out)), int2(p.full) - 1);
    float v = 0.0;
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) v += forward.read(uint2(clamp(fq + int2(x, y), int2(0), int2(p.full) - 1))).x;
    c.rgb *= mix(1.0, v / 9.0, 0.6);
  }
  if (p.debug == 12) return float4(1.0, 0.0, 0.0, 1.0);
  if (p.debug == 14) return float4(AtDepthPixel(spec, p, i.pos.xy * float2(p.full) / float2(p.out)).rgb, 1.0);
  float2 dpos = i.pos.xy * float2(p.full) / float2(p.out);  // (in the depth's pixels)
  int2 q = min(int2(dpos), int2(p.full) - 1);
  if (depth.read(uint2(q)) <= 0.0) return c;
  float3 P = IndWorld(depth, p, q);
  float dist = length(P - p.eye.xyz);
  float2 h = dpos * 0.5 - 0.5;
  int2 b0 = int2(floor(h));
  float3 g = 0.0, r = 0.0;
  float gw = 0.0, rw = 0.0, rv = 0.0;
  for (int y = -1; y <= 2; y++)
    for (int x = -1; x <= 2; x++) {
      int2 s = clamp(b0 + int2(x, y), int2(0), int2(p.size) - 1);
      float4 sg = gi.read(uint2(s)), sr = refl.read(uint2(s));
      float sd = sg.w - floor(sg.w / 1e5) * 1e5;
      float2 o = float2(b0 + int2(x, y)) - h;
      float w = exp(-dot(o, o) / 1.5) * exp(-abs(sd - dist) / (0.02 * dist + 0.05)) + 1e-6;
      g += sg.rgb * w, gw += w;
      r += sr.rgb * w * sr.w, rw += w * sr.w, rv += w;
    }
  g /= gw;
  float3 a = albedo.read(uint2(clamp(int2(dpos * float2(albedo.get_width(), albedo.get_height()) / float2(p.full)),
                                     int2(0), int2(albedo.get_width(), albedo.get_height()) - 1))).rgb;
  a *= a;  // (stored gamma encoded)
  if (!all(isfinite(g))) g = 0.0;
  float3 outc = c.rgb + a * g * p.gi;
  if (p.debug == 10) return float4(a * g * p.gi * 4.0, c.a);
  if (p.debug == 11 || p.debug == 13) return float4(rw > 1e-4 ? r / rw : float3(1, 0, 1) * 0.0, c.a);
  if (rw > 1e-4) {
    float4 sp = AtDepthPixel(spec, p, dpos);
    float3 V = normalize(p.eye.xyz - P);
    // (the normal from the depth's neighbours: screen derivatives repeat across a depth pixel)
    float3 px1 = IndWorld(depth, p, q + int2(1, 0)), px0 = IndWorld(depth, p, q - int2(1, 0));
    float3 py1 = IndWorld(depth, p, q + int2(0, 1)), py0 = IndWorld(depth, p, q - int2(0, 1));
    float3 ex = length(px1 - P) < length(P - px0) ? px1 - P : P - px0;
    float3 ey = length(py1 - P) < length(P - py0) ? py1 - P : P - py0;
    float3 N = normalize(cross(ey, ex));
    if (dot(N, V) < 0.0) N = -N;
    if (any(isnan(N))) N = V;
    float f = 0.04 + 0.96 * pow(1.0 - saturate(dot(N, V)), 5.0);
    float k = saturate(sp.r) * f * (rw / rv) * p.reflections;
    float3 add = r / rw;
    if (all(isfinite(add)) && isfinite(k)) outc = mix(outc, outc + add, k);
  }
  return float4(all(isfinite(outc)) ? outc : c.rgb, c.a);
}
// The occlusion into the SSAO target (its red channel, 1: open).
fragment float4 AoWritePS(VOut i [[stage_in]], texture2d<float> ao [[texture(0)]]) {
  float a = ao.read(uint2(i.pos.xy)).x;
  return float4(isfinite(a) ? saturate(a) : 1.0);
}
// The target's alpha as it was before the lights (restored after them).
fragment float4 RestoreAlphaPS(VOut i [[stage_in]], texture2d<float> saved [[texture(0)]]) {
  return saved.read(uint2(i.pos.xy));
}

// The target's channels before (x) and after (y) the game's cascade pass multiplied its factor in.
fragment float4 CombinePS(VOut i [[stage_in]], texture2d<float> vis [[texture(0)]],
                          texture2d<float> before [[texture(1)]], texture2d<float> after [[texture(2)]],
                          depth2d<float> depth [[texture(3)]], constant Params& p [[buffer(1)]]) {
  float2 v = Upsample(vis, depth, p, i.pos.xy);
  uint2 q = uint2(i.pos.xy);
  float4 x = before.read(q), y = after.read(q);
  float4 cascades = select(float4(1.0), saturate(y / max(x, 1e-4)), x > 1.0 / 255.0);
  // The cascades count where no ray-traced shadow is around (what the structures lack: peds,
  // vehicles, foliage), the ray-traced visibility everywhere.
  float4 f = min(float4(v.x), mix(float4(1.0), cascades, smoothstep(0.55, 0.95, v.y)));
  if (p.debug == 4) f = cascades;
  if (p.debug == 5) f = float4(v.x);
  f = select(float4(1.0), saturate(f), isfinite(f));
  return x * f;
}
)";

struct Mesh {
  id<MTLBuffer> vertices = nil, indices = nil;
  uint32_t vertex_count = 0, index_count = 0;
  id<MTLAccelerationStructure> blas = nil;
  uint64_t last_frame = 0;
  float center[3] = {}, radius = 0;  // its vertices' bounding sphere
  bool failed = false;
  uint64_t drawn = ~0ull;   // the last frame the game drew it (anywhere)
  uint32_t placements = 0;  // its instances kept (a mesh placed once is a single object: a door)
  // A cut-out mesh: its texture coordinates and the texture whose alpha the rays test.
  id<MTLBuffer> uvs = nil;
  id<MTLTexture> texture = nil;
  float alpha_ref = 0.5f;
  bool cutout = false;  // alpha tested (else the texture colours what rays hit)
  bool glass = false;   // see-through (Transmit)
};

// A moving mesh: its vertices per frame slot (refitted in place), this frame's positions.
struct DynMesh {
  Mesh mesh;
  id<MTLBuffer> vertices[3] = {};
  std::vector<float> positions;
  float m[12];
  uint64_t frame = ~0ull;
  bool built = false;
  bool caster = true;
};

struct GpuMaterial {  // as the shaders' Material
  uint64_t idx, uv, vtx;
  MTLResourceID tex;
  float ref;
  uint32_t flags;  // 1 cut-out, 2 moving, 4 textured
};

struct Instance {
  Mesh* mesh;
  bool caster;
  float m[12];  // MTLPackedFloat4x3: 4 columns of xyz
  float center[3], radius;  // in the world
  uint64_t seen;            // the last frame the game drew it
};

struct State {
  std::once_flag init;
  bool ok = false;
  id<MTLDevice> device = nil;
  id<MTLComputePipelineState> visibility = nil, temporal = nil, filter = nil;
  id<MTLComputePipelineState> ao_trace = nil, ao_temporal = nil, ao_filter = nil;
  id<MTLComputePipelineState> ind_trace = nil, ind_temporal = nil, forward_shadow = nil;
  id<MTLTexture> forward_vis = nil;
  id<MTLComputePipelineState> calibrate = nil, ind_filter = nil;
  id<MTLTexture> gi_f[2] = {}, refl_f[2] = {};  // the blur's ping-pong
  id<MTLTexture> spec_keep = nil;  // the G-buffer's specular this frame (KeepSpecular)
  std::vector<float> frame_lights;  // AddLight: 16 floats each (GpuLight)
  id<MTLBuffer> light_buffers[3] = {};
  uint64_t spec_keep_frame = ~0ull;
  id<MTLBuffer> calib = nil;  // the hits' shading scale (Calibrate)
  id<MTLTexture> ind_copy = nil, ind_out = nil, gi_raw = nil, refl_raw = nil, gi_hist[2] = {}, refl_hist[2] = {};
  id<MTLTexture> no_spec = nil;
  uint32_t ind_index = 0;
  uint64_t before_frame = ~0ull, ind_frame = ~0ull;
  id<MTLTexture> ao_raw = nil, ao_history[2] = {}, ao_out = nil;
  uint32_t ao_index = 0;
  uint64_t ao_frame = ~0ull;
  id<MTLTexture> depth = nil;  // this frame's scene depth (the upsampling's)
  id<MTLTexture> depth_keep = nil;  // a copy of it (the indirect pass runs after the game reuses it)
  id<MTLTexture> sun_tint = nil;    // the colour glass gives the sunlight (half resolution, this frame's)
  uint64_t depth_keep_frame = ~0ull;
  id<MTLLibrary> library = nil;
  std::unordered_map<uint64_t, id<MTLRenderPipelineState>> pipelines;  // by function, pixel format, mask
  std::unordered_map<uint64_t, Mesh> meshes;
  std::vector<uint64_t> pending;
  std::unordered_set<uint64_t> pending_set;
  // The static world's instances by mesh and placement: kept while out of view (casters the game
  // does not draw this frame), dropped once in view and not drawn (gone, moved, a lower detail).
  std::unordered_map<uint64_t, Instance> instances;
  std::unordered_map<uint64_t, DynMesh> dynamic;  // by key; this frame's are dynamic_frame
  std::vector<DynMesh*> dynamic_frame;
  id<MTLBuffer> dynamic_scratch = nil;
  float cam_vp[16] = {};
  float cam_eye[3] = {};
  bool next_caster = true;  // SetCaster
  id<MTLBuffer> instance_buffers[kSlots] = {};
  id<MTLBuffer> material_buffers[kSlots] = {};  // GpuMaterial per scene instance
  NSMutableArray<id<MTLResource>>* scene_resources = nil;  // what the cut-out materials point at
  id<MTLAccelerationStructure> scenes[kSlots] = {};
  uint64_t scene_sizes[kSlots] = {};
  id<MTLBuffer> scratch = nil;
  id<MTLTexture> raw = nil, history[2] = {}, filtered = nil;
  id<MTLTexture> before = nil, after = nil;  // the target's copies around the game's pass (hybrid)
  id<MTLTexture> pending_target = nil;       // BeginSunShadows ran: FinishSunShadows combines
  uint32_t pending_mask = 0xF;
  std::vector<uint8_t> pending_params;
  uint32_t tex_w = 0, tex_h = 0, history_index = 0;
  uint64_t frame = 0, built = 0, built_tris = 0, stat_frames = 0;
  std::vector<std::pair<uint64_t, id<MTLAccelerationStructure>>> graveyard;  // (frame, structure): GPU may still read
  std::mutex mutex;
  // Local lights: their visibility, the target's alpha before them, lights shadowed this frame.
  struct {
    bool valid = false;
    uint64_t frame = 0;
    uint32_t ox = 0, oy = 0, ex = 0, ey = 0;
    float coverage = 0;
    bool whole = false;
  } accepted;
  id<MTLComputePipelineState> light_visibility = nil, light_tiles_pso = nil;
  id<MTLTexture> light_vis = nil, light_saved = nil, light_tiles = nil;
  id<MTLTexture> light_saved_from = nil;  // ShadowLight saved this target's alpha: EndLights restores it
  uint32_t lights_frame = 0, lights_total = 0, lights_shadowed = 0;
  std::vector<float> light_coverage;  // this frame's lights' screen areas (the next frame's threshold)
  float light_threshold = 0;
  float light_area = 0;  // the screen area shadowed this frame
  uint32_t headlights_frame = 0;
  uint64_t light_skips[6] = {};  // (diagnostic) cap, range, off screen, small, under the threshold; whole screen
  // This frame's scene (BuildScene).
  uint64_t scene_frame = ~0ull;
  bool scene_ok = false;
  uint32_t scene_slot = 0, scene_count = 0;
  NSArray<id<MTLAccelerationStructure>>* scene_structures = nil;
  // GPU timestamps per slot (start/end: mesh builds, scene build, rays + filter), summed per log.
  id<MTLCounterSampleBuffer> timers[kSlots] = {};
  std::mutex timing_mutex;
  double gpu_ns[6] = {}, tick_ns = 1.0;  // + the lights' rays, ambient occlusion, indirect
  id<MTLCounterSampleBuffer> pass_timers[2][kSlots] = {};  // start/end: ambient occlusion, indirect
  uint32_t gpu_frames = 0, light_gpu_frames = 0;
  id<MTLCounterSampleBuffer> light_timers[kSlots] = {};  // start/end of each light's rays (64 a frame)
  uint32_t light_timed[kSlots] = {};
} g;

void Init() {
  if (!g.device) g.device = MTLCreateSystemDefaultDevice();
  if (!g.device || !g.device.supportsRaytracing) {
    REXLOG_INFO("[rt] no hardware ray tracing on this device: ray-traced shadows off");
    return;
  }
  NSError* error = nil;
  MTLCompileOptions* options = [MTLCompileOptions new];
  options.languageVersion = MTLLanguageVersion3_1;
  std::string source = kShaderSource;
  source.replace(source.find("SELF_SKIP_MODE"), 14, std::to_string(std::clamp(REXCVAR_GET(mgsv_rt_self_skip), 0, 2)) + "u");
  g.library = [g.device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:options error:&error];
  if (!g.library) {
    REXLOG_ERROR("[rt] shaders failed to compile: {}", error ? error.localizedDescription.UTF8String : "?");
    return;
  }
  g.visibility = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"SunVisibility"] error:&error];
  g.filter = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"SunFilter"] error:&error];
  g.temporal = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"SunTemporal"] error:&error];
  g.ao_trace = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"AoTrace"] error:&error];
  g.ao_temporal = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"AoTemporal"] error:&error];
  g.ao_filter = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"AoFilter"] error:&error];
  g.ind_trace = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"IndirectTrace"] error:&error];
  g.ind_temporal = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"IndirectTemporal"]
                                                           error:&error];
  g.forward_shadow = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"ForwardShadow"]
                                                             error:&error];
  g.calibrate = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"Calibrate"] error:&error];
  g.ind_filter = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"IndirectFilter"]
                                                         error:&error];
  g.light_tiles_pso = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"LightTiles"] error:nil];
  g.light_visibility = [g.device newComputePipelineStateWithFunction:[g.library newFunctionWithName:@"LightVisibility"]
                                                               error:&error];
  if (!g.visibility || !g.filter || !g.temporal || !g.light_visibility || !g.light_tiles_pso || !g.ao_trace || !g.ao_temporal || !g.ao_filter ||
      !g.ind_trace || !g.ind_temporal || !g.forward_shadow || !g.calibrate || !g.ind_filter) {
    REXLOG_ERROR("[rt] compute pipelines failed: {}", error ? error.localizedDescription.UTF8String : "?");
    return;
  }
  g.ok = true;
  REXLOG_INFO("[rt] ray-traced sun shadows ready on {}", g.device.name.UTF8String);
  // Timing (the log's GPU ms): timestamps at encoder boundaries, where the device samples them.
  if ([g.device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
    for (id<MTLCounterSet> set in g.device.counterSets) {
      if (![set.name isEqualToString:MTLCommonCounterSetTimestamp]) continue;
      MTLCounterSampleBufferDescriptor* d = [MTLCounterSampleBufferDescriptor new];
      d.counterSet = set;
      d.sampleCount = 6;
      d.storageMode = MTLStorageModeShared;
      for (uint32_t i = 0; i < kSlots; i++) g.timers[i] = [g.device newCounterSampleBufferWithDescriptor:d error:nil];
      d.sampleCount = 2;
      for (int k = 0; k < 2; k++)
        for (uint32_t i = 0; i < kSlots; i++) g.pass_timers[k][i] = [g.device newCounterSampleBufferWithDescriptor:d error:nil];
      d.sampleCount = 128;
      for (uint32_t i = 0; i < kSlots; i++)
        g.light_timers[i] = [g.device newCounterSampleBufferWithDescriptor:d error:nil];
    }
    MTLTimestamp c0, g0, c1, g1;
    [g.device sampleTimestamps:&c0 gpuTimestamp:&g0];
    usleep(20000);
    [g.device sampleTimestamps:&c1 gpuTimestamp:&g1];
    if (g1 > g0) g.tick_ns = double(c1 - c0) / double(g1 - g0);  // (the CPU's in nanoseconds)
  }
}

// Full-screen pass into the target: MultiplyPS blended dst * src (as the game's shadow pass,
// 06000400), or CombinePS written as is; only the game pass's channels (plume mask bits).
enum class Pass : uint32_t { kMultiply, kCombine, kLightAlpha, kRestoreAlpha, kAoWrite, kIndirect };
id<MTLRenderPipelineState> TargetPipeline(Pass pass, MTLPixelFormat format, uint32_t mask) {
  const bool combine = pass != Pass::kMultiply;  // (written as is, no blending)
  auto& p = g.pipelines[uint64_t(pass) << 40 | uint64_t(mask) << 32 | uint32_t(format)];
  if (p) return p;
  MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
  d.vertexFunction = [g.library newFunctionWithName:@"FullscreenVS"];
  NSString* fragment = pass == Pass::kMultiply ? @"MultiplyPS" : pass == Pass::kCombine ? @"CombinePS"
                       : pass == Pass::kLightAlpha ? @"LightAlphaPS" : pass == Pass::kAoWrite ? @"AoWritePS"
                       : pass == Pass::kIndirect ? @"IndirectPS" : @"RestoreAlphaPS";
  d.fragmentFunction = [g.library newFunctionWithName:fragment];
  d.colorAttachments[0].pixelFormat = format;
  d.colorAttachments[0].writeMask = (mask & 1 ? MTLColorWriteMaskRed : 0) | (mask & 2 ? MTLColorWriteMaskGreen : 0) |
                                    (mask & 4 ? MTLColorWriteMaskBlue : 0) | (mask & 8 ? MTLColorWriteMaskAlpha : 0);
  if (!combine) {
    d.colorAttachments[0].blendingEnabled = YES;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorSourceColor;
    d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorZero;
    d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorSourceAlpha;
  }
  NSError* error = nil;
  p = [g.device newRenderPipelineStateWithDescriptor:d error:&error];
  if (!p) REXLOG_ERROR("[rt] target pipeline failed: {}", error ? error.localizedDescription.UTF8String : "?");
  return p;
}

void DrawToTarget(id<MTLCommandBuffer> cb, id<MTLTexture> target, id<MTLRenderPipelineState> pipeline, uint32_t width,
                  uint32_t height, const void* params, size_t params_size, bool combine) {
  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = target;
  rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
  [re setRenderPipelineState:pipeline];
  MTLViewport vp = {0, 0, double(width), double(height), 0, 1};
  [re setViewport:vp];
  [re setFragmentTexture:g.filtered atIndex:0];
  [re setFragmentTexture:g.depth atIndex:3];
  if (combine) {
    [re setFragmentTexture:g.before atIndex:1];
    [re setFragmentTexture:g.after atIndex:2];
  }
  [re setFragmentBytes:params length:params_size atIndex:1];
  [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [re endEncoding];
}

void CopyTexture(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to) {
  id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
  [b copyFromTexture:from toTexture:to];
  [b endEncoding];
}

MTLAccelerationStructurePassDescriptor* TimedPass(uint32_t slot, uint32_t first) {
  MTLAccelerationStructurePassDescriptor* d = [MTLAccelerationStructurePassDescriptor accelerationStructurePassDescriptor];
  if (g.timers[slot]) {
    d.sampleBufferAttachments[0].sampleBuffer = g.timers[slot];
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = first;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = first + 1;
  }
  return d;
}

void UseSceneResources(id<MTLComputeCommandEncoder> enc) {
  const NSUInteger n = g.scene_resources.count;
  if (!n) return;
  std::vector<__unsafe_unretained id<MTLResource>> list(n);
  for (NSUInteger i = 0; i < n; i++) list[i] = g.scene_resources[i];
  [enc useResources:list.data() count:n usage:MTLResourceUsageRead];
}

id<MTLTexture> MakeTexture(MTLPixelFormat format, uint32_t w, uint32_t h) {
  MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
  d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
  d.storageMode = MTLStorageModePrivate;
  return [g.device newTextureWithDescriptor:d];
}

}  // namespace

bool Available() {
  std::call_once(g.init, Init);
  return g.ok && REXCVAR_GET(mgsv_rt_shadows);
}

// The world is captured (AddInstance, AddDynamic) for the ray tracing.
bool Capturing() { return REXCVAR_GET(mgsv_rt_shadows) && Available(); }

bool Hybrid() { return REXCVAR_GET(mgsv_rt_hybrid); }

void AddInstance(uint64_t key, const float w[16], const Material* material, const FillFn& fill) {
  if (!Capturing()) return;
  std::lock_guard lock(g.mutex);
  // Once per mesh and placement (the G-buffer and the shadow cascades draw the same things).
  uint64_t h = key;
  for (int i : {12, 13, 14, 0, 5, 10}) {
    int32_t q = int32_t(std::lround(w[i] * 64.0f));
    h = (h ^ uint32_t(q)) * 0x100000001B3ull;
  }
  if (auto found = g.instances.find(h); found != g.instances.end()) {
    found->second.seen = g.frame;
    found->second.caster = g.next_caster;
    found->second.mesh->drawn = g.frame;
    return;
  }
  if (g.instances.size() >= kMaxInstances) return;
  auto [it, fresh] = g.meshes.try_emplace(key);
  Mesh& m = it->second;
  if (fresh) {
    std::vector<float> positions, uvs;
    std::vector<uint32_t> indices;
    if (!fill(positions, indices, material ? &uvs : nullptr) || positions.size() < 9 || indices.size() < 3 ||
        (material && uvs.size() != positions.size() / 3 * 2)) {
      m.failed = true;
    } else {
      m.vertex_count = uint32_t(positions.size() / 3), m.index_count = uint32_t(indices.size() / 3 * 3);
      for (uint32_t& i : indices)  // (out-of-range indices would read past the buffer)
        if (i >= m.vertex_count) i = 0;
      m.vertices = [g.device newBufferWithBytes:positions.data() length:positions.size() * 4
                                        options:MTLResourceStorageModeShared];
      m.indices = [g.device newBufferWithBytes:indices.data() length:size_t(m.index_count) * 4
                                       options:MTLResourceStorageModeShared];
      if (!m.vertices || !m.indices) m.failed = true;
      if (material && material->texture) {
        m.uvs = [g.device newBufferWithBytes:uvs.data() length:uvs.size() * 4 options:MTLResourceStorageModeShared];
        m.texture = (__bridge id<MTLTexture>)material->texture;
        m.alpha_ref = material->alpha_ref;
        m.cutout = material->cutout;
        m.glass = material->glass;
        if (!m.uvs || !m.texture) m.failed = true;
      }
      float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
      for (size_t i = 0; i < positions.size(); i++) lo[i % 3] = std::min(lo[i % 3], positions[i]), hi[i % 3] = std::max(hi[i % 3], positions[i]);
      float r2 = 0;
      for (int k = 0; k < 3; k++) m.center[k] = (lo[k] + hi[k]) * 0.5f, r2 += (hi[k] - lo[k]) * (hi[k] - lo[k]) * 0.25f;
      m.radius = std::sqrt(r2);
    }
  }
  if (m.failed) return;
  m.last_frame = g.frame;
  if (!m.blas && g.pending_set.insert(key).second) g.pending.push_back(key);
  Instance inst{&m, g.next_caster, {}, {}, 0, g.frame};
  for (int c = 0; c < 4; c++)  // column c: row c of the row-vector matrix
    for (int r = 0; r < 3; r++) inst.m[c * 3 + r] = w[c * 4 + r];
  float scale = 0;
  for (int r = 0; r < 3; r++) {
    inst.center[r] = m.center[0] * w[r] + m.center[1] * w[4 + r] + m.center[2] * w[8 + r] + w[12 + r];
    scale = std::max(scale, std::sqrt(w[r * 4] * w[r * 4] + w[r * 4 + 1] * w[r * 4 + 1] + w[r * 4 + 2] * w[r * 4 + 2]));
  }
  inst.radius = m.radius * scale;
  m.drawn = g.frame;
  if (g.instances.emplace(h, inst).second) m.placements++;
}

void SetCaster(bool caster) {
  std::lock_guard lock(g.mutex);
  g.next_caster = caster;
}

void AddDynamic(uint64_t key, const float w[16], const Material* material, const std::vector<float>& positions,
                const std::vector<uint32_t>& indices, const std::vector<float>* uvs) {
  if (!Capturing() || positions.size() < 9 || indices.size() < 3) return;
  std::lock_guard lock(g.mutex);
  DynMesh& dm = g.dynamic[key];
  if (dm.frame == g.frame) return;
  Mesh& m = dm.mesh;
  const uint32_t vcount = uint32_t(positions.size() / 3), icount = uint32_t(indices.size() / 3 * 3);
  if (m.failed) return;
  if (dm.built && (m.vertex_count != vcount || m.index_count != icount)) {  // another mesh under the key
    if (m.blas) g.graveyard.push_back({g.frame, m.blas});
    dm = DynMesh{};
  }
  if (!m.indices) {
    std::vector<uint32_t> idx(indices.begin(), indices.begin() + icount);
    for (uint32_t& i : idx)
      if (i >= vcount) i = 0;
    m.vertex_count = vcount, m.index_count = icount;
    m.indices = [g.device newBufferWithBytes:idx.data() length:size_t(icount) * 4 options:MTLResourceStorageModeShared];
    for (auto& v : dm.vertices)
      v = [g.device newBufferWithLength:positions.size() * 4 options:MTLResourceStorageModeShared];
    if (material && material->texture && uvs && uvs->size() == size_t(vcount) * 2) {
      m.uvs = [g.device newBufferWithBytes:uvs->data() length:uvs->size() * 4 options:MTLResourceStorageModeShared];
      m.texture = (__bridge id<MTLTexture>)material->texture;
      m.alpha_ref = material->alpha_ref;
      m.cutout = material->cutout;
      m.glass = material->glass;
    }
    if (!m.indices || !dm.vertices[0] || !dm.vertices[1] || !dm.vertices[2]) {
      m.failed = true;
      return;
    }
  }
  dm.positions = positions;
  for (int c = 0; c < 4; c++)
    for (int r = 0; r < 3; r++) dm.m[c * 3 + r] = w[c * 4 + r];
  dm.frame = g.frame;
  dm.caster = g.next_caster;
  m.last_frame = g.frame;
  g.dynamic_frame.push_back(&dm);
}

namespace {

struct Params {  // as the shaders'
  float inv_vp[16], prev_vp[16];
  float sun[4], eye[4];
  uint32_t size[2], frame, rays, history, debug;
  uint32_t full[2], phase, scale;
};

// The frame's structures, then the visibility (accumulated, filtered) into g.filtered. Nil: nothing
// done.
// New meshes' structures (within the frame's budget), then the scene of this frame's instances,
// once a frame (the sun's and the lights' shadows share it). False: nothing to trace against.
// The camera from cam_vp (what clip space's (0, 0, 1, 0) comes from).
bool InverseViewProj(const float* m, float out[16], float eye[3]);
void SetCamEye() {
  float inv[16], eye[3];
  if (InverseViewProj(g.cam_vp, inv, eye)) std::memcpy(g.cam_eye, eye, sizeof(eye));
}

bool BuildScene(id<MTLCommandBuffer> cb, uint64_t frame) {
  if (g.scene_frame == frame) return g.scene_ok;
  g.scene_frame = frame;
  g.scene_ok = false;
  const uint32_t slot = uint32_t(frame % kSlots);
  g.scene_slot = slot;

  // New meshes' structures, within the frame's budget.
  if (!g.pending.empty()) {
    std::vector<std::pair<Mesh*, MTLPrimitiveAccelerationStructureDescriptor*>> builds;
    uint64_t tris = 0, scratch_size = 0;
    std::vector<uint64_t> offsets;
    size_t taken = 0;
    for (; taken < g.pending.size() && builds.size() < kBuildsPerFrame && tris < kBuildTrisPerFrame; taken++) {
      auto it = g.meshes.find(g.pending[taken]);
      g.pending_set.erase(g.pending[taken]);
      if (it == g.meshes.end() || it->second.blas || it->second.failed) continue;
      Mesh& m = it->second;
      MTLAccelerationStructureTriangleGeometryDescriptor* geo = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
      geo.vertexBuffer = m.vertices;
      geo.vertexStride = 12;
      geo.vertexFormat = MTLAttributeFormatFloat3;
      geo.indexBuffer = m.indices;
      geo.indexType = MTLIndexTypeUInt32;
      geo.triangleCount = m.index_count / 3;
      geo.opaque = !m.cutout && !m.glass;
      MTLPrimitiveAccelerationStructureDescriptor* desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
      desc.geometryDescriptors = @[ geo ];
      MTLAccelerationStructureSizes sizes = [g.device accelerationStructureSizesWithDescriptor:desc];
      m.blas = [g.device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
      if (!m.blas) { m.failed = true; continue; }
      offsets.push_back(scratch_size);
      scratch_size += (sizes.buildScratchBufferSize + 255) & ~uint64_t(255);
      builds.push_back({&m, desc});
      tris += m.index_count / 3;
    }
    g.pending.erase(g.pending.begin(), g.pending.begin() + taken);
    if (!builds.empty()) {
      if (!g.scratch || g.scratch.length < scratch_size)
        g.scratch = [g.device newBufferWithLength:std::max<uint64_t>(scratch_size, 64ull << 20) options:MTLResourceStorageModePrivate];
      id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoderWithDescriptor:TimedPass(slot, 0)];
      for (size_t i = 0; i < builds.size(); i++)
        [enc buildAccelerationStructure:builds[i].first->blas descriptor:builds[i].second scratchBuffer:g.scratch
                    scratchBufferOffset:offsets[i]];
      [enc endEncoding];
      g.built += builds.size(), g.built_tris += tris;
    }
  }

  // Moving meshes: this frame's positions into the slot's vertices, a first build or a refit.
  if (!g.dynamic_frame.empty()) {
    struct Op {
      DynMesh* dm;
      MTLPrimitiveAccelerationStructureDescriptor* desc;
      uint64_t offset;
      bool refit;
    };
    std::vector<Op> ops;
    uint64_t scratch = 0;
    for (DynMesh* dm : g.dynamic_frame) {
      Mesh& m = dm->mesh;
      id<MTLBuffer> vb = dm->vertices[slot];
      std::memcpy(vb.contents, dm->positions.data(), dm->positions.size() * 4);
      MTLAccelerationStructureTriangleGeometryDescriptor* geo = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
      geo.vertexBuffer = vb;
      geo.vertexStride = 12;
      geo.vertexFormat = MTLAttributeFormatFloat3;
      geo.indexBuffer = m.indices;
      geo.indexType = MTLIndexTypeUInt32;
      geo.triangleCount = m.index_count / 3;
      geo.opaque = NO;  // (the shaders skip hits right at the ray's start on it)
      MTLPrimitiveAccelerationStructureDescriptor* desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
      desc.geometryDescriptors = @[ geo ];
      desc.usage = MTLAccelerationStructureUsageRefit | MTLAccelerationStructureUsagePreferFastBuild;
      MTLAccelerationStructureSizes sizes = [g.device accelerationStructureSizesWithDescriptor:desc];
      const bool refit = dm->built && m.blas;
      if (!refit) {
        m.blas = [g.device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        if (!m.blas) continue;
      }
      ops.push_back({dm, desc, scratch, refit});
      scratch += ((refit ? sizes.refitScratchBufferSize : sizes.buildScratchBufferSize) + 255) & ~uint64_t(255);
    }
    if (!ops.empty()) {
      if (!g.dynamic_scratch || g.dynamic_scratch.length < scratch)
        g.dynamic_scratch = [g.device newBufferWithLength:std::max<uint64_t>(scratch * 2, 16ull << 20)
                                                  options:MTLResourceStorageModePrivate];
      id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoder];
      for (const Op& op : ops) {
        if (op.refit)
          [enc refitAccelerationStructure:op.dm->mesh.blas descriptor:op.desc destination:op.dm->mesh.blas
                            scratchBuffer:g.dynamic_scratch scratchBufferOffset:op.offset];
        else
          [enc buildAccelerationStructure:op.dm->mesh.blas descriptor:op.desc scratchBuffer:g.dynamic_scratch
                      scratchBufferOffset:op.offset];
        op.dm->built = true;
      }
      [enc endEncoding];
    }
  }

  // The scene: this frame's instances of built meshes.
  NSMutableArray<id<MTLAccelerationStructure>>* structures = [NSMutableArray array];
  std::unordered_map<Mesh*, uint32_t> index_of;
  auto& ib = g.instance_buffers[slot];
  if (!ib) ib = [g.device newBufferWithLength:kMaxInstances * sizeof(MTLAccelerationStructureInstanceDescriptor)
                                     options:MTLResourceStorageModeShared];
  auto* descs = static_cast<MTLAccelerationStructureInstanceDescriptor*>(ib.contents);
  auto& mb = g.material_buffers[slot];
  if (!mb) mb = [g.device newBufferWithLength:kMaxInstances * sizeof(GpuMaterial) options:MTLResourceStorageModeShared];
  auto* mats = static_cast<GpuMaterial*>(mb.contents);
  NSMutableArray<id<MTLResource>>* resources = [NSMutableArray array];
  std::unordered_set<Mesh*> cutouts;
  uint32_t count = 0;
  // The camera's frustum's side planes (row-vector clip = v * vp: w + x, w - x, w + y, w - y).
  float planes[4][4];
  {
    const float* m = g.cam_vp;
    for (int k = 0; k < 4; k++) {
      const int axis = k / 2;
      const float sgn = k & 1 ? -1.0f : 1.0f;
      float len = 0;
      for (int i = 0; i < 4; i++) planes[k][i] = m[i * 4 + 3] + sgn * m[i * 4 + axis];
      for (int i = 0; i < 3; i++) len += planes[k][i] * planes[k][i];
      len = std::sqrt(std::max(len, 1e-20f));
      for (int i = 0; i < 4; i++) planes[k][i] /= len;
    }
  }
  for (auto it = g.instances.begin(); it != g.instances.end();) {
    Instance& inst = it->second;
    const uint64_t age = g.frame - inst.seen;
    if (age > 2) {
      bool in_view = true;
      for (int k = 0; k < 4 && in_view; k++)
        in_view = planes[k][0] * inst.center[0] + planes[k][1] * inst.center[1] + planes[k][2] * inst.center[2] +
                      planes[k][3] > -inst.radius;
      // (an object drawn elsewhere this frame that has no other placement moved: a door that opened,
      // a prop knocked over; its old place goes at once, in view or not)
      const bool moved = inst.mesh->drawn == g.frame && inst.mesh->placements <= 2;
      // (near the camera the shadow cascades' draws bring what casts into the view every frame: an
      // object kept there unseen is stale, an interior left behind or a door that moved; the far
      // field, past the cascades, is kept: flying over the city)
      const float dx = inst.center[0] - g.cam_eye[0], dy = inst.center[1] - g.cam_eye[1], dz = inst.center[2] - g.cam_eye[2];
      const bool near = dx * dx + dy * dy + dz * dz < (150.0f + inst.radius) * (150.0f + inst.radius);
      if (in_view || moved || near || age > kKeepFrames) {
        inst.mesh->placements--;
        it = g.instances.erase(it);
        continue;
      }
    }
    ++it;
    if (!inst.mesh->blas || count >= kMaxInstances) continue;
    inst.mesh->last_frame = g.frame;
    auto [slot_it, fresh] = index_of.try_emplace(inst.mesh, uint32_t(structures.count));
    if (fresh) [structures addObject:inst.mesh->blas];
    Mesh* mesh = inst.mesh;
    GpuMaterial& mat = mats[count];
    std::memset(&mat, 0, sizeof(mat));
    if (mesh->texture) {
      mat.idx = mesh->indices.gpuAddress, mat.uv = mesh->uvs.gpuAddress, mat.vtx = mesh->vertices.gpuAddress;
      mat.tex = mesh->texture.gpuResourceID;
      mat.ref = mesh->alpha_ref;
      mat.flags = (mesh->cutout && !REXCVAR_GET(mgsv_rt_cutout_solid) ? 1 : 0) | (mesh->glass ? 8 : 0) | 4;
      if (cutouts.insert(mesh).second) {
        [resources addObject:mesh->indices];
        [resources addObject:mesh->uvs];
        [resources addObject:mesh->vertices];
        [resources addObject:mesh->texture];
      }
    }
    MTLAccelerationStructureInstanceDescriptor& d = descs[count++];
    std::memset(&d, 0, sizeof(d));
    std::memcpy(&d.transformationMatrix, inst.m, sizeof(inst.m));
    d.options = mesh->cutout || mesh->glass ? MTLAccelerationStructureInstanceOptionNonOpaque
                                            : MTLAccelerationStructureInstanceOptionOpaque;
    // (bit 0: casts shadows; bit 1: solid, not a cut-out or glass: the hardware's opaque fast path)
    d.mask = (inst.caster ? 0xFF : 0xFE) & (mesh->cutout || mesh->glass ? 0xFD : 0xFF);
    d.accelerationStructureIndex = slot_it->second;
  }
  for (DynMesh* dm : g.dynamic_frame) {
    Mesh* mesh = &dm->mesh;
    if (!dm->built || !mesh->blas || count >= kMaxInstances) continue;
    auto [slot_it, fresh] = index_of.try_emplace(mesh, uint32_t(structures.count));
    if (fresh) [structures addObject:mesh->blas];
    GpuMaterial& mat = mats[count];
    std::memset(&mat, 0, sizeof(mat));
    if (mesh->texture) {
      mat.idx = mesh->indices.gpuAddress, mat.uv = mesh->uvs.gpuAddress, mat.vtx = dm->vertices[slot].gpuAddress;
      mat.tex = mesh->texture.gpuResourceID;
      mat.ref = mesh->alpha_ref;
      mat.flags = (mesh->cutout ? 1 : 0) | (mesh->glass ? 8 : 0) | 4;
      [resources addObject:mesh->indices];
      [resources addObject:mesh->uvs];
      [resources addObject:dm->vertices[slot]];
      [resources addObject:mesh->texture];
    }
    MTLAccelerationStructureInstanceDescriptor& d = descs[count++];
    std::memset(&d, 0, sizeof(d));
    mat.flags |= 2;
    std::memcpy(&d.transformationMatrix, dm->m, sizeof(dm->m));
    d.options = MTLAccelerationStructureInstanceOptionNonOpaque;
    d.mask = (dm->caster ? 0xFF : 0xFE) & (mesh->cutout || mesh->glass ? 0xFD : 0xFF);
    d.accelerationStructureIndex = slot_it->second;
  }
  if (!count) return false;
  MTLInstanceAccelerationStructureDescriptor* sd = [MTLInstanceAccelerationStructureDescriptor descriptor];
  sd.instancedAccelerationStructures = structures;
  sd.instanceCount = count;
  sd.instanceDescriptorBuffer = ib;
  MTLAccelerationStructureSizes ss = [g.device accelerationStructureSizesWithDescriptor:sd];
  if (!g.scenes[slot] || g.scene_sizes[slot] < ss.accelerationStructureSize) {
    g.scene_sizes[slot] = ss.accelerationStructureSize + (ss.accelerationStructureSize >> 2);
    g.scenes[slot] = [g.device newAccelerationStructureWithSize:g.scene_sizes[slot]];
  }
  if (!g.scratch || g.scratch.length < ss.buildScratchBufferSize)
    g.scratch = [g.device newBufferWithLength:std::max<uint64_t>(ss.buildScratchBufferSize, 64ull << 20)
                                      options:MTLResourceStorageModePrivate];
  {
    id<MTLAccelerationStructureCommandEncoder> enc = [cb accelerationStructureCommandEncoderWithDescriptor:TimedPass(slot, 2)];
    [enc buildAccelerationStructure:g.scenes[slot] descriptor:sd scratchBuffer:g.scratch scratchBufferOffset:0];
    [enc endEncoding];
  }

  g.scene_structures = structures;
  g.scene_resources = resources;
  static const bool frame_log = std::getenv("MGSV_RT_FRAMELOG") != nullptr;
  if (frame_log)
    REXLOG_INFO("[rt] frame {}: scene {} instances ({} static kept, {} moving), {} structures, slot {}, size {} KB", frame, count,
                g.instances.size(), g.dynamic_frame.size(), structures.count, slot, ss.accelerationStructureSize >> 10);
  g.scene_count = count;
  g.scene_ok = true;
  return true;
}

id<MTLCommandBuffer> Trace(plume::RenderCommandList* list, const ShadowInputs& in, Params& p) {
  if (!in.target || !in.depth || !in.width || !in.height) return nil;
  id<MTLTexture> depth = (__bridge id<MTLTexture>)in.depth->getNativeHandle();
  if (!depth) return nil;
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)list->beginExternalEncoding();
  if (!cb) return nil;
  const uint32_t slot = uint32_t(in.frame % kSlots);
  std::memcpy(g.cam_vp, in.view_proj, sizeof(g.cam_vp));
  SetCamEye();
  {  // a failed command buffer drops the frame's work, shadows and all: logged
    const uint64_t f = in.frame;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
      if (done.status == MTLCommandBufferStatusError) {
        static std::atomic<int> n{0};
        if (n++ < 30)
          REXLOG_ERROR("[rt] frame {}: command buffer failed: {}", f,
                       done.error ? done.error.localizedDescription.UTF8String : "?");
      }
    }];
  }
  if (!BuildScene(cb, in.frame)) return nil;
  NSArray<id<MTLAccelerationStructure>>* structures = g.scene_structures;
  const uint32_t count = g.scene_count;

  // Visibility, accumulated and filtered, at the target's size.
  // Traced at full resolution (mgsv_rt_shadow_half: half, a different pixel of each 2x2 a frame).
  const uint32_t sc = REXCVAR_GET(mgsv_rt_shadow_half) ? 2 : 1;
  const uint32_t hw = (in.width + sc - 1) / sc, hh = (in.height + sc - 1) / sc;
  if (g.tex_w != hw || g.tex_h != hh) {
    g.raw = MakeTexture(MTLPixelFormatRGBA32Float, hw, hh);
    g.history[0] = MakeTexture(MTLPixelFormatRGBA32Float, hw, hh);
    g.history[1] = MakeTexture(MTLPixelFormatRGBA32Float, hw, hh);
    g.filtered = MakeTexture(MTLPixelFormatRGBA16Float, hw, hh);
    g.sun_tint = MakeTexture(MTLPixelFormatRGBA16Float, hw, hh);
    g.tex_w = hw, g.tex_h = hh;
  }
  g.depth = depth;
  if (!g.depth_keep || g.depth_keep.width != depth.width || g.depth_keep.height != depth.height ||
      g.depth_keep.pixelFormat != depth.pixelFormat) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depth.pixelFormat width:depth.width
                                                                                height:depth.height mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    g.depth_keep = [g.device newTextureWithDescriptor:d];
  }
  if (g.depth_keep) {
    CopyTexture(cb, depth, g.depth_keep);
    g.depth_keep_frame = in.frame;
  }
  p = {};
  // Inverse of the view-projection (row vectors), by cofactors.
  {
    const float* m = in.view_proj;
    float inv[16];
    inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
    inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
    inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
    inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
    inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
    inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
    inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
    inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
    inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
    inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
    inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
    inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
    inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
    inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
    inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
    inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
    const float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (!(std::fabs(det) > 1e-20f)) return nil;
    // Metal's float4x4 is column-major and `v * M` multiplies by columns: the row-vector matrix
    // goes in transposed (its rows become the columns).
    for (int r = 0; r < 4; r++)
      for (int c = 0; c < 4; c++) p.inv_vp[c * 4 + r] = inv[r * 4 + c] / det;
    for (int r = 0; r < 4; r++)
      for (int c = 0; c < 4; c++) p.prev_vp[c * 4 + r] = in.prev_view_proj[r * 4 + c];
    // The camera: what clip space's (0, 0, 1, 0) comes from (perspective: the eye).
    if (std::fabs(inv[11]) > 1e-12f) {
      p.eye[0] = inv[8] / inv[11], p.eye[1] = inv[9] / inv[11], p.eye[2] = inv[10] / inv[11];
    } else {
      p.eye[0] = in.eye[0], p.eye[1] = in.eye[1], p.eye[2] = in.eye[2];
    }
  }
  const float len = std::sqrt(in.sun_dir[0] * in.sun_dir[0] + in.sun_dir[1] * in.sun_dir[1] + in.sun_dir[2] * in.sun_dir[2]);
  if (!(len > 1e-6f)) return nil;
  p.sun[0] = in.sun_dir[0] / len, p.sun[1] = in.sun_dir[1] / len, p.sun[2] = in.sun_dir[2] / len;
  p.sun[3] = float(std::tan(REXCVAR_GET(mgsv_rt_sun_radius) * M_PI / 180.0));
  p.size[0] = hw, p.size[1] = hh;
  p.full[0] = in.width, p.full[1] = in.height;
  p.phase = sc == 2 ? (const uint32_t[]){0, 3, 1, 2}[in.frame % 4] : 0;
  p.scale = sc;
  p.frame = uint32_t(in.frame);
  p.rays = uint32_t(std::clamp(REXCVAR_GET(mgsv_rt_shadow_rays), 1, 16));
  p.history = in.history ? 1 : 0;
  p.debug = uint32_t(REXCVAR_GET(mgsv_rt_debug));

  id<MTLTexture> prev = g.history[g.history_index], next = g.history[g.history_index ^ 1];
  g.history_index ^= 1;
  {
    MTLComputePassDescriptor* cd = [MTLComputePassDescriptor computePassDescriptor];
    if (g.timers[slot]) {
      cd.sampleBufferAttachments[0].sampleBuffer = g.timers[slot];
      cd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 4;
      cd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 5;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:cd];
    [enc setComputePipelineState:g.visibility];
    [enc setTexture:depth atIndex:0];
    [enc setTexture:g.sun_tint atIndex:1];
    [enc setTexture:g.raw atIndex:2];
    [enc setAccelerationStructure:g.scenes[slot] atBufferIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    for (id<MTLAccelerationStructure> s in structures) [enc useResource:s usage:MTLResourceUsageRead];
    [enc setBuffer:g.material_buffers[slot] offset:0 atIndex:2];
    UseSceneResources(enc);
    MTLSize tg = MTLSizeMake(8, 8, 1), grid = MTLSizeMake(hw, hh, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc setComputePipelineState:g.temporal];
    [enc setTexture:g.raw atIndex:1];
    [enc setTexture:prev atIndex:2];
    [enc setTexture:next atIndex:3];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc setComputePipelineState:g.filter];
    [enc setTexture:next atIndex:0];
    [enc setTexture:g.filtered atIndex:1];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
  }
  if (id<MTLCounterSampleBuffer> timer = g.timers[slot]) {
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      NSData* data = [timer resolveCounterRange:NSMakeRange(0, 6)];
      if (!data || data.length < 6 * sizeof(MTLCounterResultTimestamp)) return;
      const auto* t = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
      auto span = [&](int i) {
        const uint64_t a = t[i].timestamp, b = t[i + 1].timestamp;
        return a && b && b > a && a != MTLCounterErrorValue && b != MTLCounterErrorValue ? double(b - a) : 0.0;
      };
      std::lock_guard tl(g.timing_mutex);
      g.gpu_ns[0] += span(0), g.gpu_ns[1] += span(2), g.gpu_ns[2] += span(4);
      g.gpu_frames++;
    }];
  }
  return cb;
}

}  // namespace

namespace {
// A compute pass timed into pass_timers[which] (the log's GPU ms).
id<MTLComputeCommandEncoder> TimedCompute(id<MTLCommandBuffer> cb, int which, uint64_t frame) {
  id<MTLCounterSampleBuffer> timer = g.pass_timers[which][frame % kSlots];
  MTLComputePassDescriptor* cd = [MTLComputePassDescriptor computePassDescriptor];
  if (timer) {
    cd.sampleBufferAttachments[0].sampleBuffer = timer;
    cd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 0;
    cd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 1;
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      NSData* data = [timer resolveCounterRange:NSMakeRange(0, 2)];
      if (!data || data.length < 2 * sizeof(MTLCounterResultTimestamp)) return;
      const auto* t = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
      if (!t[0].timestamp || t[1].timestamp <= t[0].timestamp || t[1].timestamp == MTLCounterErrorValue) return;
      std::lock_guard tl(g.timing_mutex);
      g.gpu_ns[4 + which] += double(t[1].timestamp - t[0].timestamp);
    }];
  }
  return [cb computeCommandEncoderWithDescriptor:cd];
}
// The target's alpha back as it was before the lights (they wrote their visibility into it).
void EndLightsLocked(id<MTLCommandBuffer> cb) {
  id<MTLTexture> target = g.light_saved_from;
  g.light_saved_from = nil;
  if (!target) return;
  id<MTLRenderPipelineState> restore = TargetPipeline(Pass::kRestoreAlpha, target.pixelFormat, 8);
  if (!restore) return;
  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = target;
  rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
  [re setRenderPipelineState:restore];
  MTLViewport vp = {0, 0, double(target.width), double(target.height), 0, 1};
  [re setViewport:vp];
  [re setFragmentTexture:g.light_saved atIndex:0];
  [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [re endEncoding];
}

// Inverse of a row-vector view-projection, transposed into Metal's column-major float4x4, and the
// camera (what clip space's (0, 0, 1, 0) comes from). False: singular.
bool InverseViewProj(const float* m, float out[16], float eye[3]) {
  float inv[16];
  inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
  inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
  inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
  inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];
  inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
  inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
  inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
  inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];
  inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
  inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
  inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
  inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];
  inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
  inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
  inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
  inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];
  const float det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
  if (!(std::fabs(det) > 1e-20f) || !(std::fabs(inv[11]) > 1e-12f)) return false;
  for (int r = 0; r < 4; r++)
    for (int c = 0; c < 4; c++) out[c * 4 + r] = inv[r * 4 + c] / det;
  eye[0] = inv[8] / inv[11], eye[1] = inv[9] / inv[11], eye[2] = inv[10] / inv[11];
  return true;
}
}  // namespace

bool ApplySunShadows(plume::RenderCommandList* list, const ShadowInputs& in) {
  if (!Available()) return false;
  std::lock_guard lock(g.mutex);
  id<MTLTexture> target = in.target ? (__bridge id<MTLTexture>)in.target->getNativeHandle() : nil;
  Params p;
  id<MTLCommandBuffer> cb = target ? Trace(list, in, p) : nil;
  if (!cb) return false;
  id<MTLRenderPipelineState> pipeline = TargetPipeline(Pass::kMultiply, target.pixelFormat, in.write_mask);
  if (!pipeline) return false;
  DrawToTarget(cb, target, pipeline, in.width, in.height, &p, sizeof(p), false);
  return true;
}

bool BeginSunShadows(plume::RenderCommandList* list, const ShadowInputs& in) {
  if (!Available()) return false;
  std::lock_guard lock(g.mutex);
  g.pending_target = nil;
  id<MTLTexture> target = in.target ? (__bridge id<MTLTexture>)in.target->getNativeHandle() : nil;
  if (!target || target.sampleCount != 1 || !TargetPipeline(Pass::kCombine, target.pixelFormat, in.write_mask)) return false;
  Params p;
  id<MTLCommandBuffer> cb = Trace(list, in, p);
  if (!cb) return false;
  if (!g.before || g.before.width != target.width || g.before.height != target.height ||
      g.before.pixelFormat != target.pixelFormat) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:target.pixelFormat
                                                                                 width:target.width
                                                                                height:target.height
                                                                             mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    g.before = [g.device newTextureWithDescriptor:d];
    g.after = [g.device newTextureWithDescriptor:d];
    if (!g.before || !g.after) return false;
  }
  CopyTexture(cb, target, g.before);
  g.before_frame = in.frame;  // (its red and green: the specular the reflections use)
  g.pending_target = target;
  g.pending_mask = in.write_mask;
  g.pending_params.assign(reinterpret_cast<const uint8_t*>(&p), reinterpret_cast<const uint8_t*>(&p) + sizeof(p));
  return true;
}

void FinishSunShadows(plume::RenderCommandList* list) {
  std::lock_guard lock(g.mutex);
  id<MTLTexture> target = g.pending_target;
  g.pending_target = nil;
  if (!target) return;
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)list->beginExternalEncoding();
  if (!cb) return;
  CopyTexture(cb, target, g.after);
  const auto* p = reinterpret_cast<const Params*>(g.pending_params.data());
  // MGSV_RT_DUMP=<dir> (diagnostic): <dir>/rt_dump_request -> this frame's ray-traced visibility,
  // its surroundings' darkest and the cascades' factor (alpha after / before) as PGM images.
  static const char* dump_dir = std::getenv("MGSV_RT_DUMP");
  if (dump_dir && std::filesystem::exists(std::string(dump_dir) + "/rt_dump_request")) {
    std::filesystem::remove(std::string(dump_dir) + "/rt_dump_request");
    const uint32_t w = p->full[0], h = p->full[1];
    const NSUInteger bpp = target.pixelFormat == MTLPixelFormatRGBA8Unorm || target.pixelFormat == MTLPixelFormatBGRA8Unorm ? 4 : 0;
    REXLOG_INFO("[rt] dump {}x{} target format {} sun ({:.3f},{:.3f},{:.3f}) eye ({:.1f},{:.1f},{:.1f})", w, h,
                uint32_t(target.pixelFormat), p->sun[0], p->sun[1], p->sun[2], p->eye[0], p->eye[1], p->eye[2]);
    const uint32_t vw = uint32_t(g.filtered.width), vh = uint32_t(g.filtered.height);
    id<MTLBuffer> vis = [g.device newBufferWithLength:size_t(vw) * vh * 8 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = bpp ? [g.device newBufferWithLength:size_t(w) * h * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> ab = bpp ? [g.device newBufferWithLength:size_t(w) * h * 4 options:MTLResourceStorageModeShared] : nil;
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:g.filtered sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(vw, vh, 1)
              toBuffer:vis destinationOffset:0 destinationBytesPerRow:vw * 8 destinationBytesPerImage:size_t(vw) * vh * 8];
    if (bpp) {
      [b copyFromTexture:g.before sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                toBuffer:bb destinationOffset:0 destinationBytesPerRow:w * 4 destinationBytesPerImage:size_t(w) * h * 4];
      [b copyFromTexture:g.after sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                toBuffer:ab destinationOffset:0 destinationBytesPerRow:w * 4 destinationBytesPerImage:size_t(w) * h * 4];
    }
    [b endEncoding];
    std::string dir = dump_dir;
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
      auto write = [&](const char* name, auto value) {
        FILE* f = std::fopen((dir + "/" + name).c_str(), "wb");
        if (!f) return;
        std::fprintf(f, "P5\n%u %u\n255\n", w, h);
        std::vector<uint8_t> row(w);
        for (uint32_t y = 0; y < h; y++) {
          for (uint32_t x = 0; x < w; x++) row[x] = uint8_t(std::clamp(value(size_t(y) * w + x), 0.0f, 1.0f) * 255.0f + 0.5f);
          std::fwrite(row.data(), 1, w, f);
        }
        std::fclose(f);
      };
      const auto* v = static_cast<const __fp16*>(vis.contents);
      const size_t ds = std::max<size_t>(1, w / vw);  // (the visibility's scale)
      auto at = [&](size_t i) { return (std::min<size_t>(i / w / ds, vh - 1) * vw + std::min<size_t>(i % w / ds, vw - 1)) * 4; };
      write("rt_vis.pgm", [&](size_t i) { return float(v[at(i)]); });
      write("rt_near.pgm", [&](size_t i) { return float(v[at(i) + 1]); });
      if (bb) {
        const auto* x = static_cast<const uint8_t*>(bb.contents);
        const auto* y = static_cast<const uint8_t*>(ab.contents);
        write("rt_cascades.pgm", [&](size_t i) { return x[i * 4 + 3] ? float(y[i * 4 + 3]) / float(x[i * 4 + 3]) : 1.0f; });
        write("rt_before.pgm", [&](size_t i) { return float(x[i * 4 + 3]) / 255.0f; });
        write("rt_before_r.pgm", [&](size_t i) { return float(x[i * 4 + 0]) / 255.0f; });
        write("rt_before_g.pgm", [&](size_t i) { return float(x[i * 4 + 1]) / 255.0f; });
        write("rt_before_b.pgm", [&](size_t i) { return float(x[i * 4 + 2]) / 255.0f; });
      }
    }];
  }
  DrawToTarget(cb, target, TargetPipeline(Pass::kCombine, target.pixelFormat, g.pending_mask), p->full[0], p->full[1],
               p, sizeof(Params), true);
}

void KeepDepth(plume::RenderCommandList* list, plume::RenderTexture* scene_depth, uint64_t frame) {
  if (!Available() || !scene_depth) return;
  std::lock_guard lock(g.mutex);
  if (g.depth_keep_frame == frame) return;  // (the sun's shadow pass kept it)
  id<MTLTexture> depth = (__bridge id<MTLTexture>)scene_depth->getNativeHandle();
  if (!depth || depth.sampleCount != 1) return;
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)list->beginExternalEncoding();
  if (!cb) return;
  if (!g.depth_keep || g.depth_keep.width != depth.width || g.depth_keep.height != depth.height ||
      g.depth_keep.pixelFormat != depth.pixelFormat) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:depth.pixelFormat width:depth.width
                                                                                height:depth.height mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    g.depth_keep = [g.device newTextureWithDescriptor:d];
  }
  if (g.depth_keep) {
    CopyTexture(cb, depth, g.depth_keep);
    g.depth_keep_frame = frame;
  }
}

bool AmbientOcclusion(plume::RenderCommandList* list, const AoInputs& in) {
  if (!Available() || !REXCVAR_GET(mgsv_rt_ao) || !in.target || !in.depth || !in.width || !in.height) return false;
  std::lock_guard lock(g.mutex);
  if (g.ao_frame == in.frame) return false;
  id<MTLTexture> target = (__bridge id<MTLTexture>)in.target->getNativeHandle();
  id<MTLTexture> depth = (__bridge id<MTLTexture>)in.depth->getNativeHandle();
  if (!target || !depth || target.sampleCount != 1) return false;
  id<MTLRenderPipelineState> write = TargetPipeline(Pass::kAoWrite, target.pixelFormat, 1);
  if (!write) return false;
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)list->beginExternalEncoding();
  if (!cb) return false;
  if (g.scene_frame != in.frame) std::memcpy(g.cam_vp, in.view_proj, sizeof(g.cam_vp)), SetCamEye();
  if (!BuildScene(cb, in.frame)) return false;
  g.ao_frame = in.frame;
  const uint32_t w = in.width, h = in.height;
  if (!g.ao_out || g.ao_out.width != w || g.ao_out.height != h) {
    g.ao_raw = MakeTexture(MTLPixelFormatRG32Float, w, h);
    g.ao_history[0] = MakeTexture(MTLPixelFormatRGBA32Float, w, h);
    g.ao_history[1] = MakeTexture(MTLPixelFormatRGBA32Float, w, h);
    g.ao_out = MakeTexture(MTLPixelFormatR16Float, w, h);
  }
  struct {
    float inv_vp[16], prev_vp[16];
    float eye[4];
    uint32_t size[2], full[2], frame, rays, history;
    float strength;
  } p = {};
  float eye[3];
  if (!InverseViewProj(in.view_proj, p.inv_vp, eye)) return false;
  for (int r = 0; r < 4; r++)
    for (int c = 0; c < 4; c++) p.prev_vp[c * 4 + r] = in.prev_view_proj[r * 4 + c];
  p.eye[0] = eye[0], p.eye[1] = eye[1], p.eye[2] = eye[2];
  p.eye[3] = float(std::clamp(REXCVAR_GET(mgsv_rt_ao_radius), 0.1, 20.0));
  p.size[0] = w, p.size[1] = h;
  p.full[0] = uint32_t(depth.width), p.full[1] = uint32_t(depth.height);
  if (in.depth_width && in.depth_height) p.full[0] = in.depth_width, p.full[1] = in.depth_height;
  p.frame = uint32_t(in.frame);
  p.rays = uint32_t(std::clamp(REXCVAR_GET(mgsv_rt_ao_rays), 1, 16));
  p.history = in.history ? 1 : 0;
  p.strength = float(std::clamp(REXCVAR_GET(mgsv_rt_ao_strength), 0.0, 1.0));
  id<MTLTexture> prev = g.ao_history[g.ao_index], next = g.ao_history[g.ao_index ^ 1];
  g.ao_index ^= 1;
  {
    id<MTLComputeCommandEncoder> enc = TimedCompute(cb, 0, in.frame);
    MTLSize tg = MTLSizeMake(8, 8, 1), grid = MTLSizeMake(w, h, 1);
    [enc setComputePipelineState:g.ao_trace];
    [enc setTexture:depth atIndex:0];
    [enc setTexture:g.ao_raw atIndex:1];
    [enc setAccelerationStructure:g.scenes[g.scene_slot] atBufferIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    for (id<MTLAccelerationStructure> s in g.scene_structures) [enc useResource:s usage:MTLResourceUsageRead];
    [enc setBuffer:g.material_buffers[g.scene_slot] offset:0 atIndex:2];
    UseSceneResources(enc);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc setComputePipelineState:g.ao_temporal];
    [enc setTexture:g.ao_raw atIndex:1];
    [enc setTexture:prev atIndex:2];
    [enc setTexture:next atIndex:3];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc setComputePipelineState:g.ao_filter];
    [enc setTexture:next atIndex:0];
    [enc setTexture:g.ao_out atIndex:1];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc endEncoding];
  }
  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = target;
  rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
  [re setRenderPipelineState:write];
  MTLViewport vp = {0, 0, double(w), double(h), 0, 1};
  [re setViewport:vp];
  [re setFragmentTexture:g.ao_out atIndex:0];
  [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [re endEncoding];
  return true;
}

void AddLight(const float pos[3], float range, const float color[3], int type, const float dir[3], float cone_cos) {
  if (!Available() || !(range > 0.1f && range < 300.0f)) return;
  std::lock_guard lock(g.mutex);
  if (g.frame_lights.size() >= 512 * 16) return;
  const float v[16] = {pos[0], pos[1], pos[2], range, color[0], color[1], color[2], float(type),
                       dir[0], dir[1], dir[2], 0.0f, cone_cos, 0.0f, 0.0f, 0.0f};
  g.frame_lights.insert(g.frame_lights.end(), v, v + 16);
}

void KeepSpecular(plume::RenderCommandList* list, plume::RenderTexture* specular, uint64_t frame, const uint32_t rect[4],
                  const uint32_t at[2], uint32_t full_w, uint32_t full_h) {
  if (!Available() || !specular) return;
  std::lock_guard lock(g.mutex);
  id<MTLTexture> src = (__bridge id<MTLTexture>)specular->getNativeHandle();
  if (!src || src.sampleCount != 1) return;
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)list->beginExternalEncoding();
  if (!cb) return;
  // (the whole frame's size: the tiles come from targets of their own sizes)
  if (!g.spec_keep || g.spec_keep.width != full_w || g.spec_keep.height != full_h ||
      g.spec_keep.pixelFormat != src.pixelFormat) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:src.pixelFormat width:full_w
                                                                                height:full_h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    g.spec_keep = [g.device newTextureWithDescriptor:d];
    if (!g.spec_keep) return;
  }
  const uint32_t x = std::min<uint32_t>(rect[0], uint32_t(src.width)), y = std::min<uint32_t>(rect[1], uint32_t(src.height));
  const uint32_t w = std::min<uint32_t>(rect[2], uint32_t(src.width) - x), h = std::min<uint32_t>(rect[3], uint32_t(src.height) - y);
  const uint32_t dx = at[0], dy = at[1];
  if (dx + w > full_w || dy + h > full_h) return;
  if (!w || !h) return;
  id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
  [b copyFromTexture:src sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(x, y, 0) sourceSize:MTLSizeMake(w, h, 1)
           toTexture:g.spec_keep destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(dx, dy, 0)];
  [b endEncoding];
  g.spec_keep_frame = frame;
}

bool Indirect(plume::RenderCommandList* list, const IndirectInputs& in) {
  const bool gi_on = REXCVAR_GET(mgsv_rt_gi), refl_on = REXCVAR_GET(mgsv_rt_reflections);
  if (!Available() || (!gi_on && !refl_on) || !in.scene || !in.albedo || !in.depth || !in.width || !in.height) return false;
  std::lock_guard lock(g.mutex);
  if (g.ind_frame == in.frame) return false;
  id<MTLTexture> scene = (__bridge id<MTLTexture>)in.scene->getNativeHandle();
  id<MTLTexture> albedo = (__bridge id<MTLTexture>)in.albedo->getNativeHandle();
  id<MTLTexture> depth = g.depth_keep_frame == in.frame ? g.depth_keep : (__bridge id<MTLTexture>)in.depth->getNativeHandle();
  if (!scene || !albedo || !depth || scene.sampleCount != 1) return false;
  id<MTLRenderPipelineState> composite = TargetPipeline(Pass::kIndirect, scene.pixelFormat, 0xF);
  if (!composite) return false;
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)list->beginExternalEncoding();
  if (!cb) return false;
  if (g.scene_frame != in.frame) std::memcpy(g.cam_vp, in.view_proj, sizeof(g.cam_vp)), SetCamEye();
  if (!BuildScene(cb, in.frame)) return false;
  g.ind_frame = in.frame;
  static bool logged = false;
  if (!logged) {
    logged = true;
    REXLOG_INFO("[rt] indirect light and reflections: scene {}x{} format {}, albedo {}x{} format {}", scene.width,
                scene.height, uint32_t(scene.pixelFormat), albedo.width, albedo.height, uint32_t(albedo.pixelFormat));
  }
  // The scene at its own resolution, the rays at half the depth's.
  const uint32_t w = std::min<uint32_t>(in.width, uint32_t(scene.width)), h = std::min<uint32_t>(in.height, uint32_t(scene.height));
  const uint32_t dw = std::min<uint32_t>(in.depth_width ? in.depth_width : uint32_t(depth.width), uint32_t(depth.width));
  const uint32_t dh = std::min<uint32_t>(in.depth_height ? in.depth_height : uint32_t(depth.height), uint32_t(depth.height));
  const uint32_t hw = (dw + 1) / 2, hh = (dh + 1) / 2;
  if (!g.ind_copy || g.ind_copy.width != scene.width || g.ind_copy.height != scene.height ||
      g.ind_copy.pixelFormat != scene.pixelFormat) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:scene.pixelFormat width:scene.width
                                                                                height:scene.height mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    g.ind_copy = [g.device newTextureWithDescriptor:d];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    g.ind_out = [g.device newTextureWithDescriptor:d];
  }
  if (!g.gi_raw || g.gi_raw.width != hw || g.gi_raw.height != hh) {
    g.gi_raw = MakeTexture(MTLPixelFormatRGBA32Float, hw, hh);
    g.refl_raw = MakeTexture(MTLPixelFormatRGBA16Float, hw, hh);
    for (int i = 0; i < 2; i++) {
      g.gi_hist[i] = MakeTexture(MTLPixelFormatRGBA32Float, hw, hh);
      g.refl_hist[i] = MakeTexture(MTLPixelFormatRGBA16Float, hw, hh);
      g.gi_f[i] = MakeTexture(MTLPixelFormatRGBA32Float, hw, hh);
      g.refl_f[i] = MakeTexture(MTLPixelFormatRGBA16Float, hw, hh);
    }
  }
  if (!g.no_spec) g.no_spec = MakeTexture(MTLPixelFormatRGBA8Unorm, 1, 1);  // (zero: no reflections)
  // (the G-buffer's target 480 at the sun's shadow pass: the whole frame; else the tiles kept as the
  // G-buffer was resolved, rain, where there is no shadow pass)
  id<MTLTexture> spec = !refl_on                              ? g.no_spec
                       : g.before && g.before_frame == in.frame       ? g.before
                       : g.spec_keep && g.spec_keep_frame == in.frame ? g.spec_keep
                                                                      : g.no_spec;
  struct {
    float inv_vp[16], vp[16], prev_vp[16];
    float eye[4];
    uint32_t size[2], full[2], out[2], frame, history;
    float gi, reflections;
    uint32_t debug;
    float sun[4], sun_color[4], amb_up[4], amb_down[4];
    uint32_t lights, tinted, pad2[2];
  } p = {};
  float eye[3];
  if (!InverseViewProj(in.view_proj, p.inv_vp, eye)) return false;
  for (int r = 0; r < 4; r++)
    for (int c = 0; c < 4; c++) {
      p.vp[c * 4 + r] = in.view_proj[r * 4 + c];
      p.prev_vp[c * 4 + r] = in.prev_view_proj[r * 4 + c];
    }
  p.eye[0] = eye[0], p.eye[1] = eye[1], p.eye[2] = eye[2];
  p.eye[3] = float(std::clamp(REXCVAR_GET(mgsv_rt_gi_reach), 1.0, 200.0));
  p.size[0] = hw, p.size[1] = hh, p.full[0] = dw, p.full[1] = dh, p.out[0] = w, p.out[1] = h;
  p.frame = uint32_t(in.frame);
  p.history = in.history ? 1 : 0;
  p.gi = gi_on ? float(std::max(REXCVAR_GET(mgsv_rt_gi_strength), 0.0)) : 0.0f;
  p.reflections = refl_on ? float(std::max(REXCVAR_GET(mgsv_rt_reflection_strength), 0.0)) : 0.0f;
  p.debug = uint32_t(REXCVAR_GET(mgsv_rt_debug));
  p.lights = uint32_t(g.frame_lights.size() / 16);
  p.tinted = g.sun_tint && g.before_frame == in.frame ? 1 : 0;
  {
    const float l = std::sqrt(in.sun_dir[0] * in.sun_dir[0] + in.sun_dir[1] * in.sun_dir[1] + in.sun_dir[2] * in.sun_dir[2]);
    for (int k = 0; k < 3; k++) p.sun[k] = l > 1e-6f ? in.sun_dir[k] / l : (k == 2 ? 1.0f : 0.0f);
    p.sun[3] = float(std::tan(REXCVAR_GET(mgsv_rt_sun_radius) * M_PI / 180.0));
    for (int k = 0; k < 3; k++)
      p.sun_color[k] = in.lighting[k], p.amb_up[k] = in.lighting[4 + k], p.amb_down[k] = in.lighting[8 + k];
  }
  if (!g.calib) {
    g.calib = [g.device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    std::memset(g.calib.contents, 0, 64);
  }
  // The live depth (with the surfaces drawn after the sun's pass) when it matches the kept one's size.
  id<MTLTexture> live = (__bridge id<MTLTexture>)in.depth->getNativeHandle();
  if (!live || live.width != depth.width || live.height != depth.height || live == depth) live = depth;
  if (!g.forward_vis || g.forward_vis.width != dw || g.forward_vis.height != dh)
    g.forward_vis = MakeTexture(MTLPixelFormatR16Float, dw, dh);
  CopyTexture(cb, scene, g.ind_copy);
  id<MTLTexture> gprev = g.gi_hist[g.ind_index], gnext = g.gi_hist[g.ind_index ^ 1];
  id<MTLTexture> rprev = g.refl_hist[g.ind_index], rnext = g.refl_hist[g.ind_index ^ 1];
  g.ind_index ^= 1;
  {
    id<MTLComputeCommandEncoder> enc = TimedCompute(cb, 1, in.frame);
    MTLSize tg = MTLSizeMake(8, 8, 1), grid = MTLSizeMake(hw, hh, 1);
    [enc setComputePipelineState:g.ind_trace];
    [enc setTexture:depth atIndex:0];
    [enc setTexture:g.ind_copy atIndex:1];
    [enc setTexture:spec atIndex:2];
    [enc setTexture:g.gi_raw atIndex:3];
    [enc setTexture:g.refl_raw atIndex:4];
    [enc setAccelerationStructure:g.scenes[g.scene_slot] atBufferIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    for (id<MTLAccelerationStructure> st in g.scene_structures) [enc useResource:st usage:MTLResourceUsageRead];
    [enc setBuffer:g.material_buffers[g.scene_slot] offset:0 atIndex:2];
    [enc setBuffer:g.calib offset:0 atIndex:3];
    {  // this frame's lights (index 4), their count in the params
      auto& lb = g.light_buffers[in.frame % 3];
      const size_t bytes = std::max<size_t>(g.frame_lights.size() * 4, 64);
      if (!lb || lb.length < bytes) lb = [g.device newBufferWithLength:std::max<size_t>(bytes, 512 * 64) options:MTLResourceStorageModeShared];
      if (!g.frame_lights.empty()) std::memcpy(lb.contents, g.frame_lights.data(), g.frame_lights.size() * 4);
      [enc setBuffer:lb offset:0 atIndex:4];
    }
    UseSceneResources(enc);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc setComputePipelineState:g.calibrate];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc setComputePipelineState:g.forward_shadow];
    [enc setTexture:depth atIndex:0];
    [enc setTexture:live atIndex:1];
    [enc setTexture:g.forward_vis atIndex:2];
    [enc dispatchThreads:MTLSizeMake(dw, dh, 1) threadsPerThreadgroup:tg];
    [enc setTexture:depth atIndex:0];
    [enc setComputePipelineState:g.ind_temporal];
    [enc setTexture:g.gi_raw atIndex:1];
    [enc setTexture:g.refl_raw atIndex:2];
    [enc setTexture:gprev atIndex:3];
    [enc setTexture:rprev atIndex:4];
    [enc setTexture:gnext atIndex:5];
    [enc setTexture:rnext atIndex:6];
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    [enc setComputePipelineState:g.ind_filter];
    [enc setTexture:spec atIndex:2];
    for (int pass = 0; pass < 2; pass++) {
      const int step = pass ? 2 : 1;
      [enc setTexture:pass ? g.gi_f[0] : gnext atIndex:0];
      [enc setTexture:pass ? g.refl_f[0] : rnext atIndex:1];
      [enc setTexture:g.gi_f[pass] atIndex:3];
      [enc setTexture:g.refl_f[pass] atIndex:4];
      [enc setBytes:&step length:sizeof(step) atIndex:5];
      [enc dispatchThreads:grid threadsPerThreadgroup:tg];
    }
    [enc endEncoding];
  }
  {
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = g.ind_out;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:composite];
    MTLViewport vp = {0, 0, double(w), double(h), 0, 1};
    [re setViewport:vp];
    [re setFragmentTexture:g.ind_copy atIndex:0];
    [re setFragmentTexture:albedo atIndex:1];
    [re setFragmentTexture:spec atIndex:2];
    [re setFragmentTexture:g.gi_f[1] atIndex:3];
    [re setFragmentTexture:g.refl_f[1] atIndex:4];
    [re setFragmentTexture:depth atIndex:5];
    [re setFragmentTexture:g.forward_vis atIndex:6];
    [re setFragmentTexture:g.sun_tint && g.depth_keep_frame == in.frame && g.before_frame == in.frame ? g.sun_tint : g.no_spec
                    atIndex:7];
    [re setFragmentBytes:&p length:sizeof(p) atIndex:1];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re endEncoding];
  }
  {
    id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
    [b copyFromTexture:g.ind_out sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
             toTexture:scene destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [b endEncoding];
  }
  return true;
}

// Whether a light gets a shadow (the budget's bookkeeping included), and its rectangle: decided
// before the renderer touches the pass, so the many lights that get none do not break it.
bool AcceptLightLocked(const LightInputs& in) {
  g.accepted.valid = false;
  static const bool hl_log = std::getenv("MGSV_HEADLIGHT_LOG") != nullptr;
  auto why = [&](const char* reason) {
    if (hl_log && in.dual) REXLOG_INFO("[headlight] frame {}: not shadowed: {}", in.frame, reason);
    return false;
  };
  // (local lights: every light with mgsv_rt_light_shadows, else vehicles' headlights alone)
  if (!Available() || !(REXCVAR_GET(mgsv_rt_light_shadows) || (REXCVAR_GET(mgsv_rt_headlight_shadows) && in.dual)) ||
      !in.target || !in.depth || !in.width || !in.height)
    return false;
  g.lights_total++;
  const uint32_t max_lights = uint32_t(std::max(REXCVAR_GET(mgsv_rt_max_lights), 0));
  const float range = in.light[3];
  if (!(range > 0.1f && range < 200.0f)) return g.light_skips[1]++, why("range or strength");
  // (a faint fill light's shadow would not show: none)
  if (!(in.strength >= float(REXCVAR_GET(mgsv_rt_light_min_strength)))) return g.light_skips[1]++, why("range or strength");
  // The light's sphere on screen (its box's corners; one behind the camera: the whole screen).
  const float* m = in.view_proj;
  float x0 = 1, y0 = 1, x1 = -1, y1 = -1;
  bool whole = false;
  for (int c = 0; c < 8; c++) {
    const float v[3] = {in.light[0] + (c & 1 ? range : -range), in.light[1] + (c & 2 ? range : -range),
                        in.light[2] + (c & 4 ? range : -range)};
    float clip[4];
    for (int k = 0; k < 4; k++) clip[k] = v[0] * m[k] + v[1] * m[4 + k] + v[2] * m[8 + k] + m[12 + k];
    if (clip[3] < 0.05f) {
      whole = true;
      break;
    }
    const float nx = clip[0] / clip[3], ny = clip[1] / clip[3];
    x0 = std::min(x0, nx), x1 = std::max(x1, nx), y0 = std::min(y0, ny), y1 = std::max(y1, ny);
  }
  uint32_t ox = 0, oy = 0, ex = in.width, ey = in.height;
  if (!whole) {
    x0 = std::max(x0, -1.0f), x1 = std::min(x1, 1.0f), y0 = std::max(y0, -1.0f), y1 = std::min(y1, 1.0f);
    if (x0 >= x1 || y0 >= y1) return g.light_skips[2]++, why("off screen");  // off screen
    const int px0 = std::max(0, int((x0 * 0.5f + 0.5f) * in.width) - 3);
    const int px1 = std::min(int(in.width), int((x1 * 0.5f + 0.5f) * in.width) + 3);
    const int py0 = std::max(0, int((0.5f - y1 * 0.5f) * in.height) - 3);
    const int py1 = std::min(int(in.height), int((0.5f - y0 * 0.5f) * in.height) + 3);
    if (px1 - px0 < 16 || py1 - py0 < 16) return g.light_skips[3]++, why("small");
    ox = uint32_t(px0), oy = uint32_t(py0), ex = uint32_t(px1 - px0), ey = uint32_t(py1 - py0);
  }
  // The lights covering the most of the screen get them: this frame's at least as large as the
  // previous frame's max_lights-th largest (the draws come in no useful order).
  const float coverage = float(ex) * float(ey);
  // (vehicles' headlights first: always shadowed, a few pairs a frame, outside the budget below)
  const bool priority = in.dual && g.headlights_frame < 4;
  if (priority) g.headlights_frame++;
  if (!priority && !REXCVAR_GET(mgsv_rt_light_shadows)) return g.light_skips[0]++, why("cap");  // (headlights alone: 4)
  if (!priority) g.light_coverage.push_back(coverage);
  if (!priority && coverage < g.light_threshold) return g.light_skips[4]++, why("threshold");
  if (!priority && g.lights_frame >= max_lights) return g.light_skips[0]++, why("cap");
  // (the frame's budget: the shadowed lights' screen areas together at most a few screens)
  const float screen = float(in.width) * float(in.height);
  if (!priority && g.light_area + coverage > screen * float(REXCVAR_GET(mgsv_rt_light_area_budget)))
    return g.light_skips[0]++, why("cap");
  if (!priority) g.light_area += coverage;
  if (whole) g.light_skips[5]++;
  g.accepted = {true, in.frame, ox, oy, ex, ey, coverage, whole};
  return true;
}

bool AcceptLight(const LightInputs& in) {
  if (!Available()) return false;
  std::lock_guard lock(g.mutex);
  return AcceptLightLocked(in);
}

bool ShadowLight(plume::RenderCommandList* list, const LightInputs& in) {
  if (!Available() || !in.target || !in.depth || !in.width || !in.height) return false;
  std::lock_guard lock(g.mutex);
  if (!(g.accepted.valid && g.accepted.frame == in.frame) && !AcceptLightLocked(in)) return false;
  g.accepted.valid = false;
  const uint32_t ox = g.accepted.ox, oy = g.accepted.oy, ex = g.accepted.ex, ey = g.accepted.ey;
  const float coverage = g.accepted.coverage, range = in.light[3];
  const float screen = float(in.width) * float(in.height);
  id<MTLTexture> target = (__bridge id<MTLTexture>)in.target->getNativeHandle();
  id<MTLTexture> depth = (__bridge id<MTLTexture>)in.depth->getNativeHandle();
  if (!target || !depth || target.sampleCount != 1) return false;
  id<MTLRenderPipelineState> alpha =
      TargetPipeline(Pass::kLightAlpha, target.pixelFormat, REXCVAR_GET(mgsv_rt_debug) == 9 ? 0xF : 8);
  if (!alpha || !TargetPipeline(Pass::kRestoreAlpha, target.pixelFormat, 8)) return false;
  struct {
    float inv_vp[16];
    float light[4], eye[4];
    uint32_t size[2], origin[2], extent[2];
    uint32_t rays;
    float stop;
    float lamp_a[4], lamp_b[4];
    float spot[4];
  } p{};
  if (!InverseViewProj(in.view_proj, p.inv_vp, p.eye)) return false;
  p.spot[3] = -2.0f;
  if (in.type == 2 && in.cone_cos > -1.0f && in.cone_cos < 1.0f) {
    const float n = std::sqrt(in.dir[0] * in.dir[0] + in.dir[1] * in.dir[1] + in.dir[2] * in.dir[2]);
    if (n > 0.5f && n < 2.0f) {
      for (int k = 0; k < 3; k++) p.spot[k] = in.dir[k] / n;
      // (a margin: the lamps sit a little off its centre, and the filter reaches past the edge)
      p.spot[3] = std::max(in.cone_cos - 0.1f, -1.0f);
    }
  }
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)list->beginExternalEncoding();
  if (g.scene_frame != in.frame) std::memcpy(g.cam_vp, in.view_proj, sizeof(g.cam_vp)), SetCamEye();
  if (!cb || !BuildScene(cb, in.frame)) return false;
  if (!g.light_vis || g.light_vis.width != (in.width + 1) / 2 || g.light_vis.height != (in.height + 1) / 2)
    g.light_vis = MakeTexture(MTLPixelFormatRGBA16Float, (in.width + 1) / 2, (in.height + 1) / 2);
  // The target's alpha before the first light, for EndLights.
  if (g.light_saved_from != target) {
    if (g.light_saved_from) EndLightsLocked(cb);
    if (!g.light_saved || g.light_saved.width != target.width || g.light_saved.height != target.height ||
        g.light_saved.pixelFormat != target.pixelFormat) {
      MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:target.pixelFormat
                                                                                   width:target.width
                                                                                  height:target.height
                                                                               mipmapped:NO];
      d.usage = MTLTextureUsageShaderRead;
      d.storageMode = MTLStorageModePrivate;
      g.light_saved = [g.device newTextureWithDescriptor:d];
      if (!g.light_saved) return false;
    }
    CopyTexture(cb, target, g.light_saved);
    g.light_saved_from = target;
    static bool logged = false;
    if (!logged) {
      logged = true;
      REXLOG_INFO("[rt] local light shadows: light target {}x{} format {}", target.width, target.height,
                  uint32_t(target.pixelFormat));
    }
  }
  std::memcpy(p.light, in.light, sizeof(p.light));
  // The lamp's size (the penumbra) and how far short of it the rays stop, by kind: a headlight
  // (a long spot facing sideways: a small lamp, rays right up to it: long shadows from the base of
  // what stands in its beam), an uplight (a spot facing up, set in the ground: rays stop well short),
  // a streetlight or any other lamp (small: hard shadows).
  const float lamp = float(std::max(REXCVAR_GET(mgsv_rt_lamp_size), 0.0));
  const bool spot = in.type == 2;
  const bool headlight = in.dual || (spot && std::fabs(in.dir[2]) < 0.5f && range > 12.0f);
  const bool uplight = spot && in.dir[2] > 0.5f;
  p.eye[3] = headlight ? lamp * 0.4f : lamp;
  if (in.dual) {
    for (int k = 0; k < 3; k++) p.lamp_a[k] = in.lamp_a[k], p.lamp_b[k] = in.lamp_b[k];
    p.lamp_a[3] = p.lamp_b[3] = 1.0f;
  }
  // (a headlamp sits in the car's own bumper and lens: the rays stop clear of them)
  p.stop = in.dual ? 0.5f : headlight ? std::max(p.eye[3] * 1.5f, 0.25f)
           : uplight ? std::max({p.eye[3] * 1.5f, 0.3f, 0.08f * range})
                     : std::max(p.eye[3] * 1.5f, 0.3f);
  p.size[0] = in.width, p.size[1] = in.height;
  p.origin[0] = ox, p.origin[1] = oy, p.extent[0] = ex, p.extent[1] = ey;
  p.rays = uint32_t(std::clamp(REXCVAR_GET(mgsv_rt_light_rays), 1, 32));
  if (coverage > 0.3f * screen && !in.dual) p.rays = std::max(4u, p.rays / 2);  // (a light over much of the screen)
  if (in.dual) p.rays = uint32_t(std::clamp(REXCVAR_GET(mgsv_rt_headlight_rays), 2, 32));
  {
    const uint32_t slot = uint32_t(in.frame % kSlots);
    id<MTLCounterSampleBuffer> timer = g.light_timers[slot];
    if (g.lights_frame == 0) {
      g.light_timed[slot] = 0;
      if (timer)
        [cb addCompletedHandler:^(id<MTLCommandBuffer>) {
          const uint32_t n = std::min<uint32_t>(g.light_timed[slot], 64);
          if (!n) return;
          NSData* data = [timer resolveCounterRange:NSMakeRange(0, 2 * n)];
          if (!data || data.length < 2 * n * sizeof(MTLCounterResultTimestamp)) return;
          const auto* t = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
          double ns = 0;
          for (uint32_t i = 0; i < n; i++) {
            const uint64_t a = t[2 * i].timestamp, b = t[2 * i + 1].timestamp;
            if (a && b > a && b != MTLCounterErrorValue) ns += double(b - a);
          }
          std::lock_guard tl(g.timing_mutex);
          g.gpu_ns[3] += ns;
          g.light_gpu_frames++;
        }];
    }
    MTLComputePassDescriptor* cd = [MTLComputePassDescriptor computePassDescriptor];
    if (timer && g.light_timed[slot] < 64) {
      cd.sampleBufferAttachments[0].sampleBuffer = timer;
      cd.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2 * g.light_timed[slot];
      cd.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2 * g.light_timed[slot] + 1;
      g.light_timed[slot]++;
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:cd];
    [enc setComputePipelineState:g.light_visibility];
    [enc setTexture:depth atIndex:0];
    [enc setTexture:g.light_vis atIndex:1];
    [enc setAccelerationStructure:g.scenes[g.scene_slot] atBufferIndex:0];
    [enc setBytes:&p length:sizeof(p) atIndex:1];
    for (id<MTLAccelerationStructure> s in g.scene_structures) [enc useResource:s usage:MTLResourceUsageRead];
    [enc setBuffer:g.material_buffers[g.scene_slot] offset:0 atIndex:2];
    UseSceneResources(enc);
    [enc dispatchThreads:MTLSizeMake((ex + 1) / 2, (ey + 1) / 2, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    // (its tiles: serial dispatches, the visibility is written before they read it)
    const uint32_t tw = ((ex + 1) / 2 + 15) / 16, th = ((ey + 1) / 2 + 15) / 16;
    if (!g.light_tiles || g.light_tiles.width < tw || g.light_tiles.height < th)
      g.light_tiles = MakeTexture(MTLPixelFormatR16Float, std::max<uint32_t>(tw, ((in.width + 1) / 2 + 15) / 16),
                                  std::max<uint32_t>(th, ((in.height + 1) / 2 + 15) / 16));
    const uint32_t rect[4] = {ox, oy, ex, ey};
    [enc setComputePipelineState:g.light_tiles_pso];
    [enc setTexture:g.light_vis atIndex:0];
    [enc setTexture:g.light_tiles atIndex:1];
    [enc setBytes:rect length:sizeof(rect) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(tw, th, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [enc endEncoding];
  }
  // Its visibility into the target's alpha over the rectangle.
  MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
  rp.colorAttachments[0].texture = target;
  rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
  rp.colorAttachments[0].storeAction = MTLStoreActionStore;
  id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
  [re setRenderPipelineState:alpha];
  MTLViewport vp = {0, 0, double(in.width), double(in.height), 0, 1};
  [re setViewport:vp];
  MTLScissorRect sc = {ox, oy, ex, ey};
  [re setScissorRect:sc];
  [re setFragmentTexture:g.light_vis atIndex:0];
  [re setFragmentTexture:g.light_tiles atIndex:1];
  const uint32_t debug = uint32_t(REXCVAR_GET(mgsv_rt_debug));
  [re setFragmentBytes:&debug length:sizeof(debug) atIndex:1];
  {
    const uint32_t rect[4] = {ox, oy, ex, ey};
    [re setFragmentBytes:rect length:sizeof(rect) atIndex:2];
  }
  [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
  [re endEncoding];
  if (g.stat_frames % 300 == 299 && g.lights_frame < 6)
    REXLOG_INFO("[rt] light ({:.1f},{:.1f},{:.1f}) range {:.1f} rect {},{} {}x{} of {}x{}, target {}x{}", in.light[0],
                in.light[1], in.light[2], range, ox, oy, ex, ey, in.width, in.height, target.width, target.height);
  g.lights_frame++;
  g.lights_shadowed++;
  return true;
}

void EndLights(plume::RenderCommandList* list) {
  std::lock_guard lock(g.mutex);
  if (!g.light_saved_from) return;
  id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)list->beginExternalEncoding();
  if (cb) EndLightsLocked(cb);
  g.light_saved_from = nil;
}

void EndFrame() {
  if (!g.ok || !REXCVAR_GET(mgsv_rt_shadows)) return;
  std::lock_guard lock(g.mutex);
  g.dynamic_frame.clear();
  g.frame_lights.clear();
  g.pending_target = nil;
  g.light_saved_from = nil;
  g.lights_frame = 0;
  g.light_area = 0;
  g.headlights_frame = 0;
  {
    const size_t k = size_t(std::max(REXCVAR_GET(mgsv_rt_max_lights), 1));
    auto& c = g.light_coverage;
    if (c.size() > k) {
      std::nth_element(c.begin(), c.begin() + (k - 1), c.end(), std::greater<float>());
      g.light_threshold = c[k - 1] * 0.95f;  // (a little under: the frame's own lights move)
    } else {
      g.light_threshold = 0;
    }
    c.clear();
  }
  if (++g.stat_frames % 300 == 0) {
    double ms[6] = {};
    {
      std::lock_guard tl(g.timing_mutex);
      const double n = std::max<double>(g.gpu_frames, 1), nl = std::max<double>(g.light_gpu_frames, 1);
      for (int i = 0; i < 6; i++) ms[i] = g.gpu_ns[i] * g.tick_ns / (i == 3 ? nl : i >= 4 ? 300.0 : n) / 1e6, g.gpu_ns[i] = 0;
      g.gpu_frames = g.light_gpu_frames = 0;
    }
    REXLOG_INFO("[rt] {} instances of {} structures, {} meshes cached, {} built ({}k triangles) in 300 frames, {} "
                "waiting; lights {:.1f} a frame, {:.1f} shadowed; GPU ms a frame: mesh builds {:.2f}, scene {:.2f}, "
                "sun rays + filter {:.2f}, light rays {:.2f}, ambient occlusion {:.2f}, indirect + reflections {:.2f}",
                g.scene_count, g.scene_structures ? g.scene_structures.count : 0, g.meshes.size(), g.built,
                g.built_tris / 1000, g.pending.size(), g.lights_total / 300.0, g.lights_shadowed / 300.0, ms[0], ms[1],
                ms[2], ms[3], ms[4], ms[5]);
    g.built = g.built_tris = 0;
    g.lights_total = g.lights_shadowed = 0;
    REXLOG_INFO("[rt] lights skipped in 300 frames: cap {}, range {}, off screen {}, small {}, threshold {} "
                "(threshold {:.0f} px); whole-screen shadowed {}",
                g.light_skips[0], g.light_skips[1], g.light_skips[2], g.light_skips[3], g.light_skips[4],
                g.light_threshold, g.light_skips[5]);
    std::memset(g.light_skips, 0, sizeof(g.light_skips));
  }
  g.frame++;
  std::erase_if(g.graveyard, [](const auto& e) { return g.frame - e.first > kSlots + 2; });
  if (g.frame % 60 == 0)  // moving meshes unused for 2 seconds
    for (auto it = g.dynamic.begin(); it != g.dynamic.end();)
      if (g.frame - it->second.frame > 60 && it->second.frame != ~0ull) {
        if (it->second.mesh.blas) g.graveyard.push_back({g.frame, it->second.mesh.blas});
        it = g.dynamic.erase(it);
      } else {
        ++it;
      }
  // Meshes unused for 20 seconds go (streamed out).
  if (g.frame % 300 == 0)
    for (auto it = g.meshes.begin(); it != g.meshes.end();)
      if (g.frame - it->second.last_frame > 600) {
        Mesh* gone = &it->second;
        std::erase_if(g.instances, [&](const auto& e) { return e.second.mesh == gone; });
        g.pending_set.erase(it->first);
        if (it->second.blas) g.graveyard.push_back({g.frame, it->second.blas});
        it = g.meshes.erase(it);
      } else {
        ++it;
      }
}

}  // namespace mgsv::native::raytrace
