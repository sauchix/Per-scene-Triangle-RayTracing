/*
 Copyright (c) 2025 Changhe Liu
 Licensed under the Apache License, Version 2.0.

 For inquiries contact lch01234@gmail.com

 Modified for Anisotropic Bubble:
 - New helper `evalAnisotropicBubble(u, v, w, a, b, c)` computes the
   Dirichlet bubble in log space. Shared between the anyhit shader
   (closestk.h) and the backward raygen (backward.cu) so the two
   paths cannot drift.
 - `computeWindowFuncBary` and the legacy `computeWindowFunc` shim now
   take the per-triangle `exponents` array in addition to `sigmas`.
 - Setting (a, b, c) = (1, 1, 1) recovers the cubic Bernstein bubble
   (Z = 27, peak at centroid with value 1). Safe initialization.
*/

#pragma once
#include "config.h"    // for STEP_EPSILON (used in hit_sphere)
#include <cstdint>     // for uint8_t, uint32_t (used in extract_sphere)
#include "auxiliary.h"
#include "vecmath.h"
#include <math.h>

// Forward method for converting the input spherical harmonics
// coefficients of each triangle to a simple RGB color.
static __device__ __inline__ float3
computeColorFromSH(const int idx, const int deg, const int max_coeffs, float3 dir, const float *shs, bool clamped[3]) {
  // The implementation is loosely based on code for
  // "Differentiable Point-Based Radiance Fields for
  // Efficient View Synthesis" by Zhang et al. (2022)
  dir = dir / length(dir);

  const float3 *sh = reinterpret_cast<const float3 *>(shs) + idx * max_coeffs;
  float3 result = SH_C0 * sh[0];

  if (deg > 0) {
    float x = dir.x;
    float y = dir.y;
    float z = dir.z;
    result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

    if (deg > 1) {
      float xx = x * x, yy = y * y, zz = z * z;
      float xy = x * y, yz = y * z, xz = x * z;
      result = result + SH_C2[0] * xy * sh[4] + SH_C2[1] * yz * sh[5] + SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
               SH_C2[3] * xz * sh[7] + SH_C2[4] * (xx - yy) * sh[8];

      if (deg > 2) {
        result = result + SH_C3[0] * y * (3.0f * xx - yy) * sh[9] + SH_C3[1] * xy * z * sh[10] +
                 SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
                 SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
                 SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] + SH_C3[5] * z * (xx - yy) * sh[14] +
                 SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
      }
    }
  }

  result = result + 0.5f;
  if (clamped != nullptr) {
    clamped[0] = (result.x < 0);
    clamped[1] = (result.y < 0);
    clamped[2] = (result.z < 0);
  }
  return make_float3(max(result.x, 0.f), max(result.y, 0.f), max(result.z, 0.f));
}


// ---------------------------------------------------------------------------
// Anisotropic Dirichlet bubble window function.
//
//   bubble(u, v, w; a, b, c) = Z(a, b, c) * u^a * v^b * w^c
//   Z(a, b, c) = (a + b + c)^(a + b + c) / (a^a * b^b * c^c)
//
// Properties:
//   - vanishes on all three edges (any bary coord == 0)
//   - peak at (u*, v*, w*) = (a, b, c) / (a + b + c)
//   - peak value == 1 by construction of Z (Dirichlet-mode normalization)
//   - (a, b, c) = (1, 1, 1) reproduces 27 * u * v * w exactly
//
// Evaluated in log space for stability:
//   log Z      = s log s - a log a - b log b - c log c,    s = a + b + c
//   log bubble = log Z + a log u + b log v + c log w
//
// Early-returns 0 if any bary coord is at or below EPS. For any positive
// exponent the limit u^a -> 0 as u -> 0, so this matches the math and
// dodges log(0). Exponents are assumed strictly positive (enforced by
// the Python parameterization, e.g. softplus of raw params).
// ---------------------------------------------------------------------------
static __device__ __inline__ float evalAnisotropicBubble(
    const float u, const float v, const float w,
    const float a, const float b, const float c) {
  constexpr float EPS = 1e-8f;

  // On-edge hit: bubble is exactly 0 for positive exponents. Also avoids log(0).
  if (u <= EPS || v <= EPS || w <= EPS) {
    return 0.0f;
  }

  const float s = a + b + c;

  // log Z = s*log(s) - (a*log(a) + b*log(b) + c*log(c))
  const float logZ = s * __logf(s) - a * __logf(a) - b * __logf(b) - c * __logf(c);

  // log bubble = log Z + a*log(u) + b*log(v) + c*log(w)
  const float log_bubble = logZ + a * __logf(u) + b * __logf(v) + c * __logf(w);

  // Clamp to [0, 1]. Theoretical max is 1 at the peak, but float error can
  // push __expf slightly above it. Downstream backward code treats the top
  // clamp as having zero subgradient.
  const float bubble = __expf(log_bubble);
  return fminf(1.0f, bubble);
}


// Anisotropic Dirichlet bubble window function (backward-path variant).
//
// Given triangle vertices (A, B, C) and a hit point on its plane, computes:
//   (u, v, w) barycentric coordinates via signed sub-triangle areas
//   bubble  = Z(a, b, c) * u^a * v^b * w^c   (clamped to [0, 1])
//   Cx      = bubble ^ sigma                 (sigma = outer sharpness)
//
// Forward compositing never calls this: the anyhit in closestk.h computes
// Cx directly from OptiX-native barycentrics and stows it in the payload.
// The backward pass calls this to reconstruct (u, v, w) from (hit_p, A,B,C)
// for vertex-gradient propagation; bubble and bary_coords flow out so the
// backward can chain dL/dbubble -> dL/d(u,v,w) -> dL/d(vertices) and
// dL/d(a, b, c).
static __device__ __inline__ void computeWindowFuncBary(
    const int prim_idx,
    const int prim_vert_offset,
    const float3 *vertices,
    const float3 hit_p,
    const float *sigmas,
    const float3 *exponents,   // per-triangle (a, b, c); see params.h
    float &Cx,
    float3 &face_normal,
    float &bubble,             // Z * u^a * v^b * w^c, clamped to [0, 1]
    float bary_coords[3]) {    // [u opp A, v opp B, w opp C]

  float3 A = vertices[prim_vert_offset];
  float3 B = vertices[prim_vert_offset + 1];
  float3 C = vertices[prim_vert_offset + 2];

  float3 edge_cross = cross(B - A, C - A);
  float  twice_area = length(edge_cross);

  if (twice_area < 1e-6f) {
    Cx = 0.0f;
    bubble = 0.0f;
    face_normal = {0.0f, 0.0f, 0.0f};
    bary_coords[0] = bary_coords[1] = bary_coords[2] = 0.0f;
    return;
  }

  float3 n_hat = edge_cross / twice_area;
  face_normal  = n_hat;

  // Barycentric coordinates via signed sub-triangle areas.
  //   u opposite A, v opposite B, w opposite C.   u + v + w == 1 identically.
  float u = dot(cross(B - hit_p, C - hit_p), n_hat) / twice_area;
  float v = dot(cross(C - hit_p, A - hit_p), n_hat) / twice_area;
  float w = 1.0f - u - v;

  bary_coords[0] = u;
  bary_coords[1] = v;
  bary_coords[2] = w;

  // Clamp per-component to absorb sub-ulp negatives on exact-edge hits.
  const float u_c = fmaxf(0.0f, u);
  const float v_c = fmaxf(0.0f, v);
  const float w_c = fmaxf(0.0f, w);

  // Per-triangle Dirichlet exponents (a, b, c).
  const float3 abc = exponents[prim_idx];
  bubble = evalAnisotropicBubble(u_c, v_c, w_c, abc.x, abc.y, abc.z);

  Cx = __powf(bubble, sigmas[prim_idx]);
}

// Legacy signature shim for envlight/reflect/refract auxiliary shaders.
static __device__ __inline__ void computeWindowFunc(
    const int prim_idx,
    const int prim_vert_offset,
    const float3 *vertices,
    const float3 hit_p,
    const float *sigmas,
    const float3 *exponents,   // per-triangle (a, b, c); see params.h
    float &Cx,
    float3 &face_normal,
    float &phi_final,
    float &phi_max,
    float distances[3]) {

  float bubble;
  float bary_coords[3];
  computeWindowFuncBary(
      prim_idx, prim_vert_offset, vertices, hit_p, sigmas, exponents,
      Cx, face_normal, bubble, bary_coords);

  // Legacy outputs — kept for call-site compatibility. Under the Dirichlet
  // bubble, phi_final / phi_max no longer carry their original SDF meaning;
  // we expose the bubble value itself, which is what reflect/refract/envlight
  // actually consume for falloff checks.
  phi_final = bubble;
  phi_max   = bubble;
  if (distances != nullptr) {
    distances[0] = bary_coords[0];
    distances[1] = bary_coords[1];
    distances[2] = bary_coords[2];
  }
}


static __device__ __inline__ bool
hit_sphere(const float r, const float3 cnt, float3 &ray_org, float3 &ray_dir, float &t) {
  // Solve t^2*d.d + 2*t*(o-p).d + (o-p).(o-p)-R^2 = 0
  const float3 op = ray_org - cnt;
  const float a = dot(ray_dir, ray_dir);
  if (a <= 0.0f) {
    return false;
  }
  const float b = dot(op, ray_dir);
  const float c = dot(op, op) - r * r;
  float det = b * b - c * a;
  if (det < 0.0f) {
    return false;
  }

  det = sqrtf(det);
  t = (-b - det) / a;
  if (t < STEP_EPSILON) {
    t = (-b + det) / a;
    if (t < STEP_EPSILON) {
      return false;
    }
  }

  return true;
}

static __device__ __inline__ void
extract_sphere(const uint8_t *extra_param, const uint32_t extra_len, float &r, float3 &cnt) {
  const float *extra = reinterpret_cast<const float *>(extra_param);
  r = extra[0];
  cnt = float3{extra[1], extra[2], extra[3]};
}
