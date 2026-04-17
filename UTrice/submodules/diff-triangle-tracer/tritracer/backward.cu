/*
 Copyright (c) 2025 Changhe Liu
 Licensed under the Apache License, Version 2.0.

 For inquiries contact lch01234@gmail.com

 Modified for Design B1:
 - computeWindowFuncBaryBwd now implements the product-form (cubic Bernstein
   bubble) gradient: all three barycentrics contribute, not just the min.
 - The main hit loop takes Cx from the payload (computed in anyhit) for
   compositing and opacity gradients. For the vertex-gradient path, it
   reconstructs hit_p and (u,v,w) from (prim_idx, t) via sub-triangle areas.
*/

#include "auxiliary.h"
#include "closestk.h"
#include "common.h"
#include "params.h"
#include "vecmath.h"
#include "vector_functions.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_types.h>

extern "C" {
__constant__ Params params;
}

static __forceinline__ __device__ void addCoeffGrd(float3 *coefficientsGrad, int idx, const float3 &val) {
  atomicAdd(&coefficientsGrad[idx].x, val.x);
  atomicAdd(&coefficientsGrad[idx].y, val.y);
  atomicAdd(&coefficientsGrad[idx].z, val.z);
}

// Backward pass for conversion of spherical harmonics to RGB for each triangle.
__device__ __inline__ void computeColorFromSHBwd(
    const int idx, // primitive index
    const int deg,
    const int max_coeffs,
    const float3 dir_orig,
    const float *shs,
    const bool *clamped,
    const float dL_dcolor[3],
    float3 *dL_dshs) {

  float3 dir = dir_orig / length(dir_orig);
  float3 dL_dRGB = make_float3(dL_dcolor[0], dL_dcolor[1], dL_dcolor[2]);
  dL_dRGB.x *= clamped[0] ? 0 : 1;
  dL_dRGB.y *= clamped[1] ? 0 : 1;
  dL_dRGB.z *= clamped[2] ? 0 : 1;

  float x = dir.x;
  float y = dir.y;
  float z = dir.z;

  float3 *dL_dsh = dL_dshs + idx * max_coeffs;

  float dRGBdsh0 = SH_C0;
  addCoeffGrd(dL_dsh, 0, dRGBdsh0 * dL_dRGB);
  if (deg > 0) {
    float dRGBdsh1 = -SH_C1 * y;
    float dRGBdsh2 = SH_C1 * z;
    float dRGBdsh3 = -SH_C1 * x;
    addCoeffGrd(dL_dsh, 1, dRGBdsh1 * dL_dRGB);
    addCoeffGrd(dL_dsh, 2, dRGBdsh2 * dL_dRGB);
    addCoeffGrd(dL_dsh, 3, dRGBdsh3 * dL_dRGB);

    if (deg > 1) {
      float xx = x * x, yy = y * y, zz = z * z;
      float xy = x * y, yz = y * z, xz = x * z;

      float dRGBdsh4 = SH_C2[0] * xy;
      float dRGBdsh5 = SH_C2[1] * yz;
      float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
      float dRGBdsh7 = SH_C2[3] * xz;
      float dRGBdsh8 = SH_C2[4] * (xx - yy);

      addCoeffGrd(dL_dsh, 4, dRGBdsh4 * dL_dRGB);
      addCoeffGrd(dL_dsh, 5, dRGBdsh5 * dL_dRGB);
      addCoeffGrd(dL_dsh, 6, dRGBdsh6 * dL_dRGB);
      addCoeffGrd(dL_dsh, 7, dRGBdsh7 * dL_dRGB);
      addCoeffGrd(dL_dsh, 8, dRGBdsh8 * dL_dRGB);

      if (deg > 2) {
        float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
        float dRGBdsh10 = SH_C3[1] * xy * z;
        float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
        float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
        float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
        float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
        float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);

        addCoeffGrd(dL_dsh, 9, dRGBdsh9 * dL_dRGB);
        addCoeffGrd(dL_dsh, 10, dRGBdsh10 * dL_dRGB);
        addCoeffGrd(dL_dsh, 11, dRGBdsh11 * dL_dRGB);
        addCoeffGrd(dL_dsh, 12, dRGBdsh12 * dL_dRGB);
        addCoeffGrd(dL_dsh, 13, dRGBdsh13 * dL_dRGB);
        addCoeffGrd(dL_dsh, 14, dRGBdsh14 * dL_dRGB);
        addCoeffGrd(dL_dsh, 15, dRGBdsh15 * dL_dRGB);
      }
    }
  }
}

// Backward for the product-form (cubic Bernstein bubble) window function.
//   Cx     = bubble ^ sigma
//   bubble = 27 * u * v * w       (u + v + w == 1, from sub-triangle areas)
//
// Gradient chain:
//   dL/dbubble = dL/dCx * sigma * bubble^(sigma - 1)
//   dL/du      = dL/dbubble * 27 * v * w       (cyclic for v, w)
//
// Each d(bary_j)/d(vertex) has two contributions: one via the sub-triangle
// cross product in the numerator, and one via the n=cross(B-A,C-A) in the
// denominator. Both are handled below.
__device__ __inline__ void computeWindowFuncBaryBwd(
    const float3 ray_org,
    const float3 ray_dir,
    const int prim_idx,
    const int prim_vert_offset,
    const float3 *vertices,
    const float3 hit_p,
    const float dL_dCx,
    const float Cx,
    const float bubble,              // 27 * u * v * w in [0, 1]
    const float bary_coords[3],      // [u opp A, v opp B, w opp C]
    const float *sigmas,
    const float3 dL_dnormal3D,
    float *dL_dsigma,
    float3 *dL_dtriangle,
    const int pix_id) {

  const float3 A = vertices[prim_vert_offset];
  const float3 B = vertices[prim_vert_offset + 1];
  const float3 C = vertices[prim_vert_offset + 2];

  const float u = bary_coords[0];
  const float v = bary_coords[1];
  const float w = bary_coords[2];
  const float sigma = sigmas[prim_idx];

  // dL/dCx -> dL/dbubble via Cx = bubble^sigma.
  // Guard both endpoints: at 0 the window is identically zero; at 1 the
  // fminf(1, ...) clamp in forward has zero subgradient.
  float dL_dbubble = 0.0f;
  if (bubble > 1e-8f && bubble < 1.0f - 1e-8f) {
    dL_dbubble = dL_dCx * sigma * __powf(bubble, sigma - 1.0f);
  }

  // dL/dbubble -> dL/d(each barycentric) via bubble = 27 * u * v * w.
  // Skip branch if any bary leaked negative (forward clamp zeroed bubble anyway).
  float dL_du = 0.0f, dL_dv = 0.0f, dL_dw = 0.0f;
  if (u >= 0.0f && v >= 0.0f && w >= 0.0f) {
    dL_du = dL_dbubble * 27.0f * v * w;
    dL_dv = dL_dbubble * 27.0f * u * w;
    dL_dw = dL_dbubble * 27.0f * u * v;
  }

  // Sub-triangle-area backward.
  // For bary_j = s_j / |n|^2 with s_j = dot(sub_cross_j, n):
  //   adj_n_j = d(bary_j)/dn = (sub_cross_j - 2*s_j*n_hat) / |n|^2
  // The n-pathway contributions for u, v, w are summed.
  float3 n = cross(B - A, C - A);
  float  L = length(n);
  if (L < 1e-4f) return;
  float  inv_L  = 1.0f / L;
  float  inv_L2 = inv_L * inv_L;
  float3 n_hat  = n * inv_L;

  float3 sub_cross_u = cross(B - hit_p, C - hit_p);
  float  s_u         = dot(sub_cross_u, n_hat);
  float3 adj_n_u     = (sub_cross_u - 2.0f * s_u * n_hat) * inv_L2;

  float3 sub_cross_v = cross(C - hit_p, A - hit_p);
  float  s_v         = dot(sub_cross_v, n_hat);
  float3 adj_n_v     = (sub_cross_v - 2.0f * s_v * n_hat) * inv_L2;

  float3 sub_cross_w = cross(A - hit_p, B - hit_p);
  float  s_w         = dot(sub_cross_w, n_hat);
  float3 adj_n_w     = (sub_cross_w - 2.0f * s_w * n_hat) * inv_L2;

  float3 dL_dA = {0, 0, 0}, dL_dB = {0, 0, 0}, dL_dC = {0, 0, 0};

  // n-pathway: combined across u, v, w.
  // (d/dA)|n| contributions come from cross identities below.
  float3 adj_n_tot = dL_du * adj_n_u + dL_dv * adj_n_v + dL_dw * adj_n_w;
  dL_dA +=  cross(B - C, adj_n_tot);
  dL_dB +=  cross(C - A, adj_n_tot);
  dL_dC += -cross(B - A, adj_n_tot);

  // Sub-cross pathway: one block per barycentric.
  // u = dot(cross(B-P, C-P), n) / |n|^2  ->  B and C appear in sub_cross_u.
  dL_dB += dL_du * cross(C - hit_p, n_hat) * inv_L;
  dL_dC += dL_du * cross(n_hat, B - hit_p) * inv_L;

  // v = dot(cross(C-P, A-P), n) / |n|^2  ->  C and A.
  dL_dC += dL_dv * cross(A - hit_p, n_hat) * inv_L;
  dL_dA += dL_dv * cross(n_hat, C - hit_p) * inv_L;

  // w = dot(cross(A-P, B-P), n) / |n|^2  ->  A and B.
  dL_dA += dL_dw * cross(B - hit_p, n_hat) * inv_L;
  dL_dB += dL_dw * cross(n_hat, A - hit_p) * inv_L;

  // Face-normal gradient (unchanged from UTrice's original).
  {
    float dN_dn[9];
    dnormvdv(n_hat, n, dN_dn);
    float3 dL_dn = vecmat3x3(dL_dnormal3D, dN_dn);

    float dn_dp1[9], dn_dp2[9], dn_dp3[9];
    skew3x3(C - B, dn_dp1);
    skew3x3(A - C, dn_dp2);
    skew3x3(B - A, dn_dp3);

    dL_dA += vecmat3x3(dL_dn, dn_dp1);
    dL_dB += vecmat3x3(dL_dn, dn_dp2);
    dL_dC += vecmat3x3(dL_dn, dn_dp3);
  }

  addCoeffGrd(dL_dtriangle, prim_vert_offset + 0, dL_dA);
  addCoeffGrd(dL_dtriangle, prim_vert_offset + 1, dL_dB);
  addCoeffGrd(dL_dtriangle, prim_vert_offset + 2, dL_dC);
}

__device__ __inline__ void traceChunkBwd(
    const int pix_id,
    const OptixTraversableHandle &gas_handle,
    const int W,
    const int H,
    const float3 ray_org,
    const float3 ray_dir,
    const float *out_color,
    const float *out_others,
    const float3 *vertices,
    const int *num_points_per_triangle,
    const int *cumsum_of_points_per_triangle,
    const float *sigmas,
    const float *shs,
    const int sh_degree,
    const int max_coeffs,
    const float *opacities,
    const float *dL_dpixels,
    const float *dL_dothers,
    float *dL_dtriangle,
    float *dL_dopacity,
    float *dL_dsigma,
    float *dL_dsh) {

  float final_depth = out_others[pix_id + DEPTH_OFFSET * H * W];
  float3 final_normal = make_float3(
      out_others[pix_id + (NORMAL_OFFSET + 0) * H * W],
      out_others[pix_id + (NORMAL_OFFSET + 1) * H * W],
      out_others[pix_id + (NORMAL_OFFSET + 2) * H * W]);

  float final_color[3];
  for (int ch = 0; ch < 3; ch++)
    final_color[ch] = out_color[ch * H * W + pix_id];

  float dL_dpixel[3];
  for (int ch = 0; ch < 3; ch++)
    dL_dpixel[ch] = dL_dpixels[ch * H * W + pix_id];

  float dL_ddepth = dL_dothers[DEPTH_OFFSET * H * W + pix_id];

  float3 dL_dnormal2D = make_float3(
      dL_dothers[(NORMAL_OFFSET + 0) * H * W + pix_id],
      dL_dothers[(NORMAL_OFFSET + 1) * H * W + pix_id],
      dL_dothers[(NORMAL_OFFSET + 2) * H * W + pix_id]);

  float C[3] = {0.f};
  float N[3] = {0.f}; // normal
  float D = 0.f;      // depth

  uint32_t contributor = 0;
  float T = 1.0f;
  float last_hit_t = 0.f;
  RayPayload payload;

  while (true) {
    trace(gas_handle, ray_org, ray_dir, payload, last_hit_t, far_n);
    for (int i = 0; i < CHUNK_SIZE; i++) {
      RayHit hit = payload[i];
      if (hit.prim_index == RayHit::invalid_id) {
        return;
      }

      contributor++;

      int   prim_idx = hit.prim_index;
      float hit_t    = hit.t;
      float Cx       = hit.Cx;              // from anyhit, used for compositing

      last_hit_t = fmaxf(last_hit_t + STEP_EPSILON, hit_t);
      if (hit_t < near_n)
        continue;

      int cumsum_for_triangle = cumsum_of_points_per_triangle[prim_idx];
      int prim_vert_offset = cumsum_for_triangle;

      // Reconstruct hit_p and (u,v,w) to drive the vertex gradient.
      // Cx from payload is authoritative for compositing; Cx_recomputed is
      // discarded (they should match to float precision).
      float3 hit_p = ray_org + hit_t * ray_dir;
      float3 face_normal = {0};
      float  bubble = 0.f;
      float  bary_coords[3] = {0.f};
      float  Cx_recomputed = 1.f;
      computeWindowFuncBary(
          prim_idx, prim_vert_offset, vertices, hit_p, sigmas,
          Cx_recomputed, face_normal, bubble, bary_coords);

      const float opacity = opacities[prim_idx];

      float alpha = fminf(0.99f, opacity * Cx);
      if (alpha < 1.0f / 255.0f)
        continue;

      float test_T = T * (1 - alpha);
      if (test_T < 0.0001f) {
        return;
      }

      float blending_weight = alpha * T;

      bool clamped[3];
      float3 col = computeColorFromSH(prim_idx, sh_degree, max_coeffs, ray_dir, shs, clamped);
      blendf3(C, col, blending_weight);
      blendf3(N, face_normal, blending_weight);
      D += blending_weight * hit_t;

      float dL_dcolor[3];
      float c[3] = {col.x, col.y, col.z};
      float dL_dalpha = 0.0f;
      float inv_1_alpha = 1.0f / (1.0f - alpha);
      for (int ch = 0; ch < 3; ch++) {
        const float dL_dchannel = dL_dpixel[ch];
        dL_dcolor[ch] = dL_dchannel * blending_weight;
        dL_dalpha += dL_dchannel * (T * c[ch] - (final_color[ch] - C[ch]) * inv_1_alpha);
      }

      dL_dalpha += dL_ddepth * (T * hit_t - (final_depth - D) * inv_1_alpha);

      float3 Nf3 = {N[0], N[1], N[2]};
      dL_dalpha += sumf3(dL_dnormal2D * (T * face_normal - (final_normal - Nf3) * inv_1_alpha));

      atomicAdd(&(dL_dopacity[prim_idx]), dL_dalpha * Cx);

      // sigma gradient through Cx = bubble^sigma: dL/dsigma = dL/dCx * Cx * ln(bubble).
      const float dL_dCx = opacity * dL_dalpha;
      if (bubble > 1e-8f) {
        float dL_dsigma_value = dL_dCx * Cx * __logf(bubble);
        atomicAdd(&dL_dsigma[prim_idx], dL_dsigma_value);
      }

      // Vertex gradient via product-form backward.
      float3 dL_dnormal = dL_dnormal2D * blending_weight;
      computeWindowFuncBaryBwd(
          ray_org, ray_dir, prim_idx, prim_vert_offset,
          vertices, hit_p,
          dL_dCx, Cx, bubble, bary_coords, sigmas,
          dL_dnormal, dL_dsigma,
          (float3 *)dL_dtriangle, pix_id);

      if (shs != nullptr) {
        computeColorFromSHBwd(prim_idx, sh_degree, max_coeffs, ray_dir, shs, clamped, dL_dcolor, (float3 *)dL_dsh);
      }

      T = test_T;
    }
  }
}

extern "C" __global__ void __anyhit__ah() {
  anyhit();
}

extern "C" __global__ void __raygen__rg() {
  const uint3 idx = optixGetLaunchIndex();
  const uint3 dim = optixGetLaunchDimensions();

  int W = dim.x;
  int H = dim.y;

  uint32_t pix_id = idx.y * W + idx.x;

  float3 ray_org = params.ray_org[pix_id];
  float3 ray_dir = params.ray_dir[pix_id];

  traceChunkBwd(
      pix_id,
      params.gas_handle,
      W,
      H,
      ray_org,
      ray_dir,
      params.out_color,
      params.out_others,
      params.vertices,
      params.num_points_per_triangle,
      params.cumsum_of_points_per_triangle,
      params.sigma,
      params.shs,
      params.sh_degree,
      params.M,
      params.opacities,
      params.dL_dpixels,
      params.dL_dothers,
      params.out_dL_dtriangle,
      params.out_dL_dopacity,
      params.out_dL_dsigma,
      params.out_dL_dsh);
}
