/*
 Copyright (c) 2025 Changhe Liu
 Licensed under the Apache License, Version 2.0.

 For inquiries contact lch01234@gmail.com

 Modified for Anisotropic Bubble:
 - Added per-triangle Dirichlet exponents (a, b, c) for the anisotropic
   bubble window function:  bubble = Z(a,b,c) * u^a * v^b * w^c.
   Setting (a, b, c) = (1, 1, 1) recovers the prior cubic bubble (Z = 27).
 - Added matching gradient output buffer `out_dL_dexponents`.
 - RayHit layout is unchanged: 3 payload regs per hit (prim_idx, t, Cx).
*/
#pragma once

#include <cuda_runtime.h>
#include <optix.h>
#include <stdint.h>


// tracer params
struct Params {
  // optix gas handle in state
  OptixTraversableHandle gas_handle;

  unsigned int width;
  unsigned int height;

  float3 *ray_org;
  float3 *ray_dir;

  unsigned int P; // primitive number
  unsigned int sh_degree;
  // shs count = (degree+1)^2
  unsigned int M;

  float3 *vertices;
  int *num_points_per_triangle;
  int *cumsum_of_points_per_triangle;

  float *cols; // 0-th deg color
  float *shs;
  float *opacities;
  float *sigma;

  // Per-triangle Dirichlet exponents for the anisotropic bubble window.
  //   .x = a   (paired with barycentric u, opposite vertex A)
  //   .y = b   (paired with barycentric v, opposite vertex B)
  //   .z = c   (paired with barycentric w, opposite vertex C)
  //
  // All components must be strictly positive; the Python side is expected
  // to enforce this via softplus or exp parameterization. The kernel does
  // no defensive clamping (would corrupt gradients at the floor).
  //
  // Init (a, b, c) = (1, 1, 1) to reproduce the cubic Bernstein bubble.
  float3 *exponents;

  float *out_color;      //{3,H,W}
  float *out_others;     // {3+3+1,H,W}
  float *max_blending;   // {N}
  float *density_factor; // {N}

  float *scaling;
  float *bg_color;

  /**********************
  backward
  ***********************/

  float *dL_dpixels;
  float *dL_dothers;

  float *out_dL_dtriangle;
  float *out_dL_dopacity;
  float *out_dL_dsigma;

  // Component-wise gradient w.r.t. (a, b, c). Same layout as `exponents`.
  // Accumulated via per-component atomicAdd in backward.cu.
  float3 *out_dL_dexponents;

  float *out_dL_dsh;

  // extra parameters
  uint8_t *extra;
  uint32_t extra_len;
};

// Define the primitive info
struct RayHit {
  uint32_t prim_index;  // intersection primitive ID
  float t;              // t range along the ray
  float Cx;             // window function value, computed in anyhit (Design B1)
  static constexpr float infinite_dist = 1e6f;
  static constexpr unsigned int invalid_id = 0xFFFFFFFF;
};
