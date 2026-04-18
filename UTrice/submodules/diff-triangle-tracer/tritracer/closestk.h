/*
 Copyright (c) 2025 Changhe Liu
 Licensed under the Apache License, Version 2.0.

 For inquiries contact lch01234@gmail.com

 Modified for Anisotropic Bubble:
 - anyhit now evaluates the anisotropic Dirichlet bubble window via the
   shared helper `evalAnisotropicBubble` in common.h:
       bubble = Z(a, b, c) * u^a * v^b * w^c
       Cx     = bubble ^ sigma
   Per-triangle exponents (a, b, c) are loaded from params.exponents.
   Setting (a, b, c) = (1, 1, 1) reproduces the cubic Bernstein bubble.
 - Barycentric labelling is now consistent with common.h:
       u = weight at V0   (paired with exponent a = exponents[p].x)
       v = weight at V1   (paired with exponent b = exponents[p].y)
       w = weight at V2   (paired with exponent c = exponents[p].z)
   The previous file used a different u/v/w assignment; this was benign
   under the symmetric 27*u*v*w bubble but would silently corrupt gradients
   under the anisotropic form. Do NOT reshuffle without updating common.h
   AND backward.cu in lockstep.
 - Payload layout unchanged: 10 hits x (prim_idx, t, Cx) = 30 regs of 32.
*/

// Closest-k volumetric tracing algorithm: https://gaussiantracer.github.io/
#pragma once

#include "common.h"
#include "config.h"
#include "optix_device.h"
#include "params.h"

// Forward declaration of params; the definition lives in forward.cu / backward.cu.
// anyhit reads params.sigma and params.exponents to evaluate the window function
// during BVH traversal.
extern "C" __constant__ Params params;

using RayPayload = RayHit[CHUNK_SIZE];

static __device__ __inline__ void trace(
    OptixTraversableHandle gas_handle,
    const float3 &ray_org,
    const float3 &ray_dir,
    RayPayload &payload,
    float min_t,
    float max_t) {

  // 10 hits x (prim_idx, t, Cx) = 30 registers.
  uint32_t r0,  r1,  r2,  r3,  r4,  r5,  r6,  r7,  r8,  r9;
  uint32_t r10, r11, r12, r13, r14, r15, r16, r17, r18, r19;
  uint32_t r20, r21, r22, r23, r24, r25, r26, r27, r28, r29;

  // Initialise each slot: invalid prim_idx, infinite t, Cx = 0.
  r0  = r3  = r6  = r9  = r12 = r15 = r18 = r21 = r24 = r27 = RayHit::invalid_id;
  r1  = r4  = r7  = r10 = r13 = r16 = r19 = r22 = r25 = r28 = __float_as_uint(RayHit::infinite_dist);
  r2  = r5  = r8  = r11 = r14 = r17 = r20 = r23 = r26 = r29 = __float_as_uint(0.0f);

  optixTrace(
      gas_handle,
      ray_org,
      ray_dir,
      min_t,
      max_t,
      0.0f,
      OptixVisibilityMask(0xFF),
      OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT | OPTIX_RAY_FLAG_NONE,
      0, // SBT offset
      0, // SBT stride
      0, // MissSBT Index
      r0, r1, r2, r3, r4, r5, r6, r7, r8, r9,
      r10, r11, r12, r13, r14, r15, r16, r17, r18, r19,
      r20, r21, r22, r23, r24, r25, r26, r27, r28, r29);

  // Unpack the 30 payload registers into the RayHit array.
  payload[0].prim_index = r0;  payload[0].t = __uint_as_float(r1);  payload[0].Cx = __uint_as_float(r2);
  payload[1].prim_index = r3;  payload[1].t = __uint_as_float(r4);  payload[1].Cx = __uint_as_float(r5);
  payload[2].prim_index = r6;  payload[2].t = __uint_as_float(r7);  payload[2].Cx = __uint_as_float(r8);
  payload[3].prim_index = r9;  payload[3].t = __uint_as_float(r10); payload[3].Cx = __uint_as_float(r11);
  payload[4].prim_index = r12; payload[4].t = __uint_as_float(r13); payload[4].Cx = __uint_as_float(r14);
  payload[5].prim_index = r15; payload[5].t = __uint_as_float(r16); payload[5].Cx = __uint_as_float(r17);
  payload[6].prim_index = r18; payload[6].t = __uint_as_float(r19); payload[6].Cx = __uint_as_float(r20);
  payload[7].prim_index = r21; payload[7].t = __uint_as_float(r22); payload[7].Cx = __uint_as_float(r23);
  payload[8].prim_index = r24; payload[8].t = __uint_as_float(r25); payload[8].Cx = __uint_as_float(r26);
  payload[9].prim_index = r27; payload[9].t = __uint_as_float(r28); payload[9].Cx = __uint_as_float(r29);
}

#define CALL_GET_PAYLOAD(n) optixGetPayload_##n()
#define CALL_SET_PAYLOAD(n, val) optixSetPayload_##n(val)

// Sorted-insertion swap for (prim_idx, t, Cx).
//   i_id : payload slot for prim_index
//   i_t  : payload slot for t
//   i_cx : payload slot for Cx
// Each slot occupies 3 consecutive payload indices, so slot N has (3N, 3N+1, 3N+2).
#define compareAndSwapHitPayloadValue3(hit, i_id, i_t, i_cx)                         \
  {                                                                                  \
    const float t_slot = __uint_as_float(CALL_GET_PAYLOAD(i_t));                     \
    if (hit.t < t_slot) {                                                            \
      const uint32_t old_id  = CALL_GET_PAYLOAD(i_id);                               \
      const uint32_t old_cxu = CALL_GET_PAYLOAD(i_cx);                               \
      CALL_SET_PAYLOAD(i_id, hit.prim_index);                                        \
      CALL_SET_PAYLOAD(i_t,  __float_as_uint(hit.t));                                \
      CALL_SET_PAYLOAD(i_cx, __float_as_uint(hit.Cx));                               \
      hit.prim_index = old_id;                                                       \
      hit.t          = t_slot;                                                       \
      hit.Cx         = __uint_as_float(old_cxu);                                     \
    }                                                                                \
  }

static __device__ __inline__ void anyhit() {
  const uint32_t prim_idx = optixGetPrimitiveIndex();
  const float    t_hit    = optixGetRayTmax();

  // Native barycentrics from Moller-Trumbore inside the BVH intersection.
  // OptiX convention:  P = (1 - bc.x - bc.y) * V0 + bc.x * V1 + bc.y * V2.
  //
  // We relabel to match common.h:
  //   u = weight at V0   (1 at V0, 0 on edge V1-V2)   <-> exponent a (.x)
  //   v = weight at V1   (1 at V1, 0 on edge V0-V2)   <-> exponent b (.y)
  //   w = weight at V2   (1 at V2, 0 on edge V0-V1)   <-> exponent c (.z)
  //
  // CRITICAL: this pairing MUST stay in lockstep with common.h
  // (computeWindowFuncBary) and backward.cu (computeWindowFuncBaryBwd).
  // Swapping any two silently corrupts gradients — no crash, no NaN, just
  // wrong convergence.
  const float2 bc = optixGetTriangleBarycentrics();
  const float  u  = 1.0f - bc.x - bc.y;  // weight at V0
  const float  v  = bc.x;                // weight at V1
  const float  w  = bc.y;                // weight at V2

  // Clamp sub-ulp negatives on exact-edge hits before feeding to the log.
  const float u_c = fmaxf(0.0f, u);
  const float v_c = fmaxf(0.0f, v);
  const float w_c = fmaxf(0.0f, w);

  // Anisotropic Dirichlet bubble:
  //   bubble = Z(a, b, c) * u^a * v^b * w^c
  // peaks at (a, b, c) / (a + b + c) with value 1 by normalization.
  // evalAnisotropicBubble is log-space for stability and clamped to [0, 1].
  const float3 abc    = params.exponents[prim_idx];
  const float  bubble = evalAnisotropicBubble(u_c, v_c, w_c, abc.x, abc.y, abc.z);

  // sigma: outer sharpness exponent. sigma = 1 with (a, b, c) = (1, 1, 1)
  // reproduces the plain cubic Bernstein bubble.
  const float sigma = params.sigma[prim_idx];
  const float Cx    = __powf(bubble, sigma);

  RayHit hit;
  hit.prim_index = prim_idx;
  hit.t          = t_hit;
  hit.Cx         = Cx;

  // Slot 9's t lives at payload index 28 (3*9 + 1). If our hit is farther than
  // the current worst, we don't need to insert at all.
  if (hit.t < __uint_as_float(optixGetPayload_28())) {
    compareAndSwapHitPayloadValue3(hit, 0,  1,  2);   // slot 0
    compareAndSwapHitPayloadValue3(hit, 3,  4,  5);   // slot 1
    compareAndSwapHitPayloadValue3(hit, 6,  7,  8);   // slot 2
    compareAndSwapHitPayloadValue3(hit, 9,  10, 11);  // slot 3
    compareAndSwapHitPayloadValue3(hit, 12, 13, 14);  // slot 4
    compareAndSwapHitPayloadValue3(hit, 15, 16, 17);  // slot 5
    compareAndSwapHitPayloadValue3(hit, 18, 19, 20);  // slot 6
    compareAndSwapHitPayloadValue3(hit, 21, 22, 23);  // slot 7
    compareAndSwapHitPayloadValue3(hit, 24, 25, 26);  // slot 8
    compareAndSwapHitPayloadValue3(hit, 27, 28, 29);  // slot 9

    // Ignore all inserted hits except the last, to keep the BVH traversal going.
    if (__uint_as_float(optixGetPayload_28()) > optixGetRayTmax()) {
      optixIgnoreIntersection();
    }
  }
}

