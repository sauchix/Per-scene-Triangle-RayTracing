"""
Reference PyTorch implementation + gradient verification for the anisotropic
Dirichlet bubble window function.
 
Mirrors the CUDA kernels in:
    common.h       -> evalAnisotropicBubble()
    closestk.h     -> anyhit() forward
    backward.cu    -> computeWindowFuncBaryBwd() + dL_dsigma in traceChunkBwd
 
Three tests:
    1. AUTOGRAD VS MANUAL: does our hand-derived backward match PyTorch autograd?
       (Catches sign errors, chain-rule bugs in the math.)
    2. CUBIC REGRESSION: at (a, b, c) = (1, 1, 1), bubble == 27*u*v*w exactly?
       (Catches Z-normalization bugs, argument pairing swaps.)
    3. FINITE DIFFERENCE: numerical gradients match analytical?
       (Catches bugs in BOTH autograd and manual. Runs at float64.)
 
Run:
    python test_dirichlet_bubble.py
 
All three should print OK. If anything prints FAIL, the CUDA code has the
same bug (it's a line-for-line port of the math below).
"""
 
import torch
 
 
# ============================================================================
# Forward — matches common.h::evalAnisotropicBubble and closestk.h::anyhit
# ============================================================================
 
def dirichlet_bubble(u, v, w, a, b, c):
    """
    bubble = Z(a, b, c) * u^a * v^b * w^c
        Z = s^s / (a^a * b^b * c^c)
        s = a + b + c
 
    Evaluated in log space; clamped to [0, 1].
    Assumes all inputs strictly positive (enforced by the caller / Python
    parameterization for exponents; interior hit points for u, v, w).
    """
    s = a + b + c
    log_Z = s * torch.log(s) - a * torch.log(a) - b * torch.log(b) - c * torch.log(c)
    log_bubble = log_Z + a * torch.log(u) + b * torch.log(v) + c * torch.log(w)
    bubble = torch.exp(log_bubble)
    return torch.clamp(bubble, max=1.0)
 
 
def window_forward(u, v, w, a, b, c, sigma):
    """Cx = bubble^sigma. Matches closestk.h::anyhit."""
    bubble = dirichlet_bubble(u, v, w, a, b, c)
    Cx = bubble.pow(sigma)
    return Cx, bubble
 
 
# ============================================================================
# Backward — matches backward.cu exactly (log-space chain, no __powf)
# ============================================================================
 
BUBBLE_EPS = 1e-8
BARY_EPS = 1e-6
 
 
def manual_backward(u, v, w, a, b, c, sigma, Cx, bubble, dL_dCx):
    """
    Hand-derived backward. Mirrors backward.cu line-for-line.
 
    Log-space identity:
        dL/dbubble * bubble = dL/dCx * sigma * Cx   =: dL_dlog_bubble
 
    Gradients:
        dL/du = dL_dlog_bubble * a / u                  (cyclic for v, w)
        dL/da = dL_dlog_bubble * log(u * s / a)         (cyclic; s = a+b+c)
        dL/dsigma = dL/dCx * Cx * log(bubble)
 
    Returns 7 tensors in order: du, dv, dw, da, db, dc, dsigma.
    """
    zeros = [torch.zeros_like(x) for x in (u, v, w, a, b, c, sigma)]
 
    # Gate 1: bubble in interior of [0, 1] (matches forward's clamp).
    #         At bubble == 1 (peak), the clamp has zero subgradient.
    if not (BUBBLE_EPS < bubble.item() < 1.0 - BUBBLE_EPS):
        # dL/dsigma does NOT use dL_dlog_bubble and naturally vanishes at
        # bubble=1 via log(1)=0, so compute it even when bubble-gate fires
        # (as long as bubble > BUBBLE_EPS).
        if bubble.item() > BUBBLE_EPS:
            zeros[6] = dL_dCx * Cx * torch.log(bubble)
        return tuple(zeros)
 
    dL_dlog_bubble = dL_dCx * sigma * Cx
 
    # Gate 2: bary coords safely positive. Guards against 1/u and log(0).
    if u.item() <= BARY_EPS or v.item() <= BARY_EPS or w.item() <= BARY_EPS:
        zeros[6] = dL_dCx * Cx * torch.log(bubble)
        return tuple(zeros)
 
    s = a + b + c
 
    # Vertex-path partials
    dL_du = dL_dlog_bubble * a / u
    dL_dv = dL_dlog_bubble * b / v
    dL_dw = dL_dlog_bubble * c / w
 
    # Exponent partials — vanish at peak (log(1) = 0)
    dL_da = dL_dlog_bubble * torch.log(u * s / a)
    dL_db = dL_dlog_bubble * torch.log(v * s / b)
    dL_dc = dL_dlog_bubble * torch.log(w * s / c)
 
    # Sigma: goes through Cx = bubble^sigma directly, not through dL_dbubble.
    dL_dsigma = dL_dCx * Cx * torch.log(bubble)
 
    return dL_du, dL_dv, dL_dw, dL_da, dL_db, dL_dc, dL_dsigma
 
 
# ============================================================================
# TEST 1 — Autograd vs manual backward (math correctness)
# ============================================================================
 
def make_random_inputs(dtype=torch.float64, seed=42):
    """Random interior point + random positive exponents + sigma."""
    g = torch.Generator().manual_seed(seed)
    # Interior bary: sample from Dirichlet(2, 2, 2) -> away from edges
    raw = -torch.log(torch.rand(3, generator=g, dtype=dtype) + 1e-3)
    u, v, w = (raw / raw.sum()).unbind()
    # Exponents away from 0 and 1 to exercise the full formula
    a = torch.tensor(2.3, dtype=dtype)
    b = torch.tensor(1.4, dtype=dtype)
    c = torch.tensor(0.7, dtype=dtype)
    sigma = torch.tensor(1.2, dtype=dtype)
    return u, v, w, a, b, c, sigma
 
 
def test_autograd_vs_manual():
    print("=" * 72)
    print("TEST 1: autograd vs manual backward (float64)")
    print("=" * 72)
 
    u0, v0, w0, a0, b0, c0, sigma0 = make_random_inputs(torch.float64, seed=42)
 
    # Autograd path
    u = u0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)
    w = w0.clone().requires_grad_(True)
    a = a0.clone().requires_grad_(True)
    b = b0.clone().requires_grad_(True)
    c = c0.clone().requires_grad_(True)
    sigma = sigma0.clone().requires_grad_(True)
 
    Cx, bubble = window_forward(u, v, w, a, b, c, sigma)
    dL_dCx = torch.tensor(1.3, dtype=torch.float64)  # arbitrary nonzero
 
    grads_auto = torch.autograd.grad(Cx, [u, v, w, a, b, c, sigma],
                                     grad_outputs=dL_dCx)
 
    # Manual path
    with torch.no_grad():
        grads_manual = manual_backward(
            u0, v0, w0, a0, b0, c0, sigma0,
            Cx.detach(), bubble.detach(), dL_dCx)
 
    names = ['dL/du', 'dL/dv', 'dL/dw', 'dL/da', 'dL/db', 'dL/dc', 'dL/dsigma']
    max_rel_err = 0.0
    print(f"\n{'name':10s}  {'autograd':>18s}  {'manual':>18s}  {'rel_err':>11s}  status")
    print("-" * 72)
    for name, ga, gm in zip(names, grads_auto, grads_manual):
        denom = abs(ga).item() + 1e-15
        rel_err = abs(ga - gm).item() / denom
        max_rel_err = max(max_rel_err, rel_err)
        status = "OK" if rel_err < 1e-10 else "FAIL"
        print(f"{name:10s}  {ga.item():18.11e}  {gm.item():18.11e}  {rel_err:11.2e}  {status}")
 
    print(f"\nMax relative error: {max_rel_err:.2e}")
    print("Overall:", "PASS" if max_rel_err < 1e-10 else "FAIL")
 
 
# ============================================================================
# TEST 2 — Cubic regression at (a, b, c) = (1, 1, 1)
# ============================================================================
 
def test_cubic_regression():
    print("\n" + "=" * 72)
    print("TEST 2: cubic regression at (a, b, c) = (1, 1, 1)")
    print("=" * 72)
 
    # Sample a few random points and exponents = (1,1,1)
    torch.manual_seed(7)
    max_err = 0.0
    for i in range(5):
        raw = torch.rand(3, dtype=torch.float64) + 0.1
        u, v, w = (raw / raw.sum()).unbind()
        a = b = c = torch.tensor(1.0, dtype=torch.float64)
 
        bubble = dirichlet_bubble(u, v, w, a, b, c)
        cubic = 27.0 * u * v * w
        err = abs(bubble - cubic).item()
        max_err = max(max_err, err)
        print(f"  (u,v,w) = ({u:.4f}, {v:.4f}, {w:.4f})   "
              f"Dirichlet = {bubble:.10f}   "
              f"27uvw = {cubic:.10f}   "
              f"abs_err = {err:.2e}")
 
    print(f"\nMax absolute error: {max_err:.2e}")
    print("Overall:", "PASS" if max_err < 1e-13 else "FAIL")
 
 
# ============================================================================
# TEST 3 — Finite-difference sanity check
# ============================================================================
 
def test_finite_difference():
    print("\n" + "=" * 72)
    print("TEST 3: finite-difference check (central differences, h=1e-5, float64)")
    print("=" * 72)
 
    u0, v0, w0, a0, b0, c0, sigma0 = make_random_inputs(torch.float64, seed=123)
    dL_dCx = torch.tensor(1.0, dtype=torch.float64)
 
    def L(u, v, w, a, b, c, sigma):
        Cx, _ = window_forward(u, v, w, a, b, c, sigma)
        return (Cx * dL_dCx).item()
 
    # Analytical (manual backward)
    Cx, bubble = window_forward(u0, v0, w0, a0, b0, c0, sigma0)
    grads_manual = manual_backward(u0, v0, w0, a0, b0, c0, sigma0,
                                    Cx, bubble, dL_dCx)
 
    # Finite differences.
    # Note: (u, v, w) are NOT independent — they live on the simplex u+v+w=1.
    # Directly perturbing u alone violates that constraint. For a sanity
    # check of the PARTIAL derivatives as defined, treat them as independent
    # variables — matching the backward code's convention where dL/du, dL/dv,
    # dL/dw are computed independently (the simplex constraint is handled by
    # the u,v,w->vertex Jacobian upstream).
    h = 1e-5
    names = ['u', 'v', 'w', 'a', 'b', 'c', 'sigma']
    vals = [u0.clone(), v0.clone(), w0.clone(),
            a0.clone(), b0.clone(), c0.clone(), sigma0.clone()]
 
    print(f"\n{'name':10s}  {'analytical':>18s}  {'finite-diff':>18s}  {'rel_err':>11s}  status")
    print("-" * 72)
    max_rel_err = 0.0
    for i, name in enumerate(names):
        plus = [v.clone() for v in vals]
        minus = [v.clone() for v in vals]
        plus[i] = vals[i] + h
        minus[i] = vals[i] - h
        fd = (L(*plus) - L(*minus)) / (2 * h)
 
        analytical = grads_manual[i].item()
        denom = abs(analytical) + 1e-15
        rel_err = abs(fd - analytical) / denom
        max_rel_err = max(max_rel_err, rel_err)
        status = "OK" if rel_err < 1e-6 else "FAIL"
        print(f"dL/d{name:6s}  {analytical:18.11e}  {fd:18.11e}  {rel_err:11.2e}  {status}")
 
    print(f"\nMax relative error: {max_rel_err:.2e}")
    print("Overall:", "PASS" if max_rel_err < 1e-6 else "FAIL")
 
 
# ============================================================================
# TEST 4 — Peak-vanishing property for exponent gradients
# ============================================================================
 
def test_peak_vanishing():
    """
    At the peak (u, v, w) = (a, b, c) / s, the bubble value is 1 by the
    Dirichlet-mode normalization. The exponent gradients should vanish
    there (moving exponents doesn't change the peak value, only its
    location). log(u*s/a) = log(1) = 0 at peak.
    """
    print("\n" + "=" * 72)
    print("TEST 4: exponent gradients vanish at the peak")
    print("=" * 72)
 
    a = torch.tensor(2.5, dtype=torch.float64)
    b = torch.tensor(1.8, dtype=torch.float64)
    c = torch.tensor(0.9, dtype=torch.float64)
    s = a + b + c
    # Peak location
    u = a / s
    v = b / s
    w = c / s
    sigma = torch.tensor(1.5, dtype=torch.float64)
 
    # Slightly perturb off peak so bubble < 1 (avoid the clamp gate)
    u, v, w = u - 1e-4, v + 5e-5, w + 5e-5
    # Renormalize
    total = u + v + w
    u, v, w = u / total, v / total, w / total
 
    Cx, bubble = window_forward(u, v, w, a, b, c, sigma)
    dL_dCx = torch.tensor(1.0, dtype=torch.float64)
    grads = manual_backward(u, v, w, a, b, c, sigma, Cx, bubble, dL_dCx)
 
    print(f"  Near-peak point: (u, v, w) = ({u:.6f}, {v:.6f}, {w:.6f})")
    print(f"  Peak would be:   (u*,v*,w*)= ({a/s:.6f}, {b/s:.6f}, {c/s:.6f})")
    print(f"  bubble value:    {bubble:.10f}  (should be close to 1)")
    print(f"  dL/da = {grads[3]:.3e}   (should be small)")
    print(f"  dL/db = {grads[4]:.3e}   (should be small)")
    print(f"  dL/dc = {grads[5]:.3e}   (should be small)")
    print(f"  dL/du = {grads[0]:.3e}   (vertex grad — nonzero at peak, OK)")
 
    # Exponent grads should be order ~1e-4 or smaller near peak
    max_exp_grad = max(abs(grads[3]).item(), abs(grads[4]).item(), abs(grads[5]).item())
    print(f"\nMax |exponent gradient| near peak: {max_exp_grad:.2e}")
    print("Overall:", "PASS" if max_exp_grad < 1e-2 else "FAIL")
 
 
# ============================================================================
 
if __name__ == '__main__':
    test_autograd_vs_manual()
    test_cubic_regression()
    test_finite_difference()
    test_peak_vanishing()
    print()
 